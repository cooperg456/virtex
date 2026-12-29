////////////////////////////////////////////////////////////////////////////////
//  Copyright (c) 2026 Cooper Gray
//
//  This application is free software, meaning you can redistribute it and/or
//  modify it under the terms of the Apache License Version 2.0. See `LICENSE`
//  for details. You may obtain a copy of the License at
//  http://www.apache.org/licenses/LICENSE-2.0

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cuda_runtime.h>
#include <nvJitLink.h>
#include <cudss.h>
#include <cublas_v2.h>

#include <dlfcn.h>

#include <filesystem>
#include <algorithm>
#include <numeric>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int MAX_SSA_SPECIES = 32;
constexpr int MAX_SSA_REACTIONS = 64;
constexpr int MAX_SSA_EVENTS = 16;

namespace nb = nanobind;

template <typename T>
using input_array = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

static std::string fatbin_path;
static cudaLibrary_t cuda_library = nullptr;
static cudaKernel_t ssa_kernel = nullptr;
static cudaKernel_t fsp_kernel = nullptr;

static std::string find_mtlayer()
{
	Dl_info info{};
	if (dladdr(reinterpret_cast<void*>(&cudssCreate), &info) != 0 && info.dli_fname != nullptr)
	{
		const auto path = std::filesystem::path(info.dli_fname).parent_path() / "libcudss_mtlayer_gomp.so";
		if (std::filesystem::exists(path))
		{
			return path.string();
		}
	}
	std::fprintf(stderr, "virtex: cuDSS threading layer not found, using single-threaded mode\n");
	return {};
}

static void set_fatbin_path(const std::string& path)
{
	fatbin_path = path;
}

static void cuda_check(const cudaError_t err)
{
	if (err != cudaSuccess)
	{
		throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err));
	}
}


const char* cudssGetErrorString(cudssStatus_t status) {
	switch (status) {
		case CUDSS_STATUS_SUCCESS:
			return "CUDSS_STATUS_SUCCESS: The operation completed successfully.";
		case CUDSS_STATUS_NOT_INITIALIZED:
			return "CUDSS_STATUS_NOT_INITIALIZED: Input operand or opaque object was not properly initialized.";
		case CUDSS_STATUS_ALLOC_FAILED:
			return "CUDSS_STATUS_ALLOC_FAILED: Host or device resource allocation failed.";
		case CUDSS_STATUS_INVALID_VALUE:
			return "CUDSS_STATUS_INVALID_VALUE: Incorrect value, negative size, or unexpected NULL pointer passed.";
		case CUDSS_STATUS_NOT_SUPPORTED:
			return "CUDSS_STATUS_NOT_SUPPORTED: Unsupported parameter or configuration.";
		case CUDSS_STATUS_EXECUTION_FAILED:
			return "CUDSS_STATUS_EXECUTION_FAILED: GPU program or kernel launch failed.";
		case CUDSS_STATUS_INTERNAL_ERROR:
			return "CUDSS_STATUS_INTERNAL_ERROR: An internal cuDSS operation failed.";
		case CUDSS_STATUS_IR_FAILED:
			return "CUDSS_STATUS_IR_FAILED: Iterative refinement failed to meet convergence tolerance.";
		default:
			return "Unknown cuDSS status code.";
	}
}

static void cudss_check(const cudssStatus_t err)
{
	if (err != CUDSS_STATUS_SUCCESS)
	{
		throw std::runtime_error(std::string("CUDSS error: ") + cudssGetErrorString(err));
	}
}

template <typename T>
class device_buffer {
public:
	explicit device_buffer(const size_t size)
		: _size(size * sizeof(T))
	{
		cuda_check(cudaMalloc(&d_buffer, _size));
	}

	explicit device_buffer(const T* data, const size_t size)
		: device_buffer(size)
	{
		copy_to(data);
	}

	device_buffer(const device_buffer&) = delete;
	device_buffer& operator=(const device_buffer&) = delete;

	~device_buffer()
	{
		cudaFree(d_buffer);
	}

	void copy_to(const T* data)
	{
		cuda_check(cudaMemcpy(d_buffer, data, _size, cudaMemcpyHostToDevice));
	}

	void copy_from(T* data) const
	{
		cuda_check(cudaMemcpy(data, d_buffer, _size, cudaMemcpyDeviceToHost));
	}

	void fill_value(const T& value)
	{
		cuda_check(cudaMemset(d_buffer, value, _size));
	}

	void set_value(const T& value, size_t index = 0)
	{
		cuda_check(cudaMemcpy(d_buffer + index, &value, sizeof(T), cudaMemcpyHostToDevice));
	}

	T get_value(size_t index = 0)
	{
		T value;
		cuda_check(cudaMemcpy(&value, d_buffer + index, sizeof(T), cudaMemcpyDeviceToHost));
		return value;
	}

	T* get_ptr()
	{
		return d_buffer;
	}

	size_t size() const
	{
		return _size / sizeof(T);
	}

	nb::ndarray<nb::numpy, T, nb::ndim<1>> to_numpy()
	{
		T* host = new T[std::max<size_t>(size(), 1)];
		copy_from(host);
		const nb::capsule owner(host, [](void* p) noexcept
		{
			delete[] static_cast<T*>(p);
		});
		return nb::ndarray<nb::numpy, T, nb::ndim<1>>(host, {size()}, owner);
	}

private:
	T* d_buffer = nullptr;
	const size_t _size;
};

static void link_to(
	cudaKernel_t& ker,
	const std::string& ker_name,
	const std::vector<nb::bytes>& lto_irs,
	const std::vector<std::string>& fn_names)
{
	nvJitLinkHandle linker;

	int cc_major;
	int cc_minor;
	cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
	cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, 0);
	const std::string arch_string = "-arch=sm_" + std::to_string(cc_major * 10 + cc_minor);
	const char* link_options[] = {"-lto", arch_string.c_str()};

	nvJitLinkCreate(&linker, 2, link_options);
	nvJitLinkAddFile(linker, NVJITLINK_INPUT_FATBIN, fatbin_path.c_str());
	for (size_t i = 0; i < lto_irs.size(); i++)
	{
		nvJitLinkAddData(linker, NVJITLINK_INPUT_LTOIR, lto_irs[i].c_str(), lto_irs[i].size(), fn_names[i].c_str());
	}

	if (nvJitLinkComplete(linker) != NVJITLINK_SUCCESS)
	{
		size_t log_size;
		nvJitLinkGetErrorLogSize(linker, &log_size);
		std::string log(log_size, '\0');
		nvJitLinkGetErrorLog(linker, log.data());
		nvJitLinkDestroy(&linker);
		throw std::runtime_error("nvJitLink failed:\n" + log);
	}

	size_t cubin_size;
	nvJitLinkGetLinkedCubinSize(linker, &cubin_size);
	std::vector<char> cubin(cubin_size);
	nvJitLinkGetLinkedCubin(linker, cubin.data());
	nvJitLinkDestroy(&linker);

	if (cuda_library)
	{
		cudaLibraryUnload(cuda_library);
	}
	cuda_check(cudaLibraryLoadData(&cuda_library, cubin.data(), nullptr, nullptr, 0, nullptr, nullptr, 0));
	cuda_check(cudaLibraryGetKernel(&ker, cuda_library, ker_name.c_str()));
}

static nb::tuple ssa_solve(
	const int n_runs,
	const int nr,
	const int nx,
	const input_array<float>& t,
	const input_array<int>& y0,
	const input_array<int>& r,
	const input_array<int>& p,
	const input_array<float>& par,
	const input_array<int>& stop,
	const nb::bytes& ir0,
	const nb::bytes& ir1,
	const unsigned long long seed)
{
	const int n_points = static_cast<int>(t.size());
	const int ne = static_cast<int>(stop.size());
	const size_t n_sets = y0.size() / nx;
	const int n_par = static_cast<int>(par.size() / n_sets);
	const size_t n_systems = n_sets * n_runs;

	if (nx > MAX_SSA_SPECIES || nr > MAX_SSA_REACTIONS || ne > MAX_SSA_EVENTS)
	{
		throw std::invalid_argument("model exceeds MAX_SSA_SPECIES, MAX_SSA_REACTIONS or MAX_SSA_EVENTS");
	}

	link_to(ssa_kernel, "ssa_kernel", {ir0, ir1}, {"user_rates", "user_events"});

	cudaFuncAttributes attr{};
	cuda_check(cudaFuncGetAttributes(&attr, ssa_kernel));
	int n_sms;
	cuda_check(cudaDeviceGetAttribute(&n_sms, cudaDevAttrMultiProcessorCount, 0));

	int block = 0;
	for (int b = 32; b <= attr.maxThreadsPerBlock; b *= 2)
	{
		if (n_runs % b == 0 && (block == 0 || n_systems / b >= static_cast<size_t>(n_sms)))
		{
			block = b;
		}
	}
	if (block == 0)
	{
		throw std::runtime_error("could not find a suitable block size");
	}
	const auto grid = static_cast<unsigned int>(n_systems / block);

	const size_t shared = 2 * nr * nx * sizeof(int) + n_par * sizeof(float);
	if (shared > 48 * 1024)
	{
		throw std::invalid_argument("stoichiometry and params exceed 48 KB of shared memory per set");
	}

	auto d_t = device_buffer(t.data(), t.size());
	auto d_y0 = device_buffer(y0.data(), y0.size());
	auto d_r = device_buffer(r.data(), r.size());
	auto d_p = device_buffer(p.data(), p.size());
	auto d_par = device_buffer(par.data(), par.size());
	auto d_stop = device_buffer(stop.data(), stop.size());

	const size_t y_size = n_systems * nx * n_points;
	const size_t te_size = ne * n_systems;
	const size_t ye_size = ne * n_systems * nx;

	auto d_y = device_buffer<int>(y_size);
	auto d_te = device_buffer<float>(te_size);
	auto d_ye = device_buffer<int>(ye_size);

	int a_n_runs = n_runs;
	int a_nx = nx;
	int a_nr = nr;
	int a_n_par = n_par;
	int a_ne = ne;
	int a_n_points = n_points;
	unsigned long long a_seed = seed;
	float* a_t = d_t.get_ptr();
	int* a_y0 = d_y0.get_ptr();
	int* a_r = d_r.get_ptr();
	int* a_p = d_p.get_ptr();
	float* a_par = d_par.get_ptr();
	int* a_stop = d_stop.get_ptr();
	int* a_y = d_y.get_ptr();
	float* a_te = d_te.get_ptr();
	int* a_ye = d_ye.get_ptr();
	void* args[] = {
		&a_n_runs, &a_nx, &a_nr, &a_n_par, &a_ne, &a_n_points, &a_seed, &a_t,
		&a_y0, &a_r, &a_p, &a_par, &a_stop,
		&a_y, &a_te, &a_ye
	};

	cuda_check(cudaLaunchKernel(reinterpret_cast<const void*>(ssa_kernel), dim3(grid), dim3(block), args, shared, nullptr));
	cuda_check(cudaDeviceSynchronize());

	return nb::make_tuple(d_y.to_numpy(), d_te.to_numpy(), d_ye.to_numpy());
}

static nb::tuple fsp_solve(
	const int nr,
	const int nx,
	const int y0,
	const int ne,
	const input_array<int>& reactants,
	const input_array<int>& products,
	const input_array<int>& points,
	const nb::bytes& ir0,
	const nb::bytes& ir1)
{
	const int n_states = static_cast<int>(points.size()) / nx;

	if (nx > MAX_SSA_SPECIES || nr > MAX_SSA_REACTIONS || ne > MAX_SSA_EVENTS)
	{
		throw std::invalid_argument("model exceeds MAX_SSA_SPECIES, MAX_SSA_REACTIONS or MAX_SSA_EVENTS");
	}
	link_to(fsp_kernel, "fsp_kernel", {ir0, ir1}, {"user_rates", "user_events"});

	auto d_reactants = device_buffer(reactants.data(), reactants.size());
	auto d_products = device_buffer(products.data(), products.size());
	auto d_points = device_buffer(points.data(), points.size());

	auto d_s = device_buffer<float>(n_states * ne);
	d_s.fill_value(0);

	auto d_T_val = device_buffer<float>(n_states * (nr + 1));
	auto d_T_col = device_buffer<int>(n_states * (nr + 1));
	auto d_T_row = device_buffer<int>(n_states + 1);
	d_T_val.fill_value(0);
	d_T_row.set_value(0, 0);

	auto d_z = device_buffer<float>(n_states * ne);
	auto d_w = device_buffer<float>(n_states * ne);

	int grid = 0;
	int block = 0;
	cuda_check(cudaOccupancyMaxPotentialBlockSize(&grid, &block, reinterpret_cast<const void*>(fsp_kernel), 0, 0));

	int a_nr = nr;
	int a_nx = nx;
	int a_ne = ne;
	int a_n_states = n_states;
	int* a_reactants = d_reactants.get_ptr();
	int* a_products = d_products.get_ptr();
	int* a_points = d_points.get_ptr();
	float* a_s = d_s.get_ptr();
	float* a_T_val = d_T_val.get_ptr();
	int* a_T_col = d_T_col.get_ptr();
	int* a_T_row = d_T_row.get_ptr();
	void* args[] = {
		&a_nr, &a_nx, &a_ne, &a_n_states,
		&a_reactants, &a_products, &a_points,
		&a_s, &a_T_val, &a_T_col, &a_T_row
	};

	cuda_check(cudaLaunchKernel(reinterpret_cast<const void*>(fsp_kernel), dim3(grid), dim3(block), args, 0, nullptr));
	cuda_check(cudaDeviceSynchronize());

	const size_t slots = nr + 1;
	std::vector<int> row(n_states + 1);
	std::vector<int> col(n_states * slots);
	std::vector<float> val(n_states * slots);
	d_T_row.copy_from(row.data());
	d_T_col.copy_from(col.data());
	d_T_val.copy_from(val.data());

	std::inclusive_scan(row.begin(), row.end(), row.begin());
	const int nnz = row[n_states];

	for (int i = 0; i < n_states; i++)
	{
		const size_t from = i * slots;
		const int count = row[i + 1] - row[i];
		std::copy_n(col.begin() + from, count, col.begin() + row[i]);
		std::copy_n(val.begin() + from, count, val.begin() + row[i]);
	}

	d_T_row.copy_to(row.data());
	d_T_col.copy_to(col.data());
	d_T_val.copy_to(val.data());

	cudssHandle_t handle;
	cudssConfig_t config;
	cudssData_t data;
	cudssMatrix_t T;
	cudssMatrix_t z;
	cudssMatrix_t w;
	cudssMatrix_t s;

	cudss_check(cudssCreate(&handle));
	cudssReorderingAlg_t reordering_alg;

	static const std::string mtlayer = find_mtlayer();
	if (!mtlayer.empty())
	{
		cudss_check(cudssSetThreadingLayer(handle, mtlayer.c_str()));
		reordering_alg = CUDSS_REORDERING_ALG_NESTED_DISSECTION;
	}
	else
	{
		reordering_alg = CUDSS_REORDERING_ALG_AMD;
	}
	cudss_check(cudssConfigCreate(&config));
	cudss_check(cudssDataCreate(handle, &data));

	cudss_check(cudssMatrixCreateCsr(&T, n_states, n_states, nnz,
		d_T_row.get_ptr(), nullptr, d_T_col.get_ptr(), d_T_val.get_ptr(),
		CUDA_R_32I, CUDA_R_32I, CUDA_R_32F,
		CUDSS_MTYPE_GENERAL, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
	cudss_check(cudssMatrixCreateDn(&z, n_states, ne, n_states, d_z.get_ptr(), CUDA_R_32F, CUDSS_LAYOUT_COL_MAJOR));
	cudss_check(cudssMatrixCreateDn(&w, n_states, ne, n_states, d_w.get_ptr(), CUDA_R_32F, CUDSS_LAYOUT_COL_MAJOR));
	cudss_check(cudssMatrixCreateDn(&s, n_states, ne, n_states, d_s.get_ptr(), CUDA_R_32F, CUDSS_LAYOUT_COL_MAJOR));

	cudss_check(cudssConfigSet(config, CUDSS_CONFIG_REORDERING_ALG, &reordering_alg, sizeof(cudssReorderingAlg_t)));

	cudss_check(cudssExecute(handle, CUDSS_PHASE_ANALYSIS, config, data, T, z, s));
	cudss_check(cudssExecute(handle, CUDSS_PHASE_FACTORIZATION, config, data, T, z, s));
	cudss_check(cudssExecute(handle, CUDSS_PHASE_SOLVE, config, data, T, z, s));
	cudss_check(cudssExecute(handle, CUDSS_PHASE_SOLVE, config, data, T, w, z));

	cudss_check(cudssConfigDestroy(config));
	cudss_check(cudssDataDestroy(handle, data));
	cudss_check(cudssMatrixDestroy(T));
	cudss_check(cudssMatrixDestroy(z));
	cudss_check(cudssMatrixDestroy(w));
	cudss_check(cudssMatrixDestroy(s));
	cudss_check(cudssDestroy(handle));

	auto* p_host = new float[std::max<size_t>(ne, 1)];
	auto* t_host = new float[std::max<size_t>(ne, 1)];
	float p_error = 1.0f;

	for (int i = 0; i < ne; i++)
	{
		const float p = -d_z.get_value(y0 + i * n_states);
		const float m = d_w.get_value(y0 + i * n_states);
		p_host[i] = p;
		t_host[i] = p > 0.0f ? m / p : std::numeric_limits<float>::quiet_NaN();
		p_error -= p;
	}

	const nb::capsule p_owner(p_host, [](void* ptr) noexcept
	{
		delete[] static_cast<float*>(ptr);
	});
	const nb::capsule t_owner(t_host, [](void* ptr) noexcept
	{
		delete[] static_cast<float*>(ptr);
	});

	auto p_arr = nb::ndarray<nb::numpy, float, nb::ndim<1>>(
		p_host, { static_cast<size_t>(ne) }, p_owner
	);
	auto t_arr = nb::ndarray<nb::numpy, float, nb::ndim<1>>(
		t_host, { static_cast<size_t>(ne) }, t_owner
	);

	return nb::make_tuple(p_arr, p_error, t_arr);
}

NB_MODULE(_virtex, m) {
	m.def("_set_fatbin_path", &set_fatbin_path);
	m.def("_ssa_solve", &ssa_solve);
	m.def("_fsp_solve", &fsp_solve);
}