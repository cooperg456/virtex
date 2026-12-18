////////////////////////////////////////////////////////////////////////////////
//  Copyright (c) 2026 Cooper Gray
//
//  This application is free software, meaning you can redistribute it and/or
//  modify it under the terms of the Apache License Version 2.0. See `LICENSE`
//  for details. You may obtain a copy of the License at
//  http://www.apache.org/licenses/LICENSE-2.0

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cuda_runtime.h>
#include <nvJitLink.h>

#include <algorithm>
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

	T* get_ptr()
	{
		return d_buffer;
	}

	size_t size() const
	{
		return _size / sizeof(T);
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

template <typename T>
static nb::ndarray<nb::numpy, T, nb::ndim<1>> to_numpy(const device_buffer<T>& buffer)
{
	T* host = new T[std::max<size_t>(buffer.size(), 1)];
	buffer.copy_from(host);
	const nb::capsule owner(host, [](void* p) noexcept
	{
		delete[] static_cast<T*>(p);
	});
	return nb::ndarray<nb::numpy, T, nb::ndim<1>>(host, {buffer.size()}, owner);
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
	cudaDeviceGetAttribute(&n_sms, cudaDevAttrMultiProcessorCount, 0);

	int block = 0;
	for (int b = 32; b <= 1024; b *= 2)
	{
		if (n_runs % b == 0 && b <= attr.maxThreadsPerBlock && (block == 0 || n_systems / b >= static_cast<size_t>(n_sms)))
		{
			block = b;
		}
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

	return nb::make_tuple(to_numpy(d_y), to_numpy(d_te), to_numpy(d_ye));
}

NB_MODULE(_virtex, m)
{
	m.def("_set_fatbin_path", &set_fatbin_path);
	m.def("_ssa_solve", &ssa_solve);
}