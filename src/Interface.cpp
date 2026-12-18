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
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int MAX_SSA_SPECIES = 32;
constexpr int MAX_SSA_REACTIONS = 64;
constexpr int MAX_SSA_EVENTS = 16;

namespace nb = nanobind;

static std::string fatbin_path;
static cudaLibrary_t cuda_library = nullptr;
static cudaKernel_t ssa_kernel = nullptr;

static void set_fatbin_path(const std::string& path) {
	fatbin_path = path;
}

static void cuda_check(const cudaError_t err) {
	if (err != cudaSuccess) {
		throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err));
	}
}

static void link_to(cudaKernel_t& ker, const std::string& ker_name,
                    const std::vector<nb::bytes>& lto_irs, const std::vector<std::string>& fn_names) {

	nvJitLinkHandle linker;

	int cc_major;
	int cc_minor;
	cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
	cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, 0);
	const std::string arch_string = "-arch=sm_" + std::to_string(cc_major * 10 + cc_minor);
	const char* link_options[] = {"-lto", arch_string.c_str()};

	nvJitLinkCreate(&linker, 2, link_options);
	nvJitLinkAddFile(linker, NVJITLINK_INPUT_FATBIN, fatbin_path.c_str());
	for (size_t i = 0; i < lto_irs.size(); i++) {
		nvJitLinkAddData(linker, NVJITLINK_INPUT_LTOIR, lto_irs[i].c_str(), lto_irs[i].size(), fn_names[i].c_str());
	}

	if (nvJitLinkComplete(linker) != NVJITLINK_SUCCESS) {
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

	if (cuda_library) {
		cudaLibraryUnload(cuda_library);
	}
	cuda_check(cudaLibraryLoadData(&cuda_library, cubin.data(), nullptr, nullptr, 0, nullptr, nullptr, 0));
	cuda_check(cudaLibraryGetKernel(&ker, cuda_library, ker_name.c_str()));
}

template <typename T>
static T* managed(const size_t n) {
	T* ptr = nullptr;
	cuda_check(cudaMallocManaged(&ptr, std::max<size_t>(n, 1) * sizeof(T)));
	return ptr;
}

template <typename T>
static nb::ndarray<nb::numpy, T, nb::ndim<1>> to_numpy(T* ptr, const size_t n) {
	const nb::capsule owner(ptr, [](void* p) noexcept {
		cudaFree(p);
	});
	return nb::ndarray<nb::numpy, T, nb::ndim<1>>(ptr, {n}, owner);
}

static nb::tuple ssa_solve(const int n_runs, const int nr, const int nx,
                           const std::vector<float>& t, const std::vector<int>& y0,
                           const std::vector<int>& r, const std::vector<int>& p,
                           const std::vector<float>& par, const std::vector<int>& stop,
                           const nb::bytes& ir0, const nb::bytes& ir1) {

	const int n_points = static_cast<int>(t.size());
	const int ne = static_cast<int>(stop.size());
	const size_t n_sets = y0.size() / nx;
	const int n_par = static_cast<int>(par.size() / n_sets);
	const size_t n_systems = n_sets * n_runs;

	if (nx > MAX_SSA_SPECIES || nr > MAX_SSA_REACTIONS || ne > MAX_SSA_EVENTS) {
		throw std::invalid_argument("model exceeds MAX_SSA_SPECIES, MAX_SSA_REACTIONS or MAX_SSA_EVENTS");
	}

	link_to(ssa_kernel, "ssa_kernel", {ir0, ir1}, {"user_rates", "user_events"});

	//  block size: largest acceptable power of 2 that divides n_runs

	cudaFuncAttributes attr;
	cuda_check(cudaFuncGetAttributes(&attr, ssa_kernel));
	int n_sms;
	cudaDeviceGetAttribute(&n_sms, cudaDevAttrMultiProcessorCount, 0);

	int block = 0;
	for (int b = 32; b <= 1024; b *= 2) {
		if (n_runs % b == 0 && b <= attr.maxThreadsPerBlock && (block == 0 || n_systems / b >= static_cast<size_t>(n_sms))) {
			block = b;
		}
	}
	if (block == 0) {
		throw std::runtime_error("no valid block size: kernel needs fewer than 32 threads per block");
	}
	const unsigned int grid = static_cast<unsigned int>(n_systems / block);
	const size_t shared = 2 * nr * nx * sizeof(int) + n_par * sizeof(float);
	if (shared > 48 * 1024) {
		throw std::invalid_argument("stoichiometry and params exceed 48 KB of shared memory per set");
	}

	//  device memory

	float* d_t = managed<float>(t.size());
	int* d_y0 = managed<int>(y0.size());
	int* d_r = managed<int>(r.size());
	int* d_p = managed<int>(p.size());
	float* d_par = managed<float>(par.size());
	int* d_stop = managed<int>(stop.size());

	std::copy(t.begin(), t.end(), d_t);
	std::copy(y0.begin(), y0.end(), d_y0);
	std::copy(r.begin(), r.end(), d_r);
	std::copy(p.begin(), p.end(), d_p);
	std::copy(par.begin(), par.end(), d_par);
	std::copy(stop.begin(), stop.end(), d_stop);

	const size_t y_size = n_systems * nx * n_points;
	const size_t te_size = ne * n_systems;
	const size_t ye_size = ne * n_systems * nx;

	int* d_y = managed<int>(y_size);
	float* d_te = managed<float>(te_size);
	int* d_ye = managed<int>(ye_size);

	//  launch

	std::random_device rd;
	unsigned long long seed = (static_cast<unsigned long long>(rd()) << 32) | rd();

	int a_n_runs = n_runs, a_nx = nx, a_nr = nr, a_n_par = n_par, a_ne = ne, a_n_points = n_points;
	void* args[] = {&a_n_runs, &a_nx, &a_nr, &a_n_par, &a_ne, &a_n_points, &seed,
	                &d_t, &d_y0, &d_r, &d_p, &d_par, &d_stop,
	                &d_y, &d_te, &d_ye
	               };

	cuda_check(cudaLaunchKernel(reinterpret_cast<const void*>(ssa_kernel), dim3(grid), dim3(block), args, shared, nullptr));
	cuda_check(cudaDeviceSynchronize());

	cudaFree(d_t);
	cudaFree(d_y0);
	cudaFree(d_r);
	cudaFree(d_p);
	cudaFree(d_par);
	cudaFree(d_stop);

	return nb::make_tuple(to_numpy(d_y, y_size), to_numpy(d_te, te_size), to_numpy(d_ye, ye_size));
}

NB_MODULE(_virtex, m) {
	m.def("_set_fatbin_path", &set_fatbin_path);
	m.def("_ssa_solve", &ssa_solve);
}
