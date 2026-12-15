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

#include <cuda_runtime.h>
#include <nvJitLink.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace nb = nanobind;

using Input_Array = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Output_Array = nb::ndarray<nb::numpy, float, nb::ndim<1>>;

static std::string fatbin_path;
static cudaLibrary_t library = nullptr;
static cudaKernel_t kernel = nullptr;

static void init(const std::string& path) {
    fatbin_path = path;
}

static void link(const nb::bytes& lto_ir) {
    nvJitLinkHandle jit_link_handle;

    int cc_major;
    int cc_minor;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, 0);
    const std::string arch_string = "-arch=sm_" + std::to_string(cc_major * 10 + cc_minor);
    const char* link_options[] = {"-lto", arch_string.c_str()};

    nvJitLinkCreate(&jit_link_handle, 2, link_options);
    nvJitLinkAddFile(jit_link_handle, NVJITLINK_INPUT_FATBIN, fatbin_path.c_str());
    nvJitLinkAddData(jit_link_handle, NVJITLINK_INPUT_LTOIR, lto_ir.c_str(), lto_ir.size(), "user_function");

    if (nvJitLinkComplete(jit_link_handle) != NVJITLINK_SUCCESS) {
        nvJitLinkDestroy(&jit_link_handle);
        throw std::runtime_error("nvJitLink failed:\n");
    }

    size_t cubin_size;
    nvJitLinkGetLinkedCubinSize(jit_link_handle, &cubin_size);
    void *cubin = malloc(cubin_size);
    nvJitLinkGetLinkedCubin(jit_link_handle, cubin);
    nvJitLinkDestroy(&jit_link_handle);

    if (library) {
        cudaLibraryUnload(library);
    }
    cudaLibraryLoadData(&library, cubin, nullptr, nullptr, 0, nullptr, nullptr, 0);
    free(cubin);
    cudaLibraryGetKernel(&kernel, library, "apply_kernel");
}

static Output_Array apply(const nb::bytes& lto_ir, const Input_Array& x_in, const Input_Array& y_in) {
    if (x_in.shape(0) != y_in.shape(0))
        throw std::invalid_argument("x and y must have the same length");

    link(lto_ir);

    int N = static_cast<int>(x_in.shape(0));
    float *x, *y;

    cudaMallocManaged(&x, N * sizeof(float));
    cudaMallocManaged(&y, N * sizeof(float));
    std::copy_n(x_in.data(), N, x);
    std::copy_n(y_in.data(), N, y);

    void* args[] = {&N, &x, &y};
    cudaLaunchKernel(static_cast<const void *>(kernel), dim3((N + 255) / 256), dim3(256), args, 0, nullptr);
    cudaDeviceSynchronize();

    cudaFree(x);
    const nb::capsule owner(y, [](void* p) noexcept { cudaFree(p); });
    return Output_Array(y, {static_cast<size_t>(N)}, owner);
}

NB_MODULE(_virtex, m) {
    m.def("init", &init);
    m.def("apply", &apply);
}
