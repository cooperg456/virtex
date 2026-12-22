cmake_minimum_required(VERSION 3.27 FATAL_ERROR)
project(virtex LANGUAGES CXX CUDA)

################################################################################
##  configuration checks

if(WIN32)
    message(FATAL_ERROR "This project NOT supported on Windows!")
endif()

if (NOT SKBUILD)
    message(WARNING "\
This CMake file is meant to be executed using 'scikit-build-core'.
Running it directly will almost certainly not produce the desired
result. Instead, try '$ pip install .'.
    ")
endif()

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
        "Debug" "Release" "MinSizeRel" "RelWithDebInfo"
    )
endif()

################################################################################
##  build virtex

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(cudss REQUIRED)

nanobind_add_module(_virtex NB_STATIC
        src/Interface.cpp
)

target_link_libraries(_virtex PRIVATE
    CUDA::cudart
    CUDA::curand
    CUDA::cublas
    CUDA::nvJitLink
    cudss
)

set_target_properties(_virtex PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)

################################################################################
##  python stub

nanobind_add_stub(_virtex_stub
    MODULE _virtex
    OUTPUT _virtex.pyi
    MARKER_FILE py.typed
    PYTHON_PATH $<TARGET_FILE_DIR:_virtex>
    DEPENDS _virtex
)

################################################################################
##  kernel fatbin

add_library(_virtex_kernels OBJECT src/Kernels.cu)
set_target_properties(_virtex_kernels PROPERTIES
    CUDA_FATBIN_COMPILATION ON
    CUDA_ARCHITECTURES OFF
)
target_compile_options(_virtex_kernels PRIVATE -arch=lto_75 -rdc=true)

################################################################################
##  install rules

install(TARGETS _virtex LIBRARY DESTINATION virtex)
install(FILES
    $<TARGET_OBJECTS:_virtex_kernels>
    DESTINATION virtex
    RENAME virtex.fatbin
)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/_virtex.pyi
    ${CMAKE_CURRENT_BINARY_DIR}/py.typed
    DESTINATION virtex
)
