cmake_minimum_required(VERSION 3.24)
project(npp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

find_package(CUDAToolkit REQUIRED)

set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
set(CMAKE_BUILD_RPATH_USE_ORIGIN TRUE)

nanobind_add_module(_npp_c
    NB_STATIC
    src/cpp/module.cpp
    src/cpp/ops.cpp
)

target_include_directories(_npp_c PRIVATE
    src/cpp
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(_npp_c PRIVATE
    CUDA::cudart
    CUDA::nppc
    CUDA::nppig
    CUDA::nppicc
    CUDA::nppif
    CUDA::nppial
    CUDA::nppitc
)

# Set RPATH so CUDA/NPP runtime shared libraries are found automatically
set_target_properties(_npp_c PROPERTIES
    INSTALL_RPATH "${CUDAToolkit_LIBRARY_DIR}"
    BUILD_WITH_INSTALL_RPATH TRUE
)

install(TARGETS _npp_c LIBRARY DESTINATION npp)
