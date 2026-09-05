# Architecture & C++ Bindings

This document details the architectural decisions, low-level C++ classes, and binding mechanisms powering the NPP Python bindings.

---

## High-Level System Architecture

```mermaid
graph TB
    subgraph Python_Layer ["Python Layer (src/npp)"]
        py_func["npp.functional<br/>(OpenCV API, Argument validation)"]
        py_img["npp.DeviceImage<br/>(__cuda_array_interface__, NumPy bridge)"]
        py_enum["npp.enums<br/>(InterpolationMode, ThresholdType)"]
    end

    subgraph Nanobind_Glue ["C++ Binding Layer (src/cpp/module.cpp)"]
        nb["nanobind module: _npp_c<br/>(Zero-overhead type caster, PyCapsule)"]
    end

    subgraph Cpp_Engine ["C++ Core Engine (src/cpp)"]
        buf["DeviceBuffer<br/>(RAII cudaMallocPitch / cudaFree)"]
        ctx["StreamContextManager<br/>(Cached NppStreamContext)"]
        ops["Kernel Dispatches<br/>(nppiFilterGauss, nppiWarpAffine, etc.)"]
    end

    subgraph Hardware ["Hardware / NVIDIA Runtime"]
        cuda["CUDA Runtime (12.x)"]
        npp_rt["NVIDIA NPP Shared Libraries (nppicc, nppig, nppc)"]
        gpu["NVIDIA GPU VRAM & Tensor/CUDA Cores"]
    end

    py_func --> nb
    py_img --> nb
    nb --> ops
    nb --> buf
    ops --> ctx
    ops --> npp_rt
    buf --> cuda
    npp_rt --> gpu
    cuda --> gpu
```

---

## Why Nanobind Over PyBind11?

We chose [nanobind](https://github.com/wjakob/nanobind) for the following reasons:

1. **Compilation Speed**: Nanobind compiles up to **10x faster** than PyBind11 due to simplified template metaprogramming.
2. **Binary Footprint**: Nanobind shared libraries are **3x to 5x smaller** (typically ~100KB vs ~1MB).
3. **Low Runtime Overhead**: Minimal boxing/unboxing overhead when converting raw pointers and primitives.
4. **Direct Python 3.12/3.13 Support**: Seamless support for modern Python releases, including multi-phase initialization.

---

## Low-Level C++ Components

### 1. `DeviceBuffer` (`src/cpp/device_image.hpp`)
Manages GPU memory lifecycle using RAII:

- **Pitched Allocation**:
  ```cpp
  cudaMallocPitch(&data_, &pitch_, width * channels * sizeof(uint8_t), height);
  ```
- **Guaranteed Cleanup**:
  Destructor calls `cudaFree(data_)`. Managed in Python via `std::shared_ptr<DeviceBuffer>`, ensuring memory is freed only when the last Python reference is garbage-collected.
- **2D Strided Memory Transfers**:
  Host $\leftrightarrow$ Device transfers use `cudaMemcpy2DAsync`:
  ```cpp
  cudaMemcpy2DAsync(
      dst, dst_pitch,
      src, src_pitch,
      width * channels, height,
      kind, stream
  );
  ```

### 2. `StreamContextManager` (`src/cpp/stream_context.hpp`)
In NVIDIA CUDA 12+, NPP requires an `NppStreamContext` structure for all operations. Calling `cudaGetDeviceProperties` repeatedly to build this struct introduces significant host overhead.

`StreamContextManager` queries device properties once at startup and caches them:

```cpp
struct StreamContextManager {
    static NppStreamContext get_context(cudaStream_t stream = 0) {
        static NppStreamContext cached_ctx = []() {
            int dev_id = 0;
            cudaGetDevice(&dev_id);
            cudaDeviceProp prop;
            cudaGetDeviceProperties(&prop, dev_id);
            // Cache SM counts, max threads, clock rates...
            return ctx;
        }();
        cached_ctx.hStream = stream;
        return cached_ctx;
    }
};
```

---

## Build System (`scikit-build-core`)

We use `scikit-build-core` as the modern PEP 517 build backend.

### `CMakeLists.txt` Highlights
- Detects the CUDA toolkit via `find_package(CUDAToolkit REQUIRED)`.
- Discovers `nanobind` via Python module introspection.
- Links modular NPP component libraries:
  - `CUDA::nppc`: Core NPP utilities
  - `CUDA::nppicc`: Color conversion (`rgb_to_gray`)
  - `CUDA::nppig`: Geometry transformations (`resize`, `warp_affine`, `warp_perspective`)
  - `CUDA::nppitc`: Thresholding
  - `CUDA::nppidei`: Data exchange and arithmetic (`sub`, `absdiff`)
  - `CUDA::nppim`: Morphology operations (future extensions)
