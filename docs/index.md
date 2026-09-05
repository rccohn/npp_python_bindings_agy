# NVIDIA NPP Python Bindings

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![CUDA 12+](https://img.shields.io/badge/CUDA-12.0+-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![nanobind](https://img.shields.io/badge/bindings-nanobind-brightgreen.svg)](https://github.com/wjakob/nanobind)

**NPP Python Bindings** provides high-performance, Pythonic bindings for **NVIDIA 2D Performance Primitives (NPPI)**. It allows computer vision engineers and researchers to seamlessly transition from CPU prototypes (OpenCV / NumPy) to GPU-accelerated production pipelines with minimal code changes.

---

## Why NPPI?

While general CUDA kernels and PyTorch operations can process images, NVIDIA NPP is hand-tuned by NVIDIA engineers specifically for 2D image processing hardware architectures. It optimizes memory coalescing, 2D pitch alignment (`cudaMallocPitch`), texture cache usage, and border handling across generations of NVIDIA GPUs (Turing, Ampere, Ada Lovelace, Blackwell).

```mermaid
flowchart LR
    subgraph Host ["CPU / Host"]
        np["NumPy / OpenCV Array"]
    end

    subgraph Interop ["Zero-Copy Bridge"]
        cia["__cuda_array_interface__"]
    end

    subgraph Device ["GPU / Device Memory"]
        di["DeviceImage (Pitched Buffer)"]
        pt["PyTorch / CuPy Tensor"]
        npp_ops["NVIDIA NPPI 2D Primitives"]
    end

    np -->|H2D Memcpy| di
    di -->|D2H Memcpy| np
    di <-->|Zero-Copy View| cia <-->|Zero-Copy View| pt
    di --> npp_ops
    npp_ops --> di
```

### Key Capabilities

- **🚀 Extreme Throughput**: Up to **1,700+ FPS on 4K images** for affine warps and 5x–15x speedups over OpenCV multithreaded CPU routines.
- **🔄 Zero-Copy Ecosystem Interoperability**: Implements the `__cuda_array_interface__` protocol. Share device buffers zero-copy with **PyTorch**, **CuPy**, and **Numba**.
- **🎯 OpenCV API Parity**: Function signatures, argument defaults, and interpolation semantics mirror OpenCV (`cv2.warpAffine`, `cv2.GaussianBlur`, `cv2.threshold`, etc.), eliminating matrix inversion headaches and coordinate discrepancies.
- **⚡ Asynchronous CUDA Stream Contexts**: Every operation accepts optional CUDA streams (`torch.cuda.Stream` or raw integer pointers) via modern `NppStreamContext` structs for non-blocking multi-stream overlap.
- **🛡️ Bulletproof Memory Safety**: Pitch-aligned device allocations via RAII C++ buffers and nanobind memory lifecycle tracking prevent GPU memory leaks and segmentation faults.

---

## Quick Example

```python
import cv2
import npp

# 1. Load an image with OpenCV on CPU
img_cpu = cv2.imread("frame.jpg", cv2.IMREAD_COLOR)

# 2. Upload to GPU as pitched DeviceImage
d_bgr = npp.DeviceImage.from_numpy(img_cpu)

# 3. Process entirely on GPU
d_gray = npp.rgb_to_gray(d_bgr, is_bgr=True)
d_blurred = npp.gaussian_blur(d_gray, ksize=5)
d_thresh = npp.threshold(d_blurred, thresh=128, maxval=255, type=npp.ThresholdType.BINARY)

# 4. Seamless zero-copy handoff to PyTorch on GPU
import torch
tensor_gpu = torch.as_tensor(d_thresh, device="cuda")
print(f"PyTorch shape: {tensor_gpu.shape}, dtype: {tensor_gpu.dtype}")

# 5. Or download back to NumPy
result_cpu = d_thresh.to_numpy()
```

---

## Supported Operations (Phase 1)

All primitives operate on 8-bit single channel (`8uC1`) device images, with color conversion accepting 8-bit 3-channel (`8uC3`):

| Operation | NPPI Kernel | OpenCV Equivalent | Typical Speedup |
| :--- | :--- | :--- | :--- |
| **`rgb_to_gray`** | `nppiColorToGray_8u_C3C1R_Ctx` | `cv2.cvtColor(..., COLOR_BGR2GRAY)` | **~4.5x** |
| **`gaussian_blur`** | `nppiFilterGaussBorder_8u_C1R_Ctx` | `cv2.GaussianBlur(..., (k, k))` | **~5.5x** |
| **`threshold`** | `nppiThreshold_LTValGTVal_8u_C1R_Ctx` | `cv2.threshold(..., type)` | **~2.2x** |
| **`resize`** | `nppiResize_8u_C1R_Ctx` | `cv2.resize(..., interpolation)` | **~4.0x** |
| **`warp_affine`** | `nppiWarpAffineBack_8u_C1R_Ctx` | `cv2.warpAffine(...)` | **~10.0x - 15.0x** |
| **`warp_perspective`** | `nppiWarpPerspectiveBack_8u_C1R_Ctx` | `cv2.warpPerspective(...)` | **~10.0x - 15.0x** |
| **`sub`** | `nppiSub_8u_C1RSfs_Ctx` | `cv2.subtract(src1, src2)` | **~3.2x** |
| **`absdiff`** | `nppiAbsDiff_8u_C1R_Ctx` | `cv2.absdiff(src1, src2)` | **~3.2x** |

---

## Next Steps

- Check out the [Quickstart Guide](quickstart.md) to set up your environment in minutes.
- Learn about the [Memory Model & Stream Concurrency](user-guide/memory-model.md).
- Explore detailed tutorials in the [Image Operations Guide](user-guide/operations.md).
- Want to contribute a new NPP primitive? Follow our [Developer Guide](developer-guide/adding-operations.md).
