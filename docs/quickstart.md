# Quickstart Guide

This guide walks you through setting up the NPP Python bindings, verifying your GPU installation, and running your first accelerated image pipeline.

---

## Prerequisites

Before starting, ensure your host environment meets the following requirements:

- **NVIDIA GPU**: Pascal architecture or newer (Compute Capability $\ge 6.0$).
- **NVIDIA Driver**: Version compatible with your CUDA Toolkit (e.g. Driver $\ge 525$ for CUDA 12.x).
- **CUDA Toolkit**: CUDA 12.0+ installed with NPP development headers (typically in `/usr/local/cuda`).
- **Python**: 3.11, 3.12, or 3.13.
- **uv**: Fast Python package manager ([Astral uv](https://github.com/astral-sh/uv)).

> [!TIP]
> If you prefer a containerized setup without configuring local CUDA headers, see the [Docker & Jupyter Guide](docker.md).

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/example/npp-python-bindings.git
cd npp-python-bindings
```

### 2. Create the Virtual Environment

Using `uv`, create a virtual environment and sync development dependencies:

```bash
# Install standalone Python with full development headers
uv python install 3.13

# Create the environment
uv venv --python 3.13
source .venv/bin/activate

# Sync core and development dependencies
uv sync --dev
```

### 3. Build & Install the Nanobind Extension

Compile the C++ extension in editable mode using `scikit-build-core` and CMake/Ninja:

```bash
uv pip install -e . --no-build-isolation
```

> [!NOTE]
> The build automatically locates `nvcc`, CUDA headers (`/usr/local/cuda/include`), and NPP libraries (`nppicc`, `nppig`, `nppitc`, `nppidei`, `nppc`).

---

## Verifying the Installation

Run the automated test suite to ensure all CUDA kernels and pitch-aligned buffers operate correctly:

```bash
uv run pytest -v
```

Expected output:
```
tests/test_device_image.py::test_device_image_lifecycle PASSED
tests/test_device_image.py::test_numpy_roundtrip_8uc1 PASSED
tests/test_device_image.py::test_numpy_roundtrip_8uc3 PASSED
tests/test_device_image.py::test_cuda_array_interface PASSED
tests/test_ops.py::test_rgb_to_gray PASSED
tests/test_ops.py::test_gaussian_blur PASSED
tests/test_ops.py::test_threshold PASSED
tests/test_ops.py::test_resize PASSED
tests/test_ops.py::test_warp_affine PASSED
tests/test_ops.py::test_warp_perspective PASSED
tests/test_ops.py::test_sub PASSED
tests/test_ops.py::test_absdiff PASSED
...
============================= 16 passed in 0.82s ==============================
```

---

## First Pipeline: OpenCV to NPP

Here is a complete workflow comparing CPU OpenCV and GPU NPP:

```python
import numpy as np
import cv2
import npp

# 1. Create a synthetic test image or load from disk
h, w = 1080, 1920
img_bgr = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)

# 2. Upload to GPU
d_bgr = npp.DeviceImage.from_numpy(img_bgr)
print(f"Device Image: {d_bgr.width}x{d_bgr.height} with {d_bgr.channels} channels (pitch: {d_bgr.pitch})")

# 3. Convert BGR to Grayscale on GPU
d_gray = npp.rgb_to_gray(d_bgr, is_bgr=True)

# 4. Apply 5x5 Gaussian Blur
d_blur = npp.gaussian_blur(d_gray, ksize=5)

# 5. Apply Binary Thresholding
d_thresh = npp.threshold(d_blur, thresh=128, maxval=255, type=npp.ThresholdType.BINARY)

# 6. Synchronize GPU operations
npp.sync()

# 7. Download result back to NumPy
result_cpu = d_thresh.to_numpy()
```

---

## Zero-Copy PyTorch Interop

`DeviceImage` implements `__cuda_array_interface__`, enabling instant zero-copy conversion into PyTorch CUDA tensors:

```python
import torch
import npp

# Allocate directly on GPU
d_img = npp.DeviceImage(1920, 1080, channels=1)

# Zero-copy view into PyTorch tensor
tensor = torch.as_tensor(d_img, device="cuda")
print(tensor.shape)       # torch.Size([1080, 1920])
print(tensor.is_cuda)     # True
print(tensor.stride())    # (pitch, 1)

# Any modification in PyTorch is reflected in the DeviceImage without memory copy!
```

---

## Optimizing Throughput: Destination Pre-Allocation

In real-time processing loops (e.g. 60 FPS video streams), avoid allocating GPU memory on every frame. Pre-allocate destination buffers and pass `dst`:

```python
import npp

# Allocate reusable scratch buffers once
d_src = npp.DeviceImage(1920, 1080, channels=1)
d_dst = npp.DeviceImage(1920, 1080, channels=1)

# Processing loop (Zero GPU allocations inside the loop!)
for frame in video_stream:
    d_src.copy_from_numpy(frame)
    npp.gaussian_blur(d_src, ksize=5, dst=d_dst)
    # Process d_dst ...
```
