# NVIDIA NPP Python Bindings

High-performance Python bindings for **NVIDIA NPPI (NVIDIA Performance Primitives - Image Processing)** built with [nanobind](https://github.com/wjakob/nanobind) and [scikit-build-core](https://github.com/scikit-build/scikit-build-core).

Designed to make migrating CPU prototypes (OpenCV / NumPy) to GPU-accelerated production pipelines seamless, intuitive, and blisteringly fast.

---

## Key Features

- **Pitched GPU Memory (`DeviceImage`)**: Allocates hardware pitch-aligned memory via `cudaMallocPitch` for optimal coalescing and GPU memory bandwidth.
- **Zero-Copy Interoperability**: Implements `__cuda_array_interface__` (version 3), enabling zero-copy sharing with **PyTorch** CUDA tensors and **CuPy** arrays.
- **OpenCV Parity**: Functional API signatures match OpenCV conventions (including automatic handling of affine and perspective transformation matrices).
- **Modern Build Stack**: Uses `nanobind` for fast compile times and compact binaries, managed with [`uv`](https://github.com/astral-sh/uv).
- **Containerized GPU Lab**: Includes Docker and Docker Compose setup for running JupyterLab with persistent notebooks.

---

## Supported Operations (8uC1 & 8uC3)

| Python Function | Input | Output | Underlying NPPI Function | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `npp.rgb_to_gray(src, is_bgr=True)` | 8uC3 | 8uC1 | `nppiColorToGray_8u_C3C1R_Ctx` | BT.601 coefficients matching `cv2.cvtColor` |
| `npp.gaussian_blur(src, ksize=3)` | 8uC1 | 8uC1 | `nppiFilterGaussBorder_8u_C1R_Ctx` | Replicate border; ksize in `{3, 5, 7, 9, 11, 13, 15}` |
| `npp.threshold(src, thresh, maxval, type)` | 8uC1 | 8uC1 | `nppiCompareC_8u_C1R_Ctx` / `LTValGTVal` | Supports `binary`, `binary_inv`, `trunc`, `tozero`, `tozero_inv` |
| `npp.resize(src, dsize, interpolation)` | 8uC1 | 8uC1 | `nppiResize_8u_C1R_Ctx` | Nearest, Linear, Cubic, Lanczos |
| `npp.warp_affine(src, M, dsize)` | 8uC1 | 8uC1 | `nppiWarpAffineBack_8u_C1R_Ctx` | Drop-in OpenCV 2x3 matrix parity |
| `npp.warp_perspective(src, M, dsize)` | 8uC1 | 8uC1 | `nppiWarpPerspectiveBack_8u_C1R_Ctx` | Drop-in OpenCV 3x3 matrix parity |
| `npp.sub(src1, src2)` | 8uC1, 8uC1 | 8uC1 | `nppiSub_8u_C1RSfs_Ctx` | Saturated subtraction `src1 - src2` |
| `npp.absdiff(src1, src2)` | 8uC1, 8uC1 | 8uC1 | `nppiAbsDiff_8u_C1R_Ctx` | Absolute difference `|src1 - src2|` |

---

## Quickstart

```python
import cv2
import npp

# 1. Load an image with OpenCV on CPU
img_bgr = cv2.imread("input.jpg")

# 2. Upload to pitch-aligned GPU memory
d_bgr = npp.DeviceImage.from_numpy(img_bgr)

# 3. GPU Pipeline (runs entirely in CUDA VRAM)
d_gray = npp.rgb_to_gray(d_bgr, is_bgr=True)
d_blurred = npp.gaussian_blur(d_gray, ksize=5)
d_thresh = npp.threshold(d_blurred, thresh=128, maxval=255, thresh_type="binary")
d_resized = npp.resize(d_thresh, (640, 480), interpolation=npp.InterpolationMode.LINEAR)

# 4. Download result back to NumPy host array
result = d_resized.to_numpy()
```

### PyTorch Zero-Copy Interop

`DeviceImage` implements `__cuda_array_interface__`, enabling seamless conversion without copying data between Python libraries:

```python
import torch
import npp

# Pass DeviceImage directly into PyTorch
d_img = npp.DeviceImage(640, 480, 1)
torch_tensor = torch.as_tensor(d_img, device="cuda")
print(torch_tensor.shape)  # torch.Size([480, 640])
```

---

## Local Installation (UV)

### Prerequisites
- Linux with NVIDIA Driver and CUDA Toolkit (>= 12.0)
- [`uv`](https://docs.astral.sh/uv/) package manager

### Build and Install
```bash
# Clone the repository
git clone https://github.com/example/npp-python-bindings.git
cd npp-python-bindings

# Sync dependencies and build extension in editable mode
uv sync --dev
uv pip install -e .
```

---

## Containerized Environment (Docker & Docker Compose)

A complete GPU-accelerated development environment with JupyterLab is provided using Docker.

### Requirements
- Docker and Docker Compose (v2+)
- NVIDIA Container Toolkit (`nvidia-container-toolkit`)

### Starting JupyterLab
```bash
docker compose up -d
```
Once started, open **[http://localhost:8888/lab](http://localhost:8888/lab)** in your browser. All authentication is disabled for local convenience.

### Persistent Notebooks & Live Code Reloading
- The host's `./notebooks` directory is mounted to `/workspace/notebooks`. Any notebooks or experiments you create inside JupyterLab are saved directly on the host.
- The host's `./src` directory is mounted to `/workspace/src`. Python modifications on the host are immediately available inside the container without rebuilding.

### Stopping the Container
```bash
docker compose down
```

---

## Starter Notebook

An interactive starter notebook is located at [`notebooks/quickstart.ipynb`](notebooks/quickstart.ipynb):

- Verifies CUDA and NPP installation.
- Demonstrates synthetic image creation and host-device memory transfers.
- Walks through each of the 8 GPU image processing operations with side-by-side Matplotlib visualizations.

---

## Tests & Benchmarks

### Running Tests

#### On Host:
```bash
uv run pytest -v tests/
```

#### Inside Docker:
```bash
docker compose run --rm npp-jupyter uv run pytest -v tests/
```

All 16 unit tests verify GPU pitch allocation, memory transfers, and strict numerical parity against OpenCV CPU implementations.

### Running Parity & Performance Benchmark
```bash
uv run python examples/opencv_vs_nppi.py
```
This runs a side-by-side benchmark on a 1080p test pattern, outputs numerical correlations and latency comparisons, and saves a visual comparison chart to `examples/nppi_vs_opencv_comparison.png`.
