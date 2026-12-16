# NVIDIA NPP Python Bindings

Results from playing around with antigravity for the common use case of helping transition from prototype to production. Aside from this one-line disclaimer, everything in this repo is generated.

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

---

## Developer Guide: Adding New Operations (e.g. `nppiErode_8u_C1R`)

This guide provides a standardized workflow for adding new NPPI operations to the library. Both human contributors and AI agents should follow these steps to maintain architectural consistency, memory safety, and OpenCV API compatibility.

### Step 1: Identify the NPPI C API & CMake Linkage
1. Locate the operation in the CUDA toolkit headers (e.g. `/usr/local/cuda/include/nppi_*.h`).
   - For erosion: `nppiErode_8u_C1R_Ctx` is declared in `<nppi_morphological_operations.h>` and lives in `libnppim.so`.
2. Check `CMakeLists.txt`. If the required sub-library is not linked, add its CMake target (e.g. `CUDA::nppim`) to `target_link_libraries`:
   ```cmake
   target_link_libraries(_npp_c PRIVATE
       CUDA::cudart
       CUDA::nppc
       CUDA::nppig
       CUDA::nppicc
       CUDA::nppif
       CUDA::nppial
       CUDA::nppitc
       CUDA::nppim   # Add if introducing morphology operations
   )
   ```

### Step 2: Declare the C++ Wrapper in `src/cpp/ops.hpp`
Add the function declaration to namespace `npp_ops`. Accept `DeviceBuffer` references and an optional stream pointer:
```cpp
// In src/cpp/ops.hpp
void erode(const DeviceBuffer& src, DeviceBuffer& dst,
           const DeviceBuffer& mask, int anchor_x, int anchor_y,
           uintptr_t stream_ptr = 0);
```

### Step 3: Implement the C++ Function in `src/cpp/ops.cpp`
1. Include the relevant NPPI header (e.g., `#include <nppi_morphological_operations.h>`).
2. Validate inputs (channels, shapes, element sizes).
3. Initialize the stream context via `make_stream_context(reinterpret_cast<cudaStream_t>(stream_ptr))`.
4. Call the `_Ctx` variant and check the return code with `check_npp`:
```cpp
// In src/cpp/ops.cpp
void erode(const DeviceBuffer& src, DeviceBuffer& dst,
           const DeviceBuffer& mask, int anchor_x, int anchor_y,
           uintptr_t stream_ptr) {
    if (src.channels != 1 || dst.channels != 1) {
        throw std::invalid_argument("erode requires 1 channel (8uC1)");
    }
    if (src.width != dst.width || src.height != dst.height) {
        throw std::invalid_argument("erode requires src and dst dimensions to match");
    }

    NppStreamContext ctx = make_stream_context(reinterpret_cast<cudaStream_t>(stream_ptr));
    NppiSize roi = {src.width, src.height};
    NppiSize maskSize = {mask.width, mask.height};
    NppiPoint anchor = {anchor_x, anchor_y};

    NppStatus status = nppiErode_8u_C1R_Ctx(
        reinterpret_cast<const Npp8u*>(src.d_ptr), static_cast<Npp32s>(src.pitch),
        reinterpret_cast<Npp8u*>(dst.d_ptr), static_cast<Npp32s>(dst.pitch),
        roi,
        reinterpret_cast<const Npp8u*>(mask.d_ptr), maskSize, anchor,
        ctx);
    check_npp(status, "nppiErode_8u_C1R_Ctx failed");
}
```

### Step 4: Expose in Nanobind (`src/cpp/module.cpp`)
Register the function in the nanobind module `_npp_c`:
```cpp
// In src/cpp/module.cpp
m.def("erode", &npp_ops::erode,
      nb::arg("src"), nb::arg("dst"), nb::arg("mask"),
      nb::arg("anchor_x") = -1, nb::arg("anchor_y") = -1,
      nb::arg("stream") = 0,
      "Apply morphological erosion to 8uC1 image");
```

### Step 5: Implement the Python Functional API (`src/npp/functional.py`)
1. Design the Python function signature to mirror OpenCV (`cv2.erode(src, kernel, anchor=...)`).
2. Allocate a default `dst = DeviceImage(src.width, src.height, 1)` if `dst=None`.
3. Support passing `kernel` either as a `DeviceImage` or automatically uploading a `np.ndarray`.
4. Forward the stream pointer via `_to_stream_ptr(stream)`:
```python
# In src/npp/functional.py
def erode(
    src: DeviceImage,
    kernel: Union[DeviceImage, np.ndarray],
    anchor: Tuple[int, int] = (-1, -1),
    stream: Optional[Union[int, Any]] = None,
    dst: Optional[DeviceImage] = None,
) -> DeviceImage:
    """Apply morphological erosion to an 8uC1 image matching cv2.erode."""
    if src.channels != 1:
        raise ValueError("erode requires an 8uC1 image")

    if isinstance(kernel, np.ndarray):
        d_mask = DeviceImage.from_numpy(kernel, stream=stream)
    elif isinstance(kernel, DeviceImage):
        d_mask = kernel
    else:
        raise TypeError("kernel must be a numpy array or DeviceImage")

    ax, ay = anchor
    if ax < 0:
        ax = d_mask.width // 2
    if ay < 0:
        ay = d_mask.height // 2

    if dst is None:
        dst = DeviceImage(src.width, src.height, 1)

    _npp_c.erode(src._buf, dst._buf, d_mask._buf, ax, ay, _to_stream_ptr(stream))
    return dst
```
5. Export the function in `src/npp/__init__.py` and add its name to `__all__`.

### Step 6: Add Parity Unit Tests (`tests/test_ops.py`)
Create a test case comparing the NPPI output against the OpenCV reference:
```python
# In tests/test_ops.py
def test_erode(synthetic_gray):
    kernel = np.ones((3, 3), dtype=np.uint8)

    # OpenCV CPU reference
    cv_res = cv2.erode(synthetic_gray, kernel, borderType=cv2.BORDER_REPLICATE)

    # NPPI GPU execution
    d_gray = npp.DeviceImage.from_numpy(synthetic_gray)
    d_eroded = npp.erode(d_gray, kernel)
    npp_res = d_eroded.to_numpy()

    # Compare correlation
    corr = np.corrcoef(cv_res.flatten(), npp_res.flatten())[0, 1]
    assert corr > 0.98
```

### Step 7: Update Documentation

Consistent documentation is vital for both human users and AI coding assistants. When adding a new function or file, update documentation in the following locations:

#### A. Source Code Docstrings (Google Style)
In `src/npp/functional.py` (or your new module file), document the function with Google-style docstrings:
- Concise summary and mathematical formulation.
- Clear `Args`, `Returns`, and `Raises` sections with type hints.
- Note on OpenCV equivalence (e.g. `Matches cv2.erode(...)`).
> **Note**: Our documentation generator ([`mkdocstrings`](https://mkdocstrings.github.io/)) automatically parses these docstrings into interactive API references with signature formatting and source code inspection.

#### B. User Guide (`docs/user-guide/operations.md`)
Add an explanatory section describing:
- The mathematical background or algorithm.
- Parameter nuances (e.g., supported kernel sizes, anchor points, border types).
- A self-contained code snippet showing end-to-end usage.

#### C. If Adding a New File or Submodule
If your changes introduce a new Python module (e.g., `src/npp/morphology.py`) or a new documentation topic:
1. **Export symbols**: In `src/npp/__init__.py`, import the new functions/classes and add them to `__all__`.
2. **Create API doc page**: Add `docs/api/<module_name>.md` with the `mkdocstrings` plugin directive:
   ```markdown
   # `npp.<module_name>`

   ::: npp.<module_name>
       options:
         show_root_heading: false
         show_source: true
         heading_level: 2
   ```
3. **Register in `mkdocs.yml`**: Add the new file to the navigation tree under `nav:` in `mkdocs.yml`:
   ```yaml
   nav:
     - API Reference:
         - npp.<module_name>: api/<module_name>.md
   ```
4. **C++ files**: If introducing a new C++ source file (e.g., `src/cpp/morphology.cpp`), register it in `CMakeLists.txt` inside `add_library(_npp_c MODULE ...)` and document any new C++ classes in `docs/developer-guide/architecture.md`.

#### D. Update `README.md`
Add the new primitive to the **Supported Operations** table in `README.md` with:
- Operation name (e.g. `erode`)
- NPPI kernel name (e.g. `nppiErode_8u_C1R_Ctx`)
- OpenCV equivalent (e.g. `cv2.erode(src, kernel)`)

#### E. Verify Documentation Build
Ensure there are no broken links, malformed markdown, or docstring parsing errors:
```bash
uv run mkdocs build --strict
```

---

### Step 8: Build and Verify
```bash
# Rebuild the editable package
uv pip install -e .

# Run the test suite on host
uv run pytest -v tests/

# Run the test suite inside Docker
docker compose run --rm npp-jupyter uv run pytest -v tests/

# Verify documentation builds cleanly
uv run mkdocs build --strict
```

---

## 📚 Documentation Site

We provide a comprehensive documentation site built with [Material for MkDocs](https://squidfunk.github.io/mkdocs-material/) and [mkdocstrings](https://mkdocstrings.github.io/):

- **Local Preview Server**:
  ```bash
  uv run mkdocs serve
  ```
  Then open `http://127.0.0.1:8000` in your browser for live-reloading documentation.

- **Static Site Build**:
  ```bash
  uv run mkdocs build --strict
  ```
  Builds HTML files into `./site/`.


