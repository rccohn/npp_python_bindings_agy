# Adding New NPP Operations

This guide provides a standardized, end-to-end recipe for extending this library with additional NVIDIA NPP primitives.

We use **`nppiErode_8u_C1R` (Morphological Erosion)** as a concrete reference example throughout this guide.

> [!IMPORTANT]
> To maintain the architectural integrity of the library, all new operations must follow the 6-layer design pattern described below.

---

## The 6-Layer Architecture Pattern

Adding an operation requires touching exactly six locations across the C++ and Python codebase:

```mermaid
flowchart TD
    subgraph NPP_C ["1. NVIDIA NPP C Library"]
        npp_c["nppiMorphology.h / nppiFilter.h"]
    end

    subgraph Cpp_Engine ["2. C++ Binding Engine"]
        ops_h["src/cpp/ops.hpp (Declaration)"]
        ops_cpp["src/cpp/ops.cpp (Stream Context & Kernel)"]
        module_cpp["src/cpp/module.cpp (nanobind Export)"]
    end

    subgraph Python_API ["3. Pythonic Wrapper"]
        functional_py["src/npp/functional.py (Validation, Defaults, Dst)"]
        init_py["src/npp/__init__.py (Public Export)"]
    end

    subgraph Verification ["4. Automated Testing"]
        test_py["tests/test_ops.py (OpenCV Parity Verification)"]
    end

    npp_c --> ops_cpp
    ops_h --> ops_cpp
    ops_cpp --> module_cpp
    module_cpp --> functional_py
    functional_py --> init_py
    init_py --> test_py
```

---

## Step 1: Identify the NPP C API & Header

1. Consult the official [NVIDIA 2D Image Processing (NPPI) Documentation](https://docs.nvidia.com/cuda/npp/nppi.html).
2. Find the function signature and required header.
   For erosion:
   - Header: `#include <nppi_morphology_operations.h>` or `#include <npp.h>`
   - Link Library: CMake already links `nppim`, `nppicc`, `nppig`, `nppitc`, `nppidei`, `nppc`.
   - Function Signature:
     ```cpp
     NppStatus nppiErode_8u_C1R_Ctx(
         const Npp8u* pSrc,
         int nSrcStep,
         Npp8u* pDst,
         int nDstStep,
         NppiSize oSizeROI,
         const Npp8u* pMask,
         NppiSize oMaskSize,
         NppiPoint oAnchor,
         NppStreamContext nppStreamCtx
     );
     ```

---

## Step 2: Declare in `src/cpp/ops.hpp`

Add the declaration to [`src/cpp/ops.hpp`](file:///home/ryan/Documents/antigravity-projects/npp-python-bindings/src/cpp/ops.hpp).

```cpp
void erode(
    const std::shared_ptr<DeviceBuffer>& src,
    std::shared_ptr<DeviceBuffer>& dst,
    int mask_width,
    int mask_height,
    int anchor_x,
    int anchor_y,
    uintptr_t stream_ptr = 0
);
```

---

## Step 3: Implement in `src/cpp/ops.cpp`

Implement the kernel call in [`src/cpp/ops.cpp`](file:///home/ryan/Documents/antigravity-projects/npp-python-bindings/src/cpp/ops.cpp). Follow these rules:

1. Validate input shapes and channel counts.
2. Initialize `NppStreamContext` via `StreamContextManager::get_context(stream)`.
3. Allocate any required device scratch memory (such as structured element masks).
4. Check `NppStatus` and throw descriptive `std::runtime_error` on failure.

```cpp
#include <nppi_morphology_operations.h>

void erode(
    const std::shared_ptr<DeviceBuffer>& src,
    std::shared_ptr<DeviceBuffer>& dst,
    int mask_width,
    int mask_height,
    int anchor_x,
    int anchor_y,
    uintptr_t stream_ptr
) {
    if (!src || !dst) {
        throw std::invalid_argument("erode: null buffer passed");
    }
    if (src->channels() != 1 || dst->channels() != 1) {
        throw std::invalid_argument("erode: only 8uC1 images supported");
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    NppStreamContext ctx = StreamContextManager::get_context(stream);

    NppiSize oSizeROI = { src->width(), src->height() };
    NppiSize oMaskSize = { mask_width, mask_height };
    NppiPoint oAnchor = { anchor_x, anchor_y };

    // Example with a default 3x3 rectangular box structuring element on device
    NppStatus status = nppiErode_8u_C1R_Ctx(
        static_cast<const Npp8u*>(src->data()),
        static_cast<int>(src->pitch()),
        static_cast<Npp8u*>(dst->data()),
        static_cast<int>(dst->pitch()),
        oSizeROI,
        /*pMask=*/nullptr, // or device mask pointer
        oMaskSize,
        oAnchor,
        ctx
    );

    if (status != NPP_SUCCESS) {
        throw std::runtime_error("nppiErode_8u_C1R_Ctx failed with code " + std::to_string(status));
    }
}
```

---

## Step 4: Register in `src/cpp/module.cpp`

Bind the C++ function to the nanobind module [`src/cpp/module.cpp`](file:///home/ryan/Documents/antigravity-projects/npp-python-bindings/src/cpp/module.cpp):

```cpp
m.def("erode", &erode,
      nb::arg("src"),
      nb::arg("dst"),
      nb::arg("mask_width") = 3,
      nb::arg("mask_height") = 3,
      nb::arg("anchor_x") = 1,
      nb::arg("anchor_y") = 1,
      nb::arg("stream") = 0,
      "Morphological erosion on 8uC1 image");
```

---

## Step 5: Add Python API in `src/npp/functional.py`

Wrap the C-level function with a user-friendly, OpenCV-compatible Python signature:

1. Automatic destination allocation if `dst is None`.
2. Support `stream=None` or PyTorch `torch.cuda.Stream`.
3. Comprehensive Google-style docstrings with mathematical definitions.

```python
def erode(
    src: DeviceImage,
    ksize: int = 3,
    stream: Optional[Union[int, Any]] = None,
    dst: Optional[DeviceImage] = None,
) -> DeviceImage:
    """
    Perform morphological erosion on an 8uC1 image.

    Matches `cv2.erode(src, kernel)`.

    Args:
        src: 1-channel input DeviceImage.
        ksize: Structuring element size.
        stream: Optional CUDA stream or integer pointer.
        dst: Optional pre-allocated destination DeviceImage.

    Returns:
        Eroded DeviceImage.
    """
    if src.channels != 1:
        raise ValueError("erode requires an 8uC1 image")
    if dst is None:
        dst = DeviceImage(src.width, src.height, 1)

    anchor = ksize // 2
    _npp_c.erode(src._buf, dst._buf, ksize, ksize, anchor, anchor, _to_stream_ptr(stream))
    return dst
```

Export the function in [`src/npp/__init__.py`](file:///home/ryan/Documents/antigravity-projects/npp-python-bindings/src/npp/__init__.py):

```python
__all__ = [
    ...,
    "erode",
]
```

---

## Step 6: Add Parity Test in `tests/test_ops.py`

Verify strict numerical accuracy against the equivalent OpenCV implementation:

```python
def test_erode():
    h, w = 120, 160
    np_img = np.random.randint(0, 256, (h, w), dtype=np.uint8)
    
    # 1. GPU NPP execution
    d_src = DeviceImage.from_numpy(np_img)
    d_out = npp.erode(d_src, ksize=3)
    npp_res = d_out.to_numpy()

    # 2. CPU OpenCV reference
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cv_res = cv2.erode(np_img, kernel)

    # 3. Assert equality
    np.testing.assert_allclose(npp_res, cv_res, atol=1)
```

---

## Step 7: Update Documentation

Consistent documentation is vital for both human users and AI coding assistants. When adding a new function or file, update documentation in the following locations:

### A. Source Code Docstrings (Google Style)
In `src/npp/functional.py` (or your new module file), document the function with Google-style docstrings:
- Concise summary and mathematical formulation.
- Clear `Args`, `Returns`, and `Raises` sections with type hints.
- Note on OpenCV equivalence (e.g. `Matches cv2.erode(...)`).
> **Note**: Our documentation generator ([`mkdocstrings`](https://mkdocstrings.github.io/)) automatically parses these docstrings into interactive API references with signature formatting and source code inspection.

### B. User Guide (`docs/user-guide/operations.md`)
Add an explanatory section describing:
- The mathematical background or algorithm.
- Parameter nuances (e.g., supported kernel sizes, anchor points, border types).
- A self-contained code snippet showing end-to-end usage.

### C. If Adding a New File or Submodule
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

### D. Update `README.md`
Add the new primitive to the **Supported Operations** table in `README.md` with:
- Operation name (e.g. `erode`)
- NPPI kernel name (e.g. `nppiErode_8u_C1R_Ctx`)
- OpenCV equivalent (e.g. `cv2.erode(src, kernel)`)

### E. Verify Documentation Build
Ensure there are no broken links, malformed markdown, or docstring parsing errors:
```bash
uv run mkdocs build --strict
```

---

## Step 8: Build and Verify

```bash
# Rebuild the C++ extension in-place
uv pip install -e . --no-build-isolation

# Run test suite
uv run pytest -v -k test_erode

# Run doc build in strict mode
uv run mkdocs build --strict
```
