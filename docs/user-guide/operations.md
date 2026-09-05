# Image Operations Guide

This guide covers all supported image operations in detail, including mathematical definitions, OpenCV equivalence, parameter nuances, and practical usage recipes.

---

## 1. Color Conversion: `rgb_to_gray`

Converts a 3-channel (`8uC3`) color image to a 1-channel (`8uC1`) grayscale image using standard ITU-R BT.601 luminance coefficients:

$$Y = 0.299 \cdot R + 0.587 \cdot G + 0.114 \cdot B$$

### Syntax & Arguments
```python
d_gray = npp.rgb_to_gray(
    src: npp.DeviceImage,
    is_bgr: bool = True,
    stream: Optional[Union[int, Any]] = None,
    dst: Optional[npp.DeviceImage] = None,
) -> npp.DeviceImage
```

- **`is_bgr`**: Set to `True` (default) if image channel order is BGR (standard for OpenCV `cv2.imread`), or `False` if RGB (standard for PIL/Matplotlib).
- **Parity**: Exact match with `cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)`.

---

## 2. Smoothing: `gaussian_blur`

Applies a 2D Gaussian convolution filter with replicate border padding.

### Supported Kernel Sizes
NPP provides pre-compiled optimal kernels for square odd dimensions:
$$\text{ksize} \in \{3, 5, 7, 9, 11, 13, 15\}$$

Kernel standard deviation follows OpenCV's automatic calculation:
$$\sigma = 0.4 + (\text{ksize} / 2) \cdot 0.6$$

### Syntax & Arguments
```python
d_blur = npp.gaussian_blur(
    src: npp.DeviceImage,
    ksize: int = 3,
    stream: Optional[Union[int, Any]] = None,
    dst: Optional[npp.DeviceImage] = None,
) -> npp.DeviceImage
```

- **Parity**: Matches `cv2.GaussianBlur(src, (ksize, ksize), borderType=cv2.BORDER_REPLICATE)`.

---

## 3. Pixel Segmentation: `threshold`

Performs fixed-level thresholding with OpenCV-compatible saturation and behavior.

### Threshold Modes

| `ThresholdType` | Mathematical Definition |
| :--- | :--- |
| `BINARY` | $\text{dst}(x,y) = \text{maxval} \quad \text{if } \text{src}(x,y) > \text{thresh} \quad \text{else } 0$ |
| `BINARY_INV` | $\text{dst}(x,y) = 0 \quad \text{if } \text{src}(x,y) > \text{thresh} \quad \text{else } \text{maxval}$ |
| `TRUNC` | $\text{dst}(x,y) = \text{thresh} \quad \text{if } \text{src}(x,y) > \text{thresh} \quad \text{else } \text{src}(x,y)$ |
| `TOZERO` | $\text{dst}(x,y) = \text{src}(x,y) \quad \text{if } \text{src}(x,y) > \text{thresh} \quad \text{else } 0$ |
| `TOZERO_INV` | $\text{dst}(x,y) = 0 \quad \text{if } \text{src}(x,y) > \text{thresh} \quad \text{else } \text{src}(x,y)$ |

### Syntax & Arguments
```python
d_thresh = npp.threshold(
    src: npp.DeviceImage,
    thresh: float,
    maxval: float = 255.0,
    type: npp.ThresholdType = npp.ThresholdType.BINARY,
    stream: Optional[Union[int, Any]] = None,
    dst: Optional[npp.DeviceImage] = None,
) -> npp.DeviceImage
```

---

## 4. Geometric Scaling: `resize`

Resizes an image using hardware-accelerated spatial interpolation.

### Supported Interpolation Modes
- `npp.InterpolationMode.NEAREST`
- `npp.InterpolationMode.LINEAR` (Bilinear - default)
- `npp.InterpolationMode.CUBIC` (Bicubic)
- `npp.InterpolationMode.LANCZOS` (Lanczos 8-lobed sinc)
- `npp.InterpolationMode.SUPER` (Super-sampling, ideal for extreme downscaling)

### Syntax & Arguments
```python
d_resized = npp.resize(
    src: npp.DeviceImage,
    dsize: Tuple[int, int],  # (width, height)
    interpolation: npp.InterpolationMode = npp.InterpolationMode.LINEAR,
    stream: Optional[Union[int, Any]] = None,
    dst: Optional[npp.DeviceImage] = None,
) -> npp.DeviceImage
```

> [!NOTE]
> Like OpenCV, `dsize` is specified in `(width, height)` coordinate order.

---

## 5. Geometric Transformation: `warp_affine`

Transforms an image using an affine transformation matrix ($2 \times 3$).

$$\begin{bmatrix} x' \\ y' \end{bmatrix} = M \begin{bmatrix} x \\ y \\ 1 \end{bmatrix} = \begin{bmatrix} M_{00} & M_{01} & M_{02} \\ M_{10} & M_{11} & M_{12} \end{bmatrix} \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}$$

### Automated Matrix Inversion
In OpenCV, `cv2.warpAffine` accepts the forward transformation matrix $M_{\text{src} \to \text{dst}}$ by default, and inverts it internally for backward pixel lookup.

NVIDIA NPP's `nppiWarpAffineBack` requires the backward matrix $M_{\text{dst} \to \text{src}}$. **Our Python wrapper automatically inverts $M$ when `inverse_map=False` (default)**, meaning you can pass your existing OpenCV transformation matrices directly without modification!

```python
import numpy as np
import cv2
import npp

# Generate a 30-degree rotation around image center using OpenCV
center = (w / 2, h / 2)
M = cv2.getRotationMatrix2D(center, angle=30.0, scale=1.0)

# Apply directly on GPU
d_warped = npp.warp_affine(
    d_src,
    M,
    dsize=(w, h),
    interpolation=npp.InterpolationMode.LINEAR,
)
```

---

## 6. Projective Transformation: `warp_perspective`

Applies a projective (homography) transformation using a $3 \times 3$ matrix.

$$\begin{bmatrix} x' \\ y' \\ w' \end{bmatrix} = H \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}, \quad \tilde{x} = \frac{x'}{w'}, \quad \tilde{y} = \frac{y'}{w'}$$

Just like `warp_affine`, `warp_perspective` automatically handles matrix inversion to match `cv2.warpPerspective`:

```python
# 4-point perspective transform
src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
dst_pts = np.float32([[50, 80], [w - 30, 40], [w - 80, h - 20], [70, h - 50]])
H = cv2.getPerspectiveTransform(src_pts, dst_pts)

d_warped = npp.warp_perspective(
    d_src,
    H,
    dsize=(w, h),
    interpolation=npp.InterpolationMode.LINEAR,
)
```

---

## 7. Arithmetic: `sub` & `absdiff`

### `sub` (Saturated Subtraction)
Computes element-wise difference saturated to the range $[0, 255]$:
$$\text{dst}(x,y) = \max(0, \text{src1}(x,y) - \text{src2}(x,y))$$

```python
d_diff = npp.sub(d_src1, d_src2)
```

> [!NOTE]
> In NPP's underlying C API, `nppiSub(pSrc1, pSrc2)` computes `pSrc2 - pSrc1`. Our wrapper transparently reverses the arguments in C++ so that `npp.sub(A, B)` computes $A - B$, matching `cv2.subtract(A, B)`.

### `absdiff` (Absolute Difference)
Computes absolute element-wise difference:
$$\text{dst}(x,y) = |\text{src1}(x,y) - \text{src2}(x,y)|$$

```python
d_abs = npp.absdiff(d_src1, d_src2)
```
Matches `cv2.absdiff(src1, src2)`. Ideal for background subtraction and motion detection.
