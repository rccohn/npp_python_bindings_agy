from typing import Any, Optional, Tuple, Union
import numpy as np
from . import _npp_c
from .enums import InterpolationMode, ThresholdType
from .image import DeviceImage

def _to_stream_ptr(stream: Optional[Union[int, Any]]) -> int:
    return DeviceImage._extract_stream_ptr(stream)

def rgb_to_gray(
    src: DeviceImage,
    is_bgr: bool = True,
    stream: Optional[Union[int, Any]] = None,
    dst: Optional[DeviceImage] = None,
) -> DeviceImage:
    """
    Convert a 3-channel (8uC3) color image to a 1-channel (8uC1) grayscale image.

    Uses ITU-R BT.601 standard luminance coefficients:
    $Y = 0.299 \\cdot R + 0.587 \\cdot G + 0.114 \\cdot B$.
    Matches `cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)` or `cv2.COLOR_RGB2GRAY`.

    Args:
        src: 3-channel input DeviceImage.
        is_bgr: True if input color ordering is BGR (OpenCV default), False if RGB.
        stream: Optional CUDA stream.
        dst: Optional pre-allocated destination DeviceImage of shape `(H, W)`.

    Returns:
        Grayscale DeviceImage (8uC1).

    Raises:
        ValueError: If src does not have 3 channels or dst has mismatched dimensions.
    """
    if src.channels != 3:
        raise ValueError(f"rgb_to_gray requires an image with 3 channels, got {src.channels}")
    if dst is None:
        dst = DeviceImage(src.width, src.height, 1)
    elif dst.width != src.width or dst.height != src.height or dst.channels != 1:
        raise ValueError("Provided dst does not match required (width, height, 1)")

    _npp_c.rgb_to_gray(src._buf, dst._buf, is_bgr, _to_stream_ptr(stream))
    return dst

def gaussian_blur(
    src: DeviceImage,
    ksize: int = 3,
    stream: Optional[Union[int, Any]] = None,
    dst: Optional[DeviceImage] = None,
) -> DeviceImage:
    """
    Smooth an 8uC1 image using a Gaussian filter kernel with replicate boundary padding.

    Uses NPP's hardware-accelerated `nppiFilterGaussBorder_8u_C1R_Ctx`. Kernel sigma
    follows $\\sigma = 0.4 + (\\text{ksize} / 2) \\cdot 0.6$. Matches `cv2.GaussianBlur`.

    Args:
        src: 1-channel input DeviceImage.
        ksize: Square kernel size; must be one of {3, 5, 7, 9, 11, 13, 15}. Defaults to 3.
        stream: Optional CUDA stream.
        dst: Optional pre-allocated destination DeviceImage of identical size.

    Returns:
        Filtered DeviceImage (8uC1).

    Raises:
        ValueError: If src does not have 1 channel or ksize is invalid.
    """
    if src.channels != 1:
        raise ValueError("gaussian_blur currently requires an 8uC1 image")
    if dst is None:
        dst = DeviceImage(src.width, src.height, 1)
    elif dst.width != src.width or dst.height != src.height or dst.channels != 1:
        raise ValueError("Provided dst does not match required (width, height, 1)")

    _npp_c.gaussian_blur(src._buf, dst._buf, ksize, _to_stream_ptr(stream))
    return dst

def threshold(
    src: DeviceImage,
    thresh: int,
    maxval: int = 255,
    thresh_type: Union[int, ThresholdType, str] = ThresholdType.BINARY,
    stream: Optional[Union[int, Any]] = None,
    dst: Optional[DeviceImage] = None,
) -> DeviceImage:
    """
    Apply a threshold operation to each pixel of an 8uC1 image.

    Matches the behavior of `cv2.threshold` for standard modes:
    - `BINARY`: `dst(x, y) = maxval if src(x, y) > thresh else 0`
    - `BINARY_INV`: `dst(x, y) = 0 if src(x, y) > thresh else maxval`
    - `TRUNC`: `dst(x, y) = thresh if src(x, y) > thresh else src(x, y)`
    - `TOZERO`: `dst(x, y) = src(x, y) if src(x, y) > thresh else 0`
    - `TOZERO_INV`: `dst(x, y) = 0 if src(x, y) > thresh else src(x, y)`

    Args:
        src: 1-channel input DeviceImage.
        thresh: Threshold value (0-255).
        maxval: Maximum replacement value when threshold condition is met (0-255). Defaults to 255.
        thresh_type: Type of thresholding (`ThresholdType` enum, int, or string name). Defaults to BINARY.
        stream: Optional CUDA stream.
        dst: Optional pre-allocated destination DeviceImage.

    Returns:
        Thresholded DeviceImage (8uC1).
    """
    if src.channels != 1:
        raise ValueError("threshold requires an 8uC1 image")
    if isinstance(thresh_type, str):
        mapping = {
            "binary": ThresholdType.BINARY,
            "binary_inv": ThresholdType.BINARY_INV,
            "trunc": ThresholdType.TRUNC,
            "tozero": ThresholdType.TOZERO,
            "tozero_inv": ThresholdType.TOZERO_INV,
        }
        if thresh_type.lower() not in mapping:
            raise ValueError(f"Unknown threshold type: {thresh_type}")
        thresh_type = mapping[thresh_type.lower()]

    if dst is None:
        dst = DeviceImage(src.width, src.height, 1)
    elif dst.width != src.width or dst.height != src.height or dst.channels != 1:
        raise ValueError("Provided dst does not match required (width, height, 1)")

    _npp_c.threshold(src._buf, dst._buf, int(thresh), int(maxval), int(thresh_type), _to_stream_ptr(stream))
    return dst

def resize(
    src: DeviceImage,
    dsize: Tuple[int, int],
    interpolation: Union[int, InterpolationMode] = InterpolationMode.LINEAR,
    stream: Optional[Union[int, Any]] = None,
    dst: Optional[DeviceImage] = None,
) -> DeviceImage:
    """
    Resize an 8uC1 image to target dimensions `dsize = (width, height)`.

    Uses `nppiResize_8u_C1R_Ctx`. Matches `cv2.resize`.

    Args:
        src: 1-channel input DeviceImage.
        dsize: Target size tuple `(dst_width, dst_height)`.
        interpolation: Interpolation mode (`NEAREST`, `LINEAR`, `CUBIC`, `LANCZOS`).
                       Defaults to `LINEAR`.
        stream: Optional CUDA stream.
        dst: Optional pre-allocated destination DeviceImage matching `dsize`.

    Returns:
        Resized DeviceImage (8uC1) of dimensions `dsize`.
    """
    if src.channels != 1:
        raise ValueError("resize requires an 8uC1 image")
    dst_w, dst_h = dsize
    if dst is None:
        dst = DeviceImage(dst_w, dst_h, 1)
    elif dst.width != dst_w or dst.height != dst_h or dst.channels != 1:
        raise ValueError(f"Provided dst does not match target dsize {dsize}")

    _npp_c.resize(src._buf, dst._buf, int(interpolation), _to_stream_ptr(stream))
    return dst

def warp_affine(
    src: DeviceImage,
    M: Union[np.ndarray, list],
    dsize: Tuple[int, int],
    interpolation: Union[int, InterpolationMode] = InterpolationMode.LINEAR,
    inverse_map: bool = False,
    stream: Optional[Union[int, Any]] = None,
    dst: Optional[DeviceImage] = None,
) -> DeviceImage:
    """
    Apply a 2x3 affine transformation matrix to an 8uC1 image.

    Drop-in replacement for `cv2.warpAffine`. By default, `M` is the standard
    forward transformation matrix (from source to destination). The inverse is computed
    automatically for the underlying backward mapping kernel `nppiWarpAffineBack`.

    Args:
        src: 1-channel input DeviceImage.
        M: 2x3 transformation matrix (from `cv2.getRotationMatrix2D` or `cv2.getAffineTransform`).
        dsize: Output image dimensions `(dst_width, dst_height)`.
        interpolation: Interpolation mode (`LINEAR`, `NEAREST`, `CUBIC`). Defaults to LINEAR.
        inverse_map: Set to True if `M` is already the inverse (destination to source) mapping matrix.
        stream: Optional CUDA stream.
        dst: Optional pre-allocated destination DeviceImage.

    Returns:
        Warped DeviceImage (8uC1) of size `dsize`.
    """
    if src.channels != 1:
        raise ValueError("warp_affine requires an 8uC1 image")
    M_mat = np.asarray(M, dtype=np.float64)
    if M_mat.shape != (2, 3):
        raise ValueError(f"Expected 2x3 transformation matrix, got shape {M_mat.shape}")

    if not inverse_map:
        # Invert forward affine transform to get backward mapping for NPPI:
        # [A | b] -> [A^-1 | -A^-1 * b]
        A = M_mat[:, :2]
        b = M_mat[:, 2:]
        A_inv = np.linalg.inv(A)
        b_inv = -A_inv @ b
        M_mat = np.hstack([A_inv, b_inv])

    dst_w, dst_h = dsize
    if dst is None:
        dst = DeviceImage(dst_w, dst_h, 1)
    elif dst.width != dst_w or dst.height != dst_h or dst.channels != 1:
        raise ValueError(f"Provided dst does not match target dsize {dsize}")

    _npp_c.warp_affine(
        src._buf, dst._buf,
        float(M_mat[0, 0]), float(M_mat[0, 1]), float(M_mat[0, 2]),
        float(M_mat[1, 0]), float(M_mat[1, 1]), float(M_mat[1, 2]),
        int(interpolation), _to_stream_ptr(stream)
    )
    return dst

def warp_perspective(
    src: DeviceImage,
    M: Union[np.ndarray, list],
    dsize: Tuple[int, int],
    interpolation: Union[int, InterpolationMode] = InterpolationMode.LINEAR,
    inverse_map: bool = False,
    stream: Optional[Union[int, Any]] = None,
    dst: Optional[DeviceImage] = None,
) -> DeviceImage:
    """
    Apply a 3x3 perspective (projective) transformation matrix to an 8uC1 image.

    Drop-in replacement for `cv2.warpPerspective`. By default, `M` is the standard
    forward transformation matrix (from `cv2.getPerspectiveTransform`). The inverse is
    computed automatically for `nppiWarpPerspectiveBack`.

    Args:
        src: 1-channel input DeviceImage.
        M: 3x3 transformation matrix.
        dsize: Output image dimensions `(dst_width, dst_height)`.
        interpolation: Interpolation mode (`LINEAR`, `NEAREST`, `CUBIC`). Defaults to LINEAR.
        inverse_map: Set to True if `M` is already the inverse mapping matrix.
        stream: Optional CUDA stream.
        dst: Optional pre-allocated destination DeviceImage.

    Returns:
        Warped DeviceImage (8uC1) of size `dsize`.
    """
    if src.channels != 1:
        raise ValueError("warp_perspective requires an 8uC1 image")
    M_mat = np.asarray(M, dtype=np.float64)
    if M_mat.shape != (3, 3):
        raise ValueError(f"Expected 3x3 transformation matrix, got shape {M_mat.shape}")

    if not inverse_map:
        M_mat = np.linalg.inv(M_mat)

    dst_w, dst_h = dsize
    if dst is None:
        dst = DeviceImage(dst_w, dst_h, 1)
    elif dst.width != dst_w or dst.height != dst_h or dst.channels != 1:
        raise ValueError(f"Provided dst does not match target dsize {dsize}")

    _npp_c.warp_perspective(
        src._buf, dst._buf,
        float(M_mat[0, 0]), float(M_mat[0, 1]), float(M_mat[0, 2]),
        float(M_mat[1, 0]), float(M_mat[1, 1]), float(M_mat[1, 2]),
        float(M_mat[2, 0]), float(M_mat[2, 1]), float(M_mat[2, 2]),
        int(interpolation), _to_stream_ptr(stream)
    )
    return dst

def sub(
    src1: DeviceImage,
    src2: DeviceImage,
    scale_factor: int = 0,
    stream: Optional[Union[int, Any]] = None,
    dst: Optional[DeviceImage] = None,
) -> DeviceImage:
    """
    Subtract `src2` from `src1` with unsigned saturation: $\\text{clamp}_{0..255}(src1 - src2)$.

    Matches `cv2.subtract(src1, src2)`.

    Args:
        src1: 1-channel first operand DeviceImage.
        src2: 1-channel second operand DeviceImage.
        scale_factor: Power-of-two scaling exponent ($2^{-\\text{scale\\_factor}}$). Defaults to 0 (unscaled).
        stream: Optional CUDA stream.
        dst: Optional pre-allocated destination DeviceImage.

    Returns:
        Difference DeviceImage (8uC1).
    """
    if src1.channels != 1 or src2.channels != 1:
        raise ValueError("sub requires 8uC1 images")
    if src1.width != src2.width or src1.height != src2.height:
        raise ValueError("src1 and src2 must have identical dimensions")

    if dst is None:
        dst = DeviceImage(src1.width, src1.height, 1)
    elif dst.width != src1.width or dst.height != src1.height or dst.channels != 1:
        raise ValueError("dst must match src dimensions")

    _npp_c.sub(src1._buf, src2._buf, dst._buf, scale_factor, _to_stream_ptr(stream))
    return dst

def absdiff(
    src1: DeviceImage,
    src2: DeviceImage,
    stream: Optional[Union[int, Any]] = None,
    dst: Optional[DeviceImage] = None,
) -> DeviceImage:
    """
    Calculate the absolute per-element difference: $|src1 - src2|$.

    Matches `cv2.absdiff(src1, src2)`.

    Args:
        src1: 1-channel first operand DeviceImage.
        src2: 1-channel second operand DeviceImage.
        stream: Optional CUDA stream.
        dst: Optional pre-allocated destination DeviceImage.

    Returns:
        Absolute difference DeviceImage (8uC1).
    """
    if src1.channels != 1 or src2.channels != 1:
        raise ValueError("absdiff requires 8uC1 images")
    if src1.width != src2.width or src1.height != src2.height:
        raise ValueError("src1 and src2 must have identical dimensions")

    if dst is None:
        dst = DeviceImage(src1.width, src1.height, 1)
    elif dst.width != src1.width or dst.height != src1.height or dst.channels != 1:
        raise ValueError("dst must match src dimensions")

    _npp_c.absdiff(src1._buf, src2._buf, dst._buf, _to_stream_ptr(stream))
    return dst

def sync(stream: Optional[Union[int, Any]] = None):
    """
    Block host execution until all queued operations in the specified stream (or device) complete.

    Args:
        stream: Optional CUDA stream. If None, synchronizes the entire CUDA device (`cudaDeviceSynchronize`).
    """
    _npp_c.cuda_sync(_to_stream_ptr(stream))
