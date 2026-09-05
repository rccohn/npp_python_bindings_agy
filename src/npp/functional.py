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
    """Convert an 8uC3 image to 8uC1 grayscale using ITU-R BT.601 coefficients."""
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
    """Apply Gaussian Blur with replicate border to an 8uC1 image."""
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
    """Apply thresholding operation to an 8uC1 image."""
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
    """Resize an 8uC1 image to dsize=(width, height)."""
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
    Apply 2x3 affine warp transformation to an 8uC1 image matching cv2.warpAffine.
    By default (inverse_map=False), M is the forward mapping matrix from src to dst.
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
    Apply 3x3 perspective warp transformation to an 8uC1 image matching cv2.warpPerspective.
    By default (inverse_map=False), M is the forward mapping matrix from src to dst.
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
    """Saturated subtraction (src1 - src2) for 8uC1 images, matching cv2.subtract."""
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
    """Absolute difference |src1 - src2| for 8uC1 images, matching cv2.absdiff."""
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
    """Synchronize the specified stream or the entire device."""
    _npp_c.cuda_sync(_to_stream_ptr(stream))
