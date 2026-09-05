"""Enumeration types for NPP image operations."""

from enum import IntEnum

class InterpolationMode(IntEnum):
    """Interpolation algorithms for geometric transformations (resize, warps)."""

    NEAREST = 1
    """Nearest-neighbor interpolation (fastest, discontinuous)."""

    LINEAR = 2
    """Bilinear interpolation (standard smooth resampling)."""

    CUBIC = 4
    """Bicubic interpolation (higher-order smooth resampling)."""

    LANCZOS = 16
    """Lanczos interpolation with 8-lobed sinc window (highest quality)."""

    SUPER = 8
    """Super-sampling interpolation (ideal for downscaling)."""


class ThresholdType(IntEnum):
    """Thresholding modes matching OpenCV conventions."""

    BINARY = 0
    r"""Binary: dst(x,y) = maxval if src(x,y) > thresh else 0."""

    BINARY_INV = 1
    r"""Inverse binary: dst(x,y) = 0 if src(x,y) > thresh else maxval."""

    TRUNC = 2
    r"""Truncate: dst(x,y) = thresh if src(x,y) > thresh else src(x,y)."""

    TOZERO = 3
    r"""To zero: dst(x,y) = src(x,y) if src(x,y) > thresh else 0."""

    TOZERO_INV = 4
    r"""To zero inverted: dst(x,y) = 0 if src(x,y) > thresh else src(x,y)."""


class BorderType(IntEnum):
    """Boundary replication modes for convolution filtering."""

    REPLICATE = 1
    """Replicate border pixel values: `aaaaaa|abcdefgh|hhhhhhh`."""

