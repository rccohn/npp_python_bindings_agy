from enum import IntEnum

class InterpolationMode(IntEnum):
    NEAREST = 1
    LINEAR = 2
    CUBIC = 4
    LANCZOS = 16
    SUPER = 8

class ThresholdType(IntEnum):
    BINARY = 0
    BINARY_INV = 1
    TRUNC = 2
    TOZERO = 3
    TOZERO_INV = 4

class BorderType(IntEnum):
    REPLICATE = 1
