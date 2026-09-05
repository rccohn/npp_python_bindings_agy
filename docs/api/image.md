# `npp.DeviceImage`

The `npp.DeviceImage` class wraps a pitch-aligned 2D GPU memory buffer and exposes the `__cuda_array_interface__` protocol for zero-copy sharing with PyTorch and CuPy.

::: npp.image.DeviceImage
    options:
      show_root_heading: true
      show_source: true
      heading_level: 2
      members:
        - __init__
        - from_numpy
        - to_numpy
        - copy_from_numpy
        - width
        - height
        - channels
        - pitch
        - data_ptr
        - __cuda_array_interface__
