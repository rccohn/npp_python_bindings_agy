from typing import Any, Optional, Tuple, Union
import numpy as np
from . import _npp_c

class DeviceImage:
    """
    Pitched GPU image buffer backed by CUDA pitched device memory (cudaMallocPitch).
    Provides seamless interop with NumPy (host) and PyTorch / CuPy (via __cuda_array_interface__).
    """

    def __init__(self, width: int, height: int, channels: int = 1, _buf: Optional[_npp_c.DeviceBuffer] = None):
        if _buf is not None:
            self._buf = _buf
        else:
            self._buf = _npp_c.DeviceBuffer(width, height, channels)

    @classmethod
    def empty(cls, width: int, height: int, channels: int = 1) -> "DeviceImage":
        return cls(width, height, channels)

    @classmethod
    def from_numpy(cls, arr: np.ndarray, stream: Optional[Union[int, Any]] = None) -> "DeviceImage":
        if not isinstance(arr, np.ndarray):
            arr = np.asarray(arr)
        if arr.dtype != np.uint8:
            raise ValueError(f"DeviceImage currently only supports uint8 images, got {arr.dtype}")
        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr)

        if arr.ndim == 2:
            h, w = arr.shape
            c = 1
        elif arr.ndim == 3:
            h, w, c = arr.shape
            if c != 1 and c != 3:
                raise ValueError(f"DeviceImage supports 1 or 3 channels, got {c}")
        else:
            raise ValueError(f"DeviceImage requires 2D or 3D array, got {arr.ndim}D")

        stream_ptr = cls._extract_stream_ptr(stream)
        img = cls(w, h, c)
        host_step = w * c
        img._buf.upload(arr.ctypes.data, host_step, stream_ptr)
        return img

    @classmethod
    def from_cuda_array(cls, obj: Any) -> "DeviceImage":
        """
        Zero-copy wrap of any object exposing __cuda_array_interface__ (e.g. PyTorch GPU Tensor or CuPy array).
        """
        if not hasattr(obj, "__cuda_array_interface__"):
            raise TypeError("Object does not expose __cuda_array_interface__")
        cai = obj.__cuda_array_interface__
        shape = cai["shape"]
        typestr = cai.get("typestr", "")
        if "u1" not in typestr and "b1" not in typestr:
            raise ValueError(f"Expected uint8 (__cuda_array_interface__ typestr '|u1'), got {typestr}")
        
        ptr, readonly = cai["data"]
        strides = cai.get("strides")

        if len(shape) == 2:
            h, w = shape
            c = 1
            pitch = strides[0] if strides else w
        elif len(shape) == 3:
            h, w, c = shape
            if c != 1 and c != 3:
                raise ValueError(f"Expected 1 or 3 channels, got {c}")
            pitch = strides[0] if strides else (w * c)
        else:
            raise ValueError(f"Expected 2D or 3D CUDA array, got {shape}")

        buf = _npp_c.DeviceBuffer(ptr, pitch, w, h, c)
        return cls(w, h, c, _buf=buf)

    def to_numpy(self, stream: Optional[Union[int, Any]] = None) -> np.ndarray:
        stream_ptr = self._extract_stream_ptr(stream)
        if self.channels == 1:
            arr = np.empty((self.height, self.width), dtype=np.uint8)
        else:
            arr = np.empty((self.height, self.width, self.channels), dtype=np.uint8)

        host_step = self.width * self.channels
        self._buf.download(arr.ctypes.data, host_step, stream_ptr)
        if stream_ptr != 0:
            _npp_c.cuda_sync(stream_ptr)
        return arr

    def clone(self, stream: Optional[Union[int, Any]] = None) -> "DeviceImage":
        stream_ptr = self._extract_stream_ptr(stream)
        new_buf = self._buf.clone(stream_ptr)
        return DeviceImage(self.width, self.height, self.channels, _buf=new_buf)

    @property
    def width(self) -> int:
        return self._buf.width

    @property
    def height(self) -> int:
        return self._buf.height

    @property
    def channels(self) -> int:
        return self._buf.channels

    @property
    def pitch(self) -> int:
        return self._buf.pitch

    @property
    def data_ptr(self) -> int:
        return self._buf.data_ptr

    @property
    def is_owner(self) -> bool:
        return self._buf.is_owner

    @property
    def shape(self) -> Tuple[int, ...]:
        return (self.height, self.width) if self.channels == 1 else (self.height, self.width, self.channels)

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(np.uint8)

    @property
    def __cuda_array_interface__(self) -> dict:
        if self.channels == 1:
            shape = (self.height, self.width)
            strides = (self.pitch, 1)
        else:
            shape = (self.height, self.width, self.channels)
            strides = (self.pitch, self.channels, 1)
        return {
            "shape": shape,
            "strides": strides,
            "typestr": "|u1",
            "data": (self.data_ptr, False),
            "version": 3,
        }

    @staticmethod
    def _extract_stream_ptr(stream: Optional[Union[int, Any]]) -> int:
        if stream is None:
            return 0
        if isinstance(stream, int):
            return stream
        if hasattr(stream, "cuda_stream"):
            return int(stream.cuda_stream)
        if hasattr(stream, "ptr"):
            return int(stream.ptr)
        return int(stream)

    def __repr__(self) -> str:
        return (
            f"DeviceImage(shape={self.shape}, channels={self.channels}, "
            f"pitch={self.pitch}, ptr=0x{self.data_ptr:x})"
        )
