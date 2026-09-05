# Memory Model & Stream Concurrency

Understanding how memory is allocated, aligned, and synchronized on the GPU is essential to maximizing throughput and avoiding performance pitfalls in real-time image processing.

---

## 2D Pitched Memory vs. Contiguous Buffers

Standard flat 1D CUDA buffers allocated via `cudaMalloc` do not guarantee optimal memory alignment across successive image rows. When GPUs access unaligned memory rows, memory memory controllers are forced to split memory transactions into multiple cycles, drastically lowering effective memory bandwidth.

To solve this, NPP requires **2D pitched memory allocations** using `cudaMallocPitch`:

```mermaid
flowchart TD
    subgraph RowPitch ["Pitched GPU Row Layout"]
        direction LR
        Row0_Active["Active Row Data (Width x Channels bytes)"] --> Row0_Pad["Hardware Alignment Padding"]
        Row1_Active["Active Row Data (Width x Channels bytes)"] --> Row1_Pad["Hardware Alignment Padding"]
    end
```

- **Pitch (Step)**: The total byte width of a row, including the active pixel bytes plus alignment padding. On NVIDIA architectures, pitch is typically a multiple of 128 or 512 bytes.
- **2D Strided Transfers**: Transfers between host and device use `cudaMemcpy2DAsync`, ensuring that only the active pixels are copied while preserving GPU row alignment.

---

## `DeviceImage` Lifecycle & RAII Safety

`DeviceImage` wraps an underlying C++ `DeviceBuffer` managed by `std::shared_ptr`. This design guarantees:

1. **Deterministic Deallocation**: When the Python `DeviceImage` object is garbage collected, the underlying GPU memory is immediately freed via `cudaFree`.
2. **Zero Dangling Pointers**: If an image is sliced, referenced, or passed across C++ boundaries, reference counting preserves the buffer until all references drop.
3. **No Hidden Copies**: Slicing or reshaping operations preserve the original device pointer without reallocating.

```python
import npp

# Allocate a 1080p single-channel image on GPU
img = npp.DeviceImage(1920, 1080, channels=1)

print(img.width)      # 1920
print(img.height)     # 1080
print(img.channels)   # 1
print(img.pitch)      # >= 1920 (aligned to GPU warp boundary, e.g., 2048)
print(img.data_ptr)   # Raw 64-bit GPU virtual address
```

---

## Zero-Copy Interoperability: `__cuda_array_interface__`

`DeviceImage` implements version 3 of the [CUDA Array Interface](https://numba.readthedocs.io/en/stable/cuda/cuda_array_interface.html). This standard protocol allows zero-copy sharing between GPU libraries (PyTorch, CuPy, Numba, JAX, DALI).

The interface exposes:
- `shape`: `(height, width)` for 1-channel, or `(height, width, channels)` for 3-channel.
- `typestr`: `'|u1'` (unsigned 8-bit integer).
- `data`: `(data_ptr, False)` (read-write memory pointer).
- `strides`: `(pitch, 1)` or `(pitch, channels, 1)` (respecting hardware pitch padding).
- `version`: `3`.

### PyTorch Interoperability

```python
import torch
import npp

# 1. Allocate in NPP
d_img = npp.DeviceImage(640, 480, channels=1)

# 2. View in PyTorch without memory copy
t = torch.as_tensor(d_img, device="cuda")

# 3. Modify directly in PyTorch
t[0:10, 0:10] = 255

# 4. Read back from NPP
host_view = d_img.to_numpy()
assert host_view[0, 0] == 255
```

### CuPy Interoperability

```python
import cupy as cp
import npp

d_img = npp.DeviceImage(640, 480, channels=1)
cp_arr = cp.asarray(d_img)
```

---

## Asynchronous CUDA Streams

Modern GPU pipelines should never synchronize (`cudaDeviceSynchronize`) between intermediate operations. NVIDIA NPP functions support modern `NppStreamContext` execution.

### Creating and Passing Streams

You can pass raw CUDA stream pointers or PyTorch `torch.cuda.Stream` objects directly:

```python
import torch
import npp

# Create two independent CUDA streams
stream_a = torch.cuda.Stream()
stream_b = torch.cuda.Stream()

# Pipeline on Stream A
with torch.cuda.stream(stream_a):
    d_out_a = npp.gaussian_blur(d_in_a, ksize=5, stream=stream_a)

# Pipeline on Stream B (runs concurrently on GPU!)
with torch.cuda.stream(stream_b):
    d_out_b = npp.threshold(d_in_b, thresh=128, maxval=255, stream=stream_b)

# Wait for both streams to complete
torch.cuda.synchronize()
```

### Explicit Synchronization

When using default streams or raw integer stream handles, call `npp.sync()`:

```python
# Launch asynchronous operations
npp.gaussian_blur(d_src, dst=d_dst)

# Block host until all preceding operations on the default stream complete
npp.sync()
```
