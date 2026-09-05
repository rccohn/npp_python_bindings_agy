#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <memory>
#include <stdexcept>
#include "stream_context.hpp"

class DeviceBuffer {
public:
    void* d_ptr = nullptr;
    size_t pitch = 0;
    int width = 0;
    int height = 0;
    int channels = 1;     // 1 or 3
    size_t elem_size = 1; // 1 for uint8
    bool is_owner = true;

    DeviceBuffer() = default;

    DeviceBuffer(int w, int h, int c = 1)
        : width(w), height(h), channels(c), elem_size(1), is_owner(true) {
        if (w <= 0 || h <= 0 || (c != 1 && c != 3)) {
            throw std::invalid_argument("Invalid dimensions: width and height must be > 0, channels must be 1 or 3");
        }
        check_cuda(cudaMallocPitch(&d_ptr, &pitch, (size_t)width * channels * elem_size, (size_t)height),
                   "cudaMallocPitch failed");
    }

    DeviceBuffer(uintptr_t ptr, size_t p, int w, int h, int c = 1)
        : d_ptr(reinterpret_cast<void*>(ptr)), pitch(p), width(w), height(h), channels(c), elem_size(1), is_owner(false) {
        if (ptr == 0) {
            throw std::invalid_argument("Device pointer cannot be null");
        }
    }

    ~DeviceBuffer() {
        if (is_owner && d_ptr) {
            cudaFree(d_ptr);
            d_ptr = nullptr;
        }
    }

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : d_ptr(other.d_ptr),
          pitch(other.pitch),
          width(other.width),
          height(other.height),
          channels(other.channels),
          elem_size(other.elem_size),
          is_owner(other.is_owner) {
        other.d_ptr = nullptr;
        other.is_owner = false;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            if (is_owner && d_ptr) {
                cudaFree(d_ptr);
            }
            d_ptr = other.d_ptr;
            pitch = other.pitch;
            width = other.width;
            height = other.height;
            channels = other.channels;
            elem_size = other.elem_size;
            is_owner = other.is_owner;
            other.d_ptr = nullptr;
            other.is_owner = false;
        }
        return *this;
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    std::shared_ptr<DeviceBuffer> clone(uintptr_t stream_ptr = 0) const {
        auto copy = std::make_shared<DeviceBuffer>(width, height, channels);
        cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
        if (stream) {
            check_cuda(cudaMemcpy2DAsync(copy->d_ptr, copy->pitch, d_ptr, pitch,
                                         (size_t)width * channels * elem_size, height,
                                         cudaMemcpyDeviceToDevice, stream),
                       "cudaMemcpy2DAsync clone failed");
        } else {
            check_cuda(cudaMemcpy2D(copy->d_ptr, copy->pitch, d_ptr, pitch,
                                    (size_t)width * channels * elem_size, height,
                                    cudaMemcpyDeviceToDevice),
                       "cudaMemcpy2D clone failed");
        }
        return copy;
    }

    void upload(uintptr_t host_ptr, size_t host_step, uintptr_t stream_ptr = 0) {
        cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
        const void* src = reinterpret_cast<const void*>(host_ptr);
        if (stream) {
            check_cuda(cudaMemcpy2DAsync(d_ptr, pitch, src, host_step,
                                         (size_t)width * channels * elem_size, height,
                                         cudaMemcpyHostToDevice, stream),
                       "cudaMemcpy2DAsync upload failed");
        } else {
            check_cuda(cudaMemcpy2D(d_ptr, pitch, src, host_step,
                                    (size_t)width * channels * elem_size, height,
                                    cudaMemcpyHostToDevice),
                       "cudaMemcpy2D upload failed");
        }
    }

    void download(uintptr_t host_ptr, size_t host_step, uintptr_t stream_ptr = 0) const {
        cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
        void* dst = reinterpret_cast<void*>(host_ptr);
        if (stream) {
            check_cuda(cudaMemcpy2DAsync(dst, host_step, d_ptr, pitch,
                                         (size_t)width * channels * elem_size, height,
                                         cudaMemcpyDeviceToHost, stream),
                       "cudaMemcpy2DAsync download failed");
        } else {
            check_cuda(cudaMemcpy2D(dst, host_step, d_ptr, pitch,
                                    (size_t)width * channels * elem_size, height,
                                    cudaMemcpyDeviceToHost),
                       "cudaMemcpy2D download failed");
        }
    }

    uintptr_t get_data_ptr() const { return reinterpret_cast<uintptr_t>(d_ptr); }
    size_t get_pitch() const { return pitch; }
    int get_width() const { return width; }
    int get_height() const { return height; }
    int get_channels() const { return channels; }
    bool get_is_owner() const { return is_owner; }
};
