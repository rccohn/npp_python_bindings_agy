#pragma once
#include <cstdint>
#include "device_image.hpp"

namespace npp_ops {

void rgb_to_gray(const DeviceBuffer& src, DeviceBuffer& dst, bool is_bgr, uintptr_t stream_ptr = 0);

void gaussian_blur(const DeviceBuffer& src, DeviceBuffer& dst, int kernel_size, uintptr_t stream_ptr = 0);

void threshold(const DeviceBuffer& src, DeviceBuffer& dst, uint8_t thresh, uint8_t maxval, int thresh_type, uintptr_t stream_ptr = 0);

void resize(const DeviceBuffer& src, DeviceBuffer& dst, int interpolation, uintptr_t stream_ptr = 0);

void warp_affine(const DeviceBuffer& src, DeviceBuffer& dst,
                 double m00, double m01, double m02,
                 double m10, double m11, double m12,
                 int interpolation, uintptr_t stream_ptr = 0);

void warp_perspective(const DeviceBuffer& src, DeviceBuffer& dst,
                      double m00, double m01, double m02,
                      double m10, double m11, double m12,
                      double m20, double m21, double m22,
                      int interpolation, uintptr_t stream_ptr = 0);

void sub(const DeviceBuffer& src1, const DeviceBuffer& src2, DeviceBuffer& dst, int scale_factor = 0, uintptr_t stream_ptr = 0);

void absdiff(const DeviceBuffer& src1, const DeviceBuffer& src2, DeviceBuffer& dst, uintptr_t stream_ptr = 0);

void cuda_sync(uintptr_t stream_ptr = 0);

} // namespace npp_ops
