#include "ops.hpp"
#include <nppi_arithmetic_and_logical_operations.h>
#include <nppi_color_conversion.h>
#include <nppi_filtering_functions.h>
#include <nppi_geometry_transforms.h>
#include <nppi_threshold_and_compare_operations.h>

namespace npp_ops {

void rgb_to_gray(const DeviceBuffer& src, DeviceBuffer& dst, bool is_bgr, uintptr_t stream_ptr) {
    if (src.channels != 3 || dst.channels != 1) {
        throw std::invalid_argument("rgb_to_gray requires src with 3 channels and dst with 1 channel");
    }
    if (src.width != dst.width || src.height != dst.height) {
        throw std::invalid_argument("rgb_to_gray requires src and dst to have identical dimensions");
    }
    NppStreamContext ctx = make_stream_context(reinterpret_cast<cudaStream_t>(stream_ptr));
    NppiSize roi = {src.width, src.height};
    
    // ITU-R BT.601 coefficients matching OpenCV cvtColor BGR2GRAY / RGB2GRAY:
    // BGR: B=0.114, G=0.587, R=0.299
    // RGB: R=0.299, G=0.587, B=0.114
    const Npp32f coeffs[3] = {
        is_bgr ? 0.114f : 0.299f,
        0.587f,
        is_bgr ? 0.299f : 0.114f
    };
    NppStatus status = nppiColorToGray_8u_C3C1R_Ctx(
        reinterpret_cast<const Npp8u*>(src.d_ptr), static_cast<int>(src.pitch),
        reinterpret_cast<Npp8u*>(dst.d_ptr), static_cast<int>(dst.pitch),
        roi, coeffs, ctx);
    check_npp(status, "nppiColorToGray_8u_C3C1R_Ctx failed");
}

void gaussian_blur(const DeviceBuffer& src, DeviceBuffer& dst, int kernel_size, uintptr_t stream_ptr) {
    if (src.channels != 1 || dst.channels != 1) {
        throw std::invalid_argument("gaussian_blur currently requires 1 channel (8uC1)");
    }
    if (src.width != dst.width || src.height != dst.height) {
        throw std::invalid_argument("gaussian_blur requires src and dst to have identical dimensions");
    }
    NppiMaskSize mask;
    switch (kernel_size) {
        case 3: mask = NPP_MASK_SIZE_3_X_3; break;
        case 5: mask = NPP_MASK_SIZE_5_X_5; break;
        case 7: mask = NPP_MASK_SIZE_7_X_7; break;
        case 9: mask = NPP_MASK_SIZE_9_X_9; break;
        case 11: mask = NPP_MASK_SIZE_11_X_11; break;
        case 13: mask = NPP_MASK_SIZE_13_X_13; break;
        case 15: mask = NPP_MASK_SIZE_15_X_15; break;
        default:
            throw std::invalid_argument("gaussian_blur kernel_size must be one of {3, 5, 7, 9, 11, 13, 15}");
    }
    NppStreamContext ctx = make_stream_context(reinterpret_cast<cudaStream_t>(stream_ptr));
    NppiSize srcSize = {src.width, src.height};
    NppiPoint srcOffset = {0, 0};
    NppiSize roi = {src.width, src.height};

    NppStatus status = nppiFilterGaussBorder_8u_C1R_Ctx(
        reinterpret_cast<const Npp8u*>(src.d_ptr), static_cast<Npp32s>(src.pitch),
        srcSize, srcOffset,
        reinterpret_cast<Npp8u*>(dst.d_ptr), static_cast<Npp32s>(dst.pitch),
        roi, mask, NPP_BORDER_REPLICATE, ctx);
    check_npp(status, "nppiFilterGaussBorder_8u_C1R_Ctx failed");
}

void threshold(const DeviceBuffer& src, DeviceBuffer& dst, uint8_t thresh, uint8_t maxval, int thresh_type, uintptr_t stream_ptr) {
    if (src.channels != 1 || dst.channels != 1) {
        throw std::invalid_argument("threshold requires 1 channel (8uC1)");
    }
    if (src.width != dst.width || src.height != dst.height) {
        throw std::invalid_argument("threshold requires src and dst to have identical dimensions");
    }
    NppStreamContext ctx = make_stream_context(reinterpret_cast<cudaStream_t>(stream_ptr));
    NppiSize roi = {src.width, src.height};
    NppStatus status = NPP_SUCCESS;

    switch (thresh_type) {
        case 0: // THRESH_BINARY: src > thresh ? maxval : 0
            if (maxval == 255) {
                status = nppiCompareC_8u_C1R_Ctx(
                    reinterpret_cast<const Npp8u*>(src.d_ptr), static_cast<int>(src.pitch),
                    thresh,
                    reinterpret_cast<Npp8u*>(dst.d_ptr), static_cast<int>(dst.pitch),
                    roi, NPP_CMP_GREATER, ctx);
            } else {
                status = nppiThreshold_LTValGTVal_8u_C1R_Ctx(
                    reinterpret_cast<const Npp8u*>(src.d_ptr), static_cast<int>(src.pitch),
                    reinterpret_cast<Npp8u*>(dst.d_ptr), static_cast<int>(dst.pitch),
                    roi,
                    static_cast<Npp8u>(thresh + 1), 0,
                    thresh, maxval,
                    ctx);
            }
            break;
        case 1: // THRESH_BINARY_INV: src > thresh ? 0 : maxval
            if (maxval == 255) {
                status = nppiCompareC_8u_C1R_Ctx(
                    reinterpret_cast<const Npp8u*>(src.d_ptr), static_cast<int>(src.pitch),
                    thresh,
                    reinterpret_cast<Npp8u*>(dst.d_ptr), static_cast<int>(dst.pitch),
                    roi, NPP_CMP_LESS_EQ, ctx);
            } else {
                status = nppiThreshold_LTValGTVal_8u_C1R_Ctx(
                    reinterpret_cast<const Npp8u*>(src.d_ptr), static_cast<int>(src.pitch),
                    reinterpret_cast<Npp8u*>(dst.d_ptr), static_cast<int>(dst.pitch),
                    roi,
                    static_cast<Npp8u>(thresh + 1), maxval,
                    thresh, 0,
                    ctx);
            }
            break;
        case 2: // THRESH_TRUNC: src > thresh ? thresh : src
            status = nppiThreshold_Val_8u_C1R_Ctx(
                reinterpret_cast<const Npp8u*>(src.d_ptr), static_cast<int>(src.pitch),
                reinterpret_cast<Npp8u*>(dst.d_ptr), static_cast<int>(dst.pitch),
                roi, thresh, thresh, NPP_CMP_GREATER, ctx);
            break;
        case 3: // THRESH_TOZERO: src > thresh ? src : 0
            status = nppiThreshold_Val_8u_C1R_Ctx(
                reinterpret_cast<const Npp8u*>(src.d_ptr), static_cast<int>(src.pitch),
                reinterpret_cast<Npp8u*>(dst.d_ptr), static_cast<int>(dst.pitch),
                roi, static_cast<Npp8u>(thresh + 1), 0, NPP_CMP_LESS, ctx);
            break;
        case 4: // THRESH_TOZERO_INV: src > thresh ? 0 : src
            status = nppiThreshold_Val_8u_C1R_Ctx(
                reinterpret_cast<const Npp8u*>(src.d_ptr), static_cast<int>(src.pitch),
                reinterpret_cast<Npp8u*>(dst.d_ptr), static_cast<int>(dst.pitch),
                roi, thresh, 0, NPP_CMP_GREATER, ctx);
            break;
        default:
            throw std::invalid_argument("Unsupported thresh_type: 0 (BINARY), 1 (BINARY_INV), 2 (TRUNC), 3 (TOZERO), 4 (TOZERO_INV)");
    }
    check_npp(status, "nppi threshold/compare operation failed");
}

void resize(const DeviceBuffer& src, DeviceBuffer& dst, int interpolation, uintptr_t stream_ptr) {
    if (src.channels != 1 || dst.channels != 1) {
        throw std::invalid_argument("resize requires 1 channel (8uC1)");
    }
    NppStreamContext ctx = make_stream_context(reinterpret_cast<cudaStream_t>(stream_ptr));
    NppiSize srcSize = {src.width, src.height};
    NppiRect srcRect = {0, 0, src.width, src.height};
    NppiSize dstSize = {dst.width, dst.height};
    NppiRect dstRect = {0, 0, dst.width, dst.height};

    NppStatus status = nppiResize_8u_C1R_Ctx(
        reinterpret_cast<const Npp8u*>(src.d_ptr), static_cast<int>(src.pitch),
        srcSize, srcRect,
        reinterpret_cast<Npp8u*>(dst.d_ptr), static_cast<int>(dst.pitch),
        dstSize, dstRect,
        interpolation, ctx);
    check_npp(status, "nppiResize_8u_C1R_Ctx failed");
}

void warp_affine(const DeviceBuffer& src, DeviceBuffer& dst,
                 double m00, double m01, double m02,
                 double m10, double m11, double m12,
                 int interpolation, uintptr_t stream_ptr) {
    if (src.channels != 1 || dst.channels != 1) {
        throw std::invalid_argument("warp_affine requires 1 channel (8uC1)");
    }
    NppStreamContext ctx = make_stream_context(reinterpret_cast<cudaStream_t>(stream_ptr));
    NppiSize srcSize = {src.width, src.height};
    NppiRect srcRect = {0, 0, src.width, src.height};
    NppiRect dstRect = {0, 0, dst.width, dst.height};
    const double coeffs[2][3] = {
        {m00, m01, m02},
        {m10, m11, m12}
    };

    NppStatus status = nppiWarpAffineBack_8u_C1R_Ctx(
        reinterpret_cast<const Npp8u*>(src.d_ptr), srcSize, static_cast<int>(src.pitch), srcRect,
        reinterpret_cast<Npp8u*>(dst.d_ptr), static_cast<int>(dst.pitch), dstRect,
        coeffs, interpolation, ctx);
    check_npp(status, "nppiWarpAffineBack_8u_C1R_Ctx failed");
}

void warp_perspective(const DeviceBuffer& src, DeviceBuffer& dst,
                      double m00, double m01, double m02,
                      double m10, double m11, double m12,
                      double m20, double m21, double m22,
                      int interpolation, uintptr_t stream_ptr) {
    if (src.channels != 1 || dst.channels != 1) {
        throw std::invalid_argument("warp_perspective requires 1 channel (8uC1)");
    }
    NppStreamContext ctx = make_stream_context(reinterpret_cast<cudaStream_t>(stream_ptr));
    NppiSize srcSize = {src.width, src.height};
    NppiRect srcRect = {0, 0, src.width, src.height};
    NppiRect dstRect = {0, 0, dst.width, dst.height};
    const double coeffs[3][3] = {
        {m00, m01, m02},
        {m10, m11, m12},
        {m20, m21, m22}
    };

    NppStatus status = nppiWarpPerspectiveBack_8u_C1R_Ctx(
        reinterpret_cast<const Npp8u*>(src.d_ptr), srcSize, static_cast<int>(src.pitch), srcRect,
        reinterpret_cast<Npp8u*>(dst.d_ptr), static_cast<int>(dst.pitch), dstRect,
        coeffs, interpolation, ctx);
    check_npp(status, "nppiWarpPerspectiveBack_8u_C1R_Ctx failed");
}

void sub(const DeviceBuffer& src1, const DeviceBuffer& src2, DeviceBuffer& dst, int scale_factor, uintptr_t stream_ptr) {
    if (src1.channels != 1 || src2.channels != 1 || dst.channels != 1) {
        throw std::invalid_argument("sub requires 1 channel (8uC1) for all operands");
    }
    if (src1.width != src2.width || src1.height != src2.height ||
        src1.width != dst.width || src1.height != dst.height) {
        throw std::invalid_argument("sub requires all buffers to have matching dimensions");
    }
    NppStreamContext ctx = make_stream_context(reinterpret_cast<cudaStream_t>(stream_ptr));
    NppiSize roi = {src1.width, src1.height};

    // In NPP, nppiSub subtracts pSrc1 FROM pSrc2 (dst = pSrc2 - pSrc1).
    // To match OpenCV cv2.subtract(src1, src2) where dst = src1 - src2:
    // Pass src2 as pSrc1 and src1 as pSrc2.
    NppStatus status = nppiSub_8u_C1RSfs_Ctx(
        reinterpret_cast<const Npp8u*>(src2.d_ptr), static_cast<int>(src2.pitch),
        reinterpret_cast<const Npp8u*>(src1.d_ptr), static_cast<int>(src1.pitch),
        reinterpret_cast<Npp8u*>(dst.d_ptr), static_cast<int>(dst.pitch),
        roi, scale_factor, ctx);
    check_npp(status, "nppiSub_8u_C1RSfs_Ctx failed");
}

void absdiff(const DeviceBuffer& src1, const DeviceBuffer& src2, DeviceBuffer& dst, uintptr_t stream_ptr) {
    if (src1.channels != 1 || src2.channels != 1 || dst.channels != 1) {
        throw std::invalid_argument("absdiff requires 1 channel (8uC1) for all operands");
    }
    if (src1.width != src2.width || src1.height != src2.height ||
        src1.width != dst.width || src1.height != dst.height) {
        throw std::invalid_argument("absdiff requires all buffers to have matching dimensions");
    }
    NppStreamContext ctx = make_stream_context(reinterpret_cast<cudaStream_t>(stream_ptr));
    NppiSize roi = {src1.width, src1.height};

    NppStatus status = nppiAbsDiff_8u_C1R_Ctx(
        reinterpret_cast<const Npp8u*>(src1.d_ptr), static_cast<int>(src1.pitch),
        reinterpret_cast<const Npp8u*>(src2.d_ptr), static_cast<int>(src2.pitch),
        reinterpret_cast<Npp8u*>(dst.d_ptr), static_cast<int>(dst.pitch),
        roi, ctx);
    check_npp(status, "nppiAbsDiff_8u_C1R_Ctx failed");
}

void cuda_sync(uintptr_t stream_ptr) {
    if (stream_ptr) {
        check_cuda(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream_ptr)), "cudaStreamSynchronize failed");
    } else {
        check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize failed");
    }
}

} // namespace npp_ops
