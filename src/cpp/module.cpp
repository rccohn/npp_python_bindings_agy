#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include "device_image.hpp"
#include "ops.hpp"

namespace nb = nanobind;

NB_MODULE(_npp_c, m) {
    m.doc() = "CUDA NPP (Image Processing) nanobind module";

    nb::class_<DeviceBuffer>(m, "DeviceBuffer")
        .def(nb::init<int, int, int>(),
             nb::arg("width"), nb::arg("height"), nb::arg("channels") = 1,
             "Allocate pitched device memory for an image")
        .def(nb::init<uintptr_t, size_t, int, int, int>(),
             nb::arg("ptr"), nb::arg("pitch"), nb::arg("width"), nb::arg("height"), nb::arg("channels") = 1,
             "Wrap an existing device memory pointer (non-owning)")
        .def("clone", &DeviceBuffer::clone, nb::arg("stream") = 0,
             "Clone device buffer to a newly allocated DeviceBuffer")
        .def("upload", &DeviceBuffer::upload,
             nb::arg("host_ptr"), nb::arg("host_step"), nb::arg("stream") = 0,
             "Upload host memory to device buffer")
        .def("download", &DeviceBuffer::download,
             nb::arg("host_ptr"), nb::arg("host_step"), nb::arg("stream") = 0,
             "Download device buffer to host memory")
        .def_prop_ro("data_ptr", &DeviceBuffer::get_data_ptr, "Raw CUDA device pointer address")
        .def_prop_ro("pitch", &DeviceBuffer::get_pitch, "Row stride (pitch) in bytes")
        .def_prop_ro("width", &DeviceBuffer::get_width, "Width in pixels")
        .def_prop_ro("height", &DeviceBuffer::get_height, "Height in pixels")
        .def_prop_ro("channels", &DeviceBuffer::get_channels, "Channel count (1 or 3)")
        .def_prop_ro("is_owner", &DeviceBuffer::get_is_owner, "True if this buffer owns and frees device memory");

    // Operations
    m.def("rgb_to_gray", &npp_ops::rgb_to_gray,
          nb::arg("src"), nb::arg("dst"), nb::arg("is_bgr") = true, nb::arg("stream") = 0,
          "Convert 8uC3 image to 8uC1 grayscale");

    m.def("gaussian_blur", &npp_ops::gaussian_blur,
          nb::arg("src"), nb::arg("dst"), nb::arg("kernel_size") = 3, nb::arg("stream") = 0,
          "Apply Gaussian blur to 8uC1 image (kernel_size: 3, 5, 7, 9, 11, 13, 15)");

    m.def("threshold", &npp_ops::threshold,
          nb::arg("src"), nb::arg("dst"), nb::arg("thresh"), nb::arg("maxval") = 255,
          nb::arg("thresh_type") = 0, nb::arg("stream") = 0,
          "Apply threshold operation to 8uC1 image");

    m.def("resize", &npp_ops::resize,
          nb::arg("src"), nb::arg("dst"), nb::arg("interpolation") = 2, nb::arg("stream") = 0,
          "Resize 8uC1 image (interpolation: 1=NN, 2=Linear, 4=Cubic, 16=Lanczos)");

    m.def("warp_affine", &npp_ops::warp_affine,
          nb::arg("src"), nb::arg("dst"),
          nb::arg("m00"), nb::arg("m01"), nb::arg("m02"),
          nb::arg("m10"), nb::arg("m11"), nb::arg("m12"),
          nb::arg("interpolation") = 2, nb::arg("stream") = 0,
          "Apply affine warp to 8uC1 image");

    m.def("warp_perspective", &npp_ops::warp_perspective,
          nb::arg("src"), nb::arg("dst"),
          nb::arg("m00"), nb::arg("m01"), nb::arg("m02"),
          nb::arg("m10"), nb::arg("m11"), nb::arg("m12"),
          nb::arg("m20"), nb::arg("m21"), nb::arg("m22"),
          nb::arg("interpolation") = 2, nb::arg("stream") = 0,
          "Apply perspective warp to 8uC1 image");

    m.def("sub", &npp_ops::sub,
          nb::arg("src1"), nb::arg("src2"), nb::arg("dst"), nb::arg("scale_factor") = 0, nb::arg("stream") = 0,
          "Subtract src2 from src1 (8uC1) with saturation");

    m.def("absdiff", &npp_ops::absdiff,
          nb::arg("src1"), nb::arg("src2"), nb::arg("dst"), nb::arg("stream") = 0,
          "Absolute difference between src1 and src2 (8uC1)");

    m.def("cuda_sync", &npp_ops::cuda_sync,
          nb::arg("stream") = 0,
          "Synchronize CUDA stream or whole device");

    // Constants
    m.attr("INTER_NN") = 1;
    m.attr("INTER_LINEAR") = 2;
    m.attr("INTER_CUBIC") = 4;
    m.attr("INTER_LANCZOS") = 16;
    m.attr("INTER_SUPER") = 8;
}
