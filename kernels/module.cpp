#include "threshold.cuh"
#include <torch/extension.h>
#include <type_traits>

// forward declarations
torch::Tensor rgb_to_gray(torch::Tensor img);
torch::Tensor box_blur(torch::Tensor img, int blurSize);
torch::Tensor sobel(torch::Tensor img);
torch::Tensor dilation(torch::Tensor img, int filterSize);
torch::Tensor erosion(torch::Tensor img, int filterSize);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rgb2gray", &rgb_to_gray, "rgb to grayscale kernel");
  m.def("blur", &box_blur, "box blur kernel");
  m.def("sobel", &sobel, "sobel filter kernel");
  m.def("dilate", &dilation, "dilation kernel");
  m.def("erode", &erosion, "erosion kernel");
  m.def("threshold", &threshold, "threshold function");
  py::enum_<thresholds>(m, "thresholds")
      .value("BINARY", thresholds::BINARY)
      .value("BINARY_INV", thresholds::BINARY_INV)
      .value("OTSU", thresholds::OTSU)
      .export_values()
      .def("__or__",
           [](thresholds a, thresholds b) {
             return static_cast<thresholds>(
                 static_cast<std::underlying_type_t<thresholds>>(a) |
                 static_cast<std::underlying_type_t<thresholds>>(b));
           });
}
