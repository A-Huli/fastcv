#include <torch/extension.h>

torch::Tensor rgb_to_gray(torch::Tensor img);
torch::Tensor box_blur(torch::Tensor img, int blurSize);
torch::Tensor sobel(torch::Tensor img);
torch::Tensor dilation(torch::Tensor img, int filterSize);
torch::Tensor erosion(torch::Tensor img, int filterSize);
torch::Tensor lut_kernel(torch::Tensor img, torch::Tensor lut_tensor);
torch::Tensor lut_thrust(torch::Tensor img, torch::Tensor lut_tensor);
torch::Tensor lut_cub(torch::Tensor img, torch::Tensor lut_tensor);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
    m.def("rgb2gray", &rgb_to_gray, "rgb to grayscale kernel");
    m.def("blur", &box_blur, "box blur kernel");
    m.def("sobel", &sobel, "sobel filter kernel");
    m.def("dilate", &dilation, "dilation kernel");
    m.def("erode", &erosion, "erosion kernel");
    m.def("lut_kernel", &lut_kernel, "LUT kernel");
    m.def("lut_thrust", &lut_thrust, "LUT thrust");
    m.def("lut_cub", &lut_cub, "LUT CUB");
}