#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/transform.h>
#include <thrust/execution_policy.h>
#include <nvtx3/nvToolsExt.h> 

__global__ void Ndim_hist(int* hist, unsigned char* img_ptr, int size, int dims, int bins, int bin_width_val){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if( i < size ){
        int calculated_Ndim_pos = 0; 
        int curr_iter = 1;
        for(int j = dims - 1; j >= 0; j--){
            unsigned char curr_val = img_ptr[i + (j * size)];
            int curr_bin = (int)(curr_val / bin_width_val);
            calculated_Ndim_pos += curr_bin * curr_iter;
            curr_iter *= bins;
        }
        atomicAdd(&hist[calculated_Ndim_pos], 1);
    }
}

torch::Tensor calchist(torch::Tensor img, int testttt){
    nvtxRangePushA("Setup_and_Alloc"); 
    int dims = img.size(0); 
    int size = img.size(1) * img.size(2);
    int bins = 256; 
    int bin_width_val = 1; 

    //auto map_options = torch::TensorOptions().dtype(torch::kInt32).device(img.device());
    //torch::Tensor hist_map = torch::empty({dims * size}, map_options); 

    unsigned char* hist_map_input = img.contiguous().data_ptr<unsigned char>();
    //int* hist_map_output = hist_map.data_ptr<int>();
    //nvtxRangePop(); 

    //nvtxRangePushA("Thrust_Transform");
    //thrust::device_ptr<unsigned char> hist_map_input_t(hist_map_input);
    //thrust::device_ptr<int> hist_map_output_t(hist_map_output);

    //thrust::transform(thrust::device, 
    //                  hist_map_input_t, 
    //                  hist_map_input_t + (dims * size), 
    //                  hist_map_output_t, 
    //                  [=] __device__ (unsigned char val) {
    //                      return (int)(val / bin_width_val);
    //                  });
    //nvtxRangePop();

    auto hist_options = torch::TensorOptions().dtype(torch::kInt32).device(img.device());
    torch::Tensor hist = torch::zeros({bins, bins}, hist_options);

    nvtxRangePushA("Histogram_Kernel_Launch");
    const int threadsPerBlock = 256;
    const int blocksPerGrid = (size + threadsPerBlock - 1) / threadsPerBlock;

    Ndim_hist<<<blocksPerGrid, threadsPerBlock, 0, at::cuda::getCurrentCUDAStream()>>>(
        hist.data_ptr<int>(), 
        hist_map_input, 
        size, 
        dims, 
        bins,
        bin_width_val
    );
    cudaDeviceSynchronize(); 
    nvtxRangePop();

    return hist; 
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("calchist", &calchist, "Calculate 2D/ND Histogram (CUDA)");
}
