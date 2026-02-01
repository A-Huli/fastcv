#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <vector>
#include "nvtx3/nvtx3.hpp" 

__global__ void Ndim_hist_kernel(int* hist, const uint8_t* img_ptr, int size, int dims, const int* bins, const int* bin_widths, const int* strides) {
    
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < size) {
        int hist_idx = 0;
        
        for (int j = 0; j < dims; j++) {
            uint8_t val = img_ptr[j * size + i];
            
            int bin_idx = val / bin_widths[j];
            
            if (bin_idx >= bins[j]) bin_idx = bins[j] - 1;
            
            hist_idx += bin_idx * strides[j];
        }
        atomicAdd(&hist[hist_idx], 1);
    }
}

torch::Tensor calchist(torch::Tensor img, std::vector<int> bins_vec, std::vector<int> ranges) {
    nvtxRangePushA("Calchist N-Dim"); 

    torch::Tensor img_cont;
    if (img.size(2) == bins_vec.size() && img.dim() == 3) {
        img_cont = img.permute({2, 0, 1}).contiguous();
    } else {
        img_cont = img.contiguous();
    }

    int dims = img_cont.size(0);
    int size = 1; 
    for(int i=1; i<img_cont.dim(); ++i) size *= img_cont.size(i);

    nvtxRangePushA("Setup & Allocation"); 
    
    std::vector<int> bin_widths(dims);
    std::vector<int> strides(dims);
    int total_bins = 1;

    for (int i = dims - 1; i >= 0; i--) {
        bin_widths[i] = ranges[i] / bins_vec[i];
        strides[i] = (i == dims - 1) ? 1 : strides[i + 1] * bins_vec[i + 1];
        total_bins *= bins_vec[i];
    }

    auto options_int = torch::TensorOptions().dtype(torch::kInt32).device(img.device());
    
    torch::Tensor d_bins = torch::tensor(bins_vec, options_int);
    torch::Tensor d_widths = torch::tensor(bin_widths, options_int);
    torch::Tensor d_strides = torch::tensor(strides, options_int);

    torch::Tensor hist = torch::zeros({total_bins}, options_int);
    
    nvtxRangePop(); 

    const int threadsPerBlock = 256;
    const int blocksPerGrid = (size + threadsPerBlock - 1) / threadsPerBlock;

    nvtxRangePushA("Kernel Execution"); 
    Ndim_hist_kernel<<<blocksPerGrid, threadsPerBlock, 0, at::cuda::getCurrentCUDAStream()>>>(
        hist.data_ptr<int>(),
        img_cont.data_ptr<uint8_t>(),
        size,
        dims,
        d_bins.data_ptr<int>(),
        d_widths.data_ptr<int>(),
        d_strides.data_ptr<int>()
    );
    
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    
    nvtxRangePop(); 

    std::vector<int64_t> final_shape;
    for(int b : bins_vec) final_shape.push_back(b);
    
    auto result = hist.view(final_shape);
    
    nvtxRangePop(); 
    return result;
}