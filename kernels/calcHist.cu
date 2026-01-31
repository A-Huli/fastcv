#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>
#include <nvtx3/nvToolsExt.h>

#include "utils.cuh"

__global__ void calcHistKernel(unsigned char *img, unsigned char *mask, int *hist, int width, 
    int height, int img_channels, int *channels, int *histSize, float *ranges, int dims)
    {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;
    if (mask != nullptr && mask[idx] == 0) return;

    int totalBins = 1;
    for (int i = 0; i < dims; i++) totalBins *= histSize[i];
    
    extern __shared__ int local_hist[];

    for (int i = threadIdx.x; i < totalBins; i += blockDim.x) {
        local_hist[i] = 0;
    }
    __syncthreads();
    
    int binIdx = 0;
    int offset = 1;

    for (int i = 0; i < dims; i++) {
        int channel = channels[i];
        unsigned char pixel_value = img[idx * img_channels + channel];
        float min_value = ranges[2 * i];
        float max_value = ranges[2 * i + 1];
        int bin = (int)((pixel_value - min_value) * histSize[i] / (max_value - min_value));
        bin = (bin < 0) ? 0 : (bin >= histSize[i] ? histSize[i] - 1 : bin);

        binIdx += bin * offset;
        offset *= histSize[i];
    }

    atomicAdd(&local_hist[binIdx], 1);
    __syncthreads();

    for (int i = threadIdx.x; i < totalBins; i += blockDim.x) {
        if (local_hist[i] > 0) {
            atomicAdd(&hist[i], local_hist[i]);
        }
    }

}

torch::Tensor calcHist(torch::Tensor img, torch::Tensor mask, std::vector<int> channels,
     std::vector<int> histSize, std::vector<float> ranges, torch::Tensor hist) 
    {
    nvtxRangePushA("calcHistKernel");
    TORCH_CHECK(img.device().is_cuda());
    TORCH_CHECK(img.dtype() == torch::kByte);
    if (mask.defined()) {
        TORCH_CHECK(mask.device().is_cuda());
        TORCH_CHECK(mask.dtype() == torch::kByte);
    }

    int height = img.size(0);
    int width = img.size(1);
    int img_channels = img.size(2);
    int dims = channels.size();

    int num_bins = hist.numel();

    auto d_channels = torch::tensor(channels, torch::TensorOptions().dtype(torch::kInt32).device(img.device()));
    auto d_histSize = torch::tensor(histSize, torch::TensorOptions().dtype(torch::kInt32).device(img.device()));
    auto d_ranges = torch::tensor(ranges, torch::TensorOptions().dtype(torch::kFloat32).device(img.device()));

    unsigned char* mask_ptr = mask.defined() ? mask.data_ptr<unsigned char>() : nullptr;

    dim3 dimBlock(256);
    dim3 dimGrid(cdiv(width*height, dimBlock.x));

    size_t shared_mem_size = num_bins * sizeof(int);

    calcHistKernel<<<dimGrid, dimBlock, shared_mem_size, at::cuda::getCurrentCUDAStream()>>>(
        img.data_ptr<unsigned char>(),
        mask_ptr,
        hist.data_ptr<int>(),
        width,
        height,
        img_channels,
        d_channels.data_ptr<int>(),
        d_histSize.data_ptr<int>(),
        d_ranges.data_ptr<float>(),
        dims
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    std::vector<int64_t> out_shape(histSize.begin(), histSize.end());
    nvtxRangePop();
    return hist.view(out_shape);
}