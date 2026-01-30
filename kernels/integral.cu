#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <thrust/device_ptr.h>
#include <thrust/transform.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/execution_policy.h>
#include <thrust/pair.h>
#include <nvtx3/nvToolsExt.h>

#include "utils.cuh"

struct CastToInt {
    __device__ int operator()(unsigned char x) const {
        return static_cast<int>(x);
    }
};

struct IndexValuePair {
    __device__ thrust::pair<int, int> operator()(const thrust::tuple<int, int>& t) const {
        int idx = thrust::get<0>(t);
        int val = thrust::get<1>(t);
        return thrust::make_pair(idx, val);
    }
};

struct ExtractValue {
    __device__ int operator()(const thrust::pair<int, int>& p) const {
        return p.second;
    }
};

__global__ void rowPrefixSumKernel(int* data, int width, int height) {
    extern __shared__ int shared_row[];

    int r = blockIdx.x; 
    int tid = threadIdx.x;

    if (r >= height) return;

    for (int i = tid; i < width; i += blockDim.x) {
        shared_row[i] = data[r * width + i];
    }

    __syncthreads(); 

    if (tid == 0) {
        for (int i = 1; i < width; i++) {
            shared_row[i] += shared_row[i - 1];
        }
    }

    __syncthreads();

    for (int i = tid; i < width; i += blockDim.x) {
        data[r * width + i] = shared_row[i];
    }
}

__global__ void colPrefixSumKernel(int* Ptemp, int* Pout, int width, int height) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (c >= width) {
        return;
    }
    
    int sum = 0;
    for (int r = 0; r < height; r++) {
        sum += Ptemp[r * width + c];
        Pout[r * width + c] = sum;
    }
}


torch::Tensor integral(torch::Tensor img){
    nvtxRangePush("Integral: Total");
    
    TORCH_CHECK(img.device().type() == torch::kCUDA);
    TORCH_CHECK(img.dtype() == torch::kByte);

    img = img.contiguous();

    const auto height = img.size(0);
    const auto width = img.size(1);
    const auto num_elements = width * height;

    auto temp = torch::empty({height, width}, 
                             torch::TensorOptions()
                                 .dtype(torch::kInt32)
                                 .device(img.device()));

    auto pairs_temp = torch::empty({height, width}, 
                                   torch::TensorOptions()
                                       .dtype(torch::kInt32)
                                       .device(img.device()));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    thrust::device_ptr<unsigned char> d_input(img.data_ptr<unsigned char>());
    thrust::device_ptr<int> d_temp(temp.data_ptr<int>());

    nvtxRangePush("Thrust Transform Pipeline");
    auto cast_iter = thrust::make_transform_iterator(d_input, CastToInt());

    auto counting_iter = thrust::make_counting_iterator(0);

    auto zipped_iter = thrust::make_zip_iterator(thrust::make_tuple(counting_iter, cast_iter));

    auto pair_iter = thrust::make_transform_iterator(zipped_iter, IndexValuePair());
    auto value_iter = thrust::make_transform_iterator(pair_iter, ExtractValue());

    thrust::copy(thrust::cuda::par.on(stream),
                 value_iter,
                 value_iter + num_elements,
                 d_temp);
    nvtxRangePop();

    auto result = torch::empty({height, width}, 
                               torch::TensorOptions()
                                   .dtype(torch::kInt32)
                                   .device(img.device()));

    // Step 1: Compute row-wise prefix sums
    nvtxRangePush("Kernel: Row Prefix Sums");
    dim3 dimBlockRow(1, 256);
    dim3 dimGridRow(1, cdiv(height, dimBlockRow.y));
    
    size_t sharedMemSize = width * sizeof(int);

    rowPrefixSumKernel<<<dimGridRow, dimBlockRow, sharedMemSize, stream>>>(
        temp.data_ptr<int>(),
        width, 
        height);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    nvtxRangePop();

    // Step 2: Compute column-wise prefix sums
    nvtxRangePush("Kernel: Column Prefix Sums");
    dim3 dimBlockCol(256, 1);
    dim3 dimGridCol(cdiv(width, dimBlockCol.x), 1);
    
    colPrefixSumKernel<<<dimGridCol, dimBlockCol, 0, stream>>>(
        temp.data_ptr<int>(), 
        result.data_ptr<int>(), 
        width, 
        height);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    nvtxRangePop();

    nvtxRangePop();

    int* d_max_val;
    cudaMalloc(&d_max_val, sizeof(int));

    nvtxRangePush("Benchmark: Thrust Max Reduction");
    int max_thrust = thrust::reduce(thrust::cuda::par.on(stream),
                                    result.data_ptr<int>(),
                                    result.data_ptr<int>() + num_elements,
                                    0,
                                    thrust::maximum<int>());
    nvtxRangePop();

    nvtxRangePush("Benchmark: CUB Max Reduction");
    
    void* d_temp_storage = NULL;
    size_t temp_storage_bytes = 0;
    cub::DeviceReduce::Max(d_temp_storage, temp_storage_bytes, 
                           result.data_ptr<int>(), d_max_val, num_elements, stream);
    
    cudaMalloc(&d_temp_storage, temp_storage_bytes);
    
    cub::DeviceReduce::Max(d_temp_storage, temp_storage_bytes, 
                           result.data_ptr<int>(), d_max_val, num_elements, stream);
    
    
    nvtxRangePop();

    cudaFree(d_temp_storage);
    cudaFree(d_max_val);
    return result;
}