
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <iostream>

#include <thrust/transform.h>
#include <thrust/count.h>
#include <thrust/execution_policy.h>


#include "utils.cuh"

template <typename T>
struct ScharrKernel {
    __device__ __forceinline__ static constexpr int Kx(int i, int j) {
        constexpr int kx[3][3] = {
            { -3,   0,  3 },
            { -10,  0, 10 },
            { -3,   0,  3 }
        };
        return kx[i][j];
    }

    __device__ __forceinline__ static constexpr int Ky(int i, int j) {
        constexpr int ky[3][3] = {
            { -3, -10, -3 },
            {  0,   0,  0 },
            {  3,  10,  3 }
        };
        return ky[i][j];
    }
};


//functor - kernel dostaje obiekt ktory mowi jak liczyc
struct Scharr_functor {
 const uint8_t* tile;
    int tileW;

    __device__ __forceinline__
    int operator()(int center_idx) const {
        int gx = 0, gy = 0;

        #pragma unroll
        for (int i = -1; i <= 1; ++i)
            #pragma unroll
            for (int j = -1; j <= 1; ++j) {
                int v = tile[center_idx + i * tileW + j];
                gx += v * ScharrKernel<unsigned char>::Kx(i + 1, j + 1);
                gy += v * ScharrKernel<unsigned char>::Ky(i + 1, j + 1);
            }

        int mag = abs(gx) + abs(gy);
        return mag > 255 ? 255 : mag;
    }
};
 
//nasz real kernel
template <typename PixelT>
__global__ void Kernel(
 const PixelT* __restrict__ Pin,
    PixelT* __restrict__ Pout,
    uint8_t* __restrict__ mask,
    int width,
    int height
) {
    extern __shared__ uint8_t tile[];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int x  = blockIdx.x * blockDim.x + tx;
    int y  = blockIdx.y * blockDim.y + ty;

    int tileW = blockDim.x + 2;
    int center = (ty + 1) * tileW + (tx + 1);

    // ==== load center ====
    tile[center] = (x < width && y < height) ? Pin[y * width + x] : 0;

    // ==== halo ====
    if (tx == 0)
        tile[center - 1] = (x > 0 && y < height) ? Pin[y * width + x - 1] : 0;
    if (tx == blockDim.x - 1)
        tile[center + 1] = (x + 1 < width && y < height) ? Pin[y * width + x + 1] : 0;
    if (ty == 0)
        tile[center - tileW] = (y > 0 && x < width) ? Pin[(y - 1) * width + x] : 0;
    if (ty == blockDim.y - 1)
        tile[center + tileW] = (y + 1 < height && x < width) ? Pin[(y + 1) * width + x] : 0;

    __syncthreads();

    if (x >= width || y >= height) return;

    //uzycie functora w kernelu
    Scharr_functor op { tile, tileW };
    int value = op(center);

    Pout[y * width + x] = static_cast<PixelT>(value);
    mask[y * width + x] = (value == 255);
}
// reszta functorów potrzebna do thrusta
struct ThresholdFunctor {
    __device__ uint8_t operator()(uint8_t v) const {
        return v > 100 ? 255 : 0;
    }
};
struct IsOneFunctor {
    __device__ bool operator()(uint8_t v) const {
        return v == 1;
    }
};
struct DummyPairFunctor {
    int width;
    __device__ thrust::pair<int,int> operator()(int idx) const {
        return thrust::make_pair(idx/width, idx % width);
    }
};


template <typename PixelT>
torch::Tensor scharra_impl(torch::Tensor img){
    TORCH_CHECK(img.device().type() == torch::kCUDA);
    TORCH_CHECK(img.dtype() == torch::kByte);

    img = img.contiguous();

    const auto height = img.size(0);
    const auto width = img.size(1);
    const int N = width * height;

    auto result = torch::empty_like(img);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // execution policy + execution specifier
    auto policy = thrust::cuda::par.on(stream);

    uint8_t* d_mask = nullptr;
    cudaMalloc(&d_mask, N * sizeof(uint8_t));

    dim3 dimBlock = getOptimalBlockDim(width, height);
    dim3 dimGrid(cdiv(width, dimBlock.x), cdiv(height, dimBlock.y));

    size_t shmem = (dimBlock.x + 2) * (dimBlock.y + 2) * sizeof(uint8_t);

    Kernel<PixelT><<<dimGrid, dimBlock, shmem, stream>>>(
        img.data_ptr<PixelT>(), 
        result.data_ptr<PixelT>(), 
        d_mask,
        width, 
        height
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    //teoretycznie nie potrzebne ale zeby bylo cos  zthrusta 
    //bo to operacja liniowa wiec nie opoznia bardzo

    //funkcja thrust- liczaca ile pikseli jest nasyconych
    int overflow = thrust::count_if(
        policy,
        d_mask,
        d_mask + N,
        IsOneFunctor{}
    );
    cudaStreamSynchronize(stream);

    std::cout << "[Scharr] Pixels saturated (255): " << overflow << std::endl;

    // fancy iterator - mapowanie indeksow na pary (row, col)
    thrust::counting_iterator<int> it(0);
    //vocabulary types -alokacja pamieci na dummy wynik
    thrust::pair<int,int>* d_dummy = nullptr;
    cudaMalloc(&d_dummy, sizeof(thrust::pair<int,int>)); 

    thrust::transform(
        policy,
        it,
        it + 1,
        d_dummy,
        DummyPairFunctor{static_cast<int>(width)}
    );
    thrust::pair<int,int> dummy;
    
    cudaMemcpyAsync(
        &dummy,
        d_dummy,
        sizeof(dummy),
        cudaMemcpyDeviceToHost,
        stream
    );
    cudaStreamSynchronize(stream);

    std::cout << "[Scharr] Example mapping: index 0 -> (row="<< dummy.first << ", col=" << dummy.second << ")\n";
    cudaFree(d_dummy);

    //funkcja Thrust- progowanie wyniku
    thrust::transform(
        policy,
        result.data_ptr<PixelT>(),
        result.data_ptr<PixelT>() + N,
        result.data_ptr<PixelT>(),
        ThresholdFunctor()
    );
     cudaFree(d_mask);

    return result;
}

torch::Tensor scharra(torch::Tensor img) {
    return scharra_impl<uint8_t>(img);
}
