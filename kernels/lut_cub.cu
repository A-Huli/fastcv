#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <cub/block/block_load.cuh>
#include <cub/block/block_store.cuh>

#ifndef CUB_NS_QUALIFIER
#define CUB_NS_QUALIFIER cub
#endif

template <int BLOCK_THREADS, int ITEMS_PER_THREAD>
__global__ void lutCubKernel(const unsigned char* __restrict__ in, unsigned char* __restrict__ out, int n, const unsigned char* __restrict__ lut)
{
    __shared__ unsigned char sLut[256];
    for (int i = threadIdx.x; i < 256; i += BLOCK_THREADS) {
        sLut[i] = lut[i];
    }
    __syncthreads();

    using BlockLoadT  = CUB_NS_QUALIFIER::BlockLoad<unsigned char, BLOCK_THREADS, ITEMS_PER_THREAD,
                                                    CUB_NS_QUALIFIER::BLOCK_LOAD_WARP_TRANSPOSE>;
    using BlockStoreT = CUB_NS_QUALIFIER::BlockStore<unsigned char, BLOCK_THREADS, ITEMS_PER_THREAD,
                                                     CUB_NS_QUALIFIER::BLOCK_STORE_WARP_TRANSPOSE>;

    __shared__ typename BlockLoadT::TempStorage  load_smem;
    __shared__ typename BlockStoreT::TempStorage store_smem;

    const int block_offset = (blockIdx.x * BLOCK_THREADS * ITEMS_PER_THREAD);

    unsigned char items[ITEMS_PER_THREAD];

    BlockLoadT(load_smem).Load(in + block_offset, items, n - block_offset, 0);
    __syncthreads();

#pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; i++) {
        items[i] = sLut[items[i]];
    }
    __syncthreads();

    BlockStoreT(store_smem).Store(out + block_offset, items, n - block_offset);
}

torch::Tensor lut_cub(torch::Tensor img, torch::Tensor lut_tensor) {
    TORCH_CHECK(img.is_cuda(), "img must be CUDA");
    TORCH_CHECK(img.dtype() == torch::kByte, "img must be uint8");
    TORCH_CHECK(lut_tensor.is_cuda(), "lut must be CUDA");
    TORCH_CHECK(lut_tensor.dtype() == torch::kByte, "lut must be uint8");
    TORCH_CHECK(lut_tensor.numel() == 256, "lut must have 256 entries");

    img = img.contiguous();
    lut_tensor = lut_tensor.contiguous();

    auto out = torch::empty_like(img);

    const int n = (int)img.numel();

    constexpr int BLOCK_THREADS = 256;
    constexpr int ITEMS_PER_THREAD = 4;

    const int items_per_block = BLOCK_THREADS * ITEMS_PER_THREAD;
    const int grid = (n + items_per_block - 1) / items_per_block;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    lutCubKernel<BLOCK_THREADS, ITEMS_PER_THREAD><<<grid, BLOCK_THREADS, 0, stream>>>(
        img.data_ptr<unsigned char>(),
        out.data_ptr<unsigned char>(),
        n,
        lut_tensor.data_ptr<unsigned char>()
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
