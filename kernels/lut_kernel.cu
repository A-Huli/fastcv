#include <nvtx3/nvToolsExt.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#ifdef USE_NVTX
#include <nvtx3/nvToolsExt.h>
#define NVTX_PUSH(x) nvtxRangePushA(x)
#define NVTX_POP()   nvtxRangePop()
#else
#define NVTX_PUSH(x)
#define NVTX_POP()
#endif

__global__ void lutKernelShared(const unsigned char* in, unsigned char* out, int n, const unsigned char* lut)
{
    __shared__ unsigned char sharedLut[256];

    for (int i = threadIdx.x; i < 256; i += blockDim.x)
        sharedLut[i] = lut[i];

    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
        out[idx] = sharedLut[in[idx]];
}

torch::Tensor lut_kernel(torch::Tensor img, torch::Tensor lut_tensor) {
    TORCH_CHECK(img.is_cuda(), "img must be CUDA");
    TORCH_CHECK(img.dtype() == torch::kByte);
    TORCH_CHECK(lut_tensor.is_cuda());
    TORCH_CHECK(lut_tensor.numel() == 256);

    img = img.contiguous();
    lut_tensor = lut_tensor.contiguous();

    auto out = torch::empty_like(img);

    int n = (int)img.numel();
    int block = 256;
    int grid  = (n + block - 1) / block;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    NVTX_PUSH("lut_kernel");

    lutKernelShared<<<grid, block, 0, stream>>>(
        img.data_ptr<unsigned char>(),
        out.data_ptr<unsigned char>(),
        n,
        lut_tensor.data_ptr<unsigned char>()
    );

    NVTX_POP();
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
