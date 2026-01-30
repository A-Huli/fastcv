#include <nvtx3/nvToolsExt.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <thrust/transform.h>
#include <thrust/execution_policy.h>
#include <thrust/device_ptr.h>

#ifdef USE_NVTX
#include <nvtx3/nvToolsExt.h>
#define NVTX_PUSH(x) nvtxRangePushA(x)
#define NVTX_POP()   nvtxRangePop()
#else
#define NVTX_PUSH(x)
#define NVTX_POP()
#endif

torch::Tensor lut_thrust(torch::Tensor img, torch::Tensor lut_tensor) {
    TORCH_CHECK(img.is_cuda());
    TORCH_CHECK(img.dtype() == torch::kByte);
    TORCH_CHECK(lut_tensor.is_cuda());
    TORCH_CHECK(lut_tensor.numel() == 256);

    img = img.contiguous();
    lut_tensor = lut_tensor.contiguous();

    auto out = torch::empty_like(img);
    int n = (int)img.numel();

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto policy = thrust::cuda::par.on(stream);

    const unsigned char* lut_ptr = lut_tensor.data_ptr<unsigned char>();

    NVTX_PUSH("lut_thrust");

    thrust::transform(
        policy,
        thrust::device_pointer_cast(img.data_ptr<unsigned char>()),
        thrust::device_pointer_cast(img.data_ptr<unsigned char>()) + n,
        thrust::device_pointer_cast(out.data_ptr<unsigned char>()),
        [lut_ptr] __host__ __device__(unsigned char x) {
            return lut_ptr[x];
        }
    );

    NVTX_POP();
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
