#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include <thrust/device_vector.h>
#include <thrust/reduce.h>
#include <thrust/transform.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/execution_policy.h>
#include <thrust/pair.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

using uchar = unsigned char; // allias for unsgined char

constexpr int MAX_RADIUS = 32; // maksimal radius which can be given
constexpr int MAX_KERNEL_WIDTH = 2 * MAX_RADIUS + 1; // define constant max kernel width for kernel weights

__constant__ float c_kernel[MAX_KERNEL_WIDTH]; // constant memory for gaussian weights (for max width)


// Converts float to uchar with clamping (0-255) and rounding to nearest.
struct CastToUchar {
    __host__ __device__
    uchar operator()(float x) const {
        float val = fminf(fmaxf(x, 0.0f), 255.0f);
        return static_cast<uchar>(val + 0.5f);
    }
};

// calc the kernel weights 
void UpdateKernel(int radius, thrust::device_vector<float>& d_kernel) {
    float sigma = std::max(radius / 2.0f, 1.0f);
    int kernelWidth = 2 * radius + 1;
    float denominator = 2.0f * sigma * sigma;
    
    d_kernel.resize(kernelWidth);
    auto ids = thrust::make_counting_iterator(0);
    
    auto gauss_lambda = [=] __host__ __device__ (int idx) {
        float x = static_cast<float>(idx - radius);
        return expf(-(x * x) / denominator);
    };
    
    auto gaussian_iter = thrust::make_transform_iterator(ids, gauss_lambda);
    thrust::copy(gaussian_iter, gaussian_iter + kernelWidth, d_kernel.begin()); // copy virtual vec to phisical GPU memory
    
    float sum = thrust::reduce(d_kernel.begin(), d_kernel.end(), 0.0f, thrust::plus<float>());
    // normalize our weights up to 1 
    thrust::transform(d_kernel.begin(), d_kernel.end(), d_kernel.begin(),
        [=] __device__ (float val) { return val / sum; });
}
// we calculate blur separetly for horizont and vertical
// it's more efficient

__global__ void gaussian_blur_horizontal(
    const unsigned char* __restrict__ input,
    float* __restrict__ output,
    int width, int height, int channels, int radius) 
{
    // setting thread coordinates
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    // Out-of-memory protection
    if (x >= width || y >= height) return;
    // Loop for channels for rgb it's 3 
    for (int c = 0; c < channels; ++c) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = -radius; k <= radius; ++k) {
            // Edge support (when it is on the edge it takes the edge pixels)
            int bound_x = min(max(x + k, 0), width - 1);
            // get input values and calc new pexel values using kernel weights
            unsigned char val = input[(y * width + bound_x) * channels + c];
            sum += static_cast<float>(val) * c_kernel[k + radius];
        }
        output[(y * width + x) * channels + c] = sum;
    }
}

__global__ void gaussian_blur_vertical_float(
    const float* __restrict__ input,
    float* __restrict__ output,
    int width, int height, int channels, int radius) 
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;
    for (int c = 0; c < channels; ++c) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = -radius; k <= radius; ++k) {
            int bound_y = min(max(y + k, 0), height - 1);
            float val = input[(bound_y * width + x) * channels + c];
            sum += val * c_kernel[k + radius];
        }
        output[(y * width + x) * channels + c] = sum;
    }
}
// main function where we define our kernel and 
torch::Tensor gaussian_blur(torch::Tensor input, int radius) {
    // extract dimensions to handle [H,W] / [H,W,C] inputs
    int height = input.size(0);
    int width = input.size(1);
    int channels = (input.dim() == 3) ? input.size(2) : 1;
    int kernelWidth = 2 * radius + 1;
    int num_pixels = height * width * channels;

    // Synchronize with PyThorch's current CUDA stream 
    // This ensures our kernels don't run before previous PyTorch operations are finished.
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    // Prepare Gaussian weight and copy to Constant Memory
    thrust::device_vector<float> d_kernel_vec;
    UpdateKernel(radius, d_kernel_vec);
    
    const float* raw_ptr = thrust::raw_pointer_cast(d_kernel_vec.data());
    
    // Async copy is crucial here to not block the CPU thread
    cudaMemcpyToSymbolAsync(c_kernel, raw_ptr, kernelWidth * sizeof(float), 0, cudaMemcpyDeviceToDevice, stream);

    //Allocate intermediate buffers.
    auto float_var = torch::TensorOptions().dtype(torch::kFloat32).device(input.device());
    auto buffer = torch::empty({height, width, channels}, float_var);
    auto buffer_v = torch::empty({height, width, channels}, float_var);
    auto output = torch::empty_like(input);

    //Calculate Grid and Block dimensions for 2D execution
    dim3 threads(16, 16);
    dim3 blocks((width + threads.x - 1) / threads.x, (height + threads.y - 1) / threads.y);
    
    //Execute Separable Convolution 
    //Horizontal
    gaussian_blur_horizontal<<<blocks, threads, 0, stream>>>(
        input.data_ptr<uchar>(),
        buffer.data_ptr<float>(),
        width, height, channels, radius
    );
    //Vertical convolution
    gaussian_blur_vertical_float<<<blocks, threads, 0, stream>>>(
        buffer.data_ptr<float>(),
        buffer_v.data_ptr<float>(),
        width, height, channels, radius
    );
    //Cast float results back to uchar (0-255).
    thrust::device_ptr<float> d_blur_ptr(buffer_v.data_ptr<float>());
    thrust::device_ptr<uchar> d_out_ptr(output.data_ptr<uchar>());

    // Using Thrust with a custom policy to ensure it runs on the specific PyTorch stream.
    auto policy = thrust::cuda::par.on(stream);
    thrust::transform(policy,d_blur_ptr,d_blur_ptr + num_pixels,d_out_ptr,CastToUchar());
    
    //Error Checking
    C10_CUDA_CHECK(cudaGetLastError()); // checking errors in previous kernels
    return output;
}