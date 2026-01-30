#include <iostream>
#include <vector>
#include <string>
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <thrust/device_vector.h> 
#include <thrust/host_vector.h>

__device__ int edges(int idx, int max_size) {
    if (idx < 0) return 0;
    if (idx >= max_size) return max_size - 1;
    return idx;
}

__global__ void split_channels_kernel(const unsigned char* input, float* ch_b, float* ch_g, float* ch_r, int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        int pixel_idx = (y * width + x) * channels;
        int plane_idx = y * width + x;
        ch_b[plane_idx] = static_cast<float>(input[pixel_idx + 0]);
        ch_g[plane_idx] = static_cast<float>(input[pixel_idx + 1]);
        ch_r[plane_idx] = static_cast<float>(input[pixel_idx + 2]);
    }
}

__global__ void rows_kernel(const float* input, float* output, int width, int height, int r_w) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        float sum = 0.0f;
        for (int i = -r_w; i <= r_w; ++i) {
            sum += input[y * width + edges(x + i, width)];
        }
        output[y * width + x] = sum;
    }
}

__global__ void cols_kernel(const float* input, float* output, int width, int height, int r_h, bool normalize, float area) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        float sum = 0.0f;
        for (int i = -r_h; i <= r_h; ++i) {
            sum += input[edges(y + i, height) * width + x];
        }
        output[y * width + x] = normalize ? (sum / area) : sum;
    }
}

__global__ void merge_channels_kernel(const float* ch_b, const float* ch_g, const float* ch_r, unsigned char* output, int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    auto over_vals = [] __device__ (float value) -> unsigned char {
        if (value < 0.0f) return 0;
        if (value > 255.0f) return 255;
        return static_cast<unsigned char>(value);
    };

    if (x < width && y < height) {
        int pixel_idx = (y * width + x) * channels;
        int plane_idx = y * width + x;
        output[pixel_idx + 0] = over_vals(ch_b[plane_idx]);
        output[pixel_idx + 1] = over_vals(ch_g[plane_idx]);
        output[pixel_idx + 2] = over_vals(ch_r[plane_idx]);
    }
}

void run_kernels(float* d_in, float* d_out, float* d_temp, int w, int h, int fh, int fw, bool norm, cudaStream_t stream) {
    dim3 blockSize(16, 16);
    dim3 gridSize((w + blockSize.x - 1) / blockSize.x, (h + blockSize.y - 1) / blockSize.y);
    float area = static_cast<float>((fw * fh));

    rows_kernel<<<gridSize, blockSize, 0, stream>>>(d_in, d_temp, w, h, fw / 2);
    cols_kernel<<<gridSize, blockSize, 0, stream>>>(d_temp, d_out, w, h, fh / 2, norm, area);
}

torch::Tensor boxFilter(torch::Tensor input, bool normalized, int filter_h, int filter_w) {
    // nvtx3::scoped_range r{"run_kernels"};

    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.dtype() == torch::kUInt8, "Input must be uint8");

    int height = input.size(0);
    int width = input.size(1);
    int channels = input.size(2);
    int num_pixels = width * height;

    thrust::device_vector<float> ch_b(num_pixels);
    thrust::device_vector<float> ch_g(num_pixels);
    thrust::device_vector<float> ch_r(num_pixels);
    
    thrust::device_vector<float> temp_b(num_pixels);
    thrust::device_vector<float> temp_g(num_pixels);
    thrust::device_vector<float> temp_r(num_pixels);

    thrust::device_vector<float> out_b(num_pixels);
    thrust::device_vector<float> out_g(num_pixels);
    thrust::device_vector<float> out_r(num_pixels);

    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, (height + blockSize.y - 1) / blockSize.y);

    split_channels_kernel<<<gridSize, blockSize>>>(
        input.data_ptr<unsigned char>(),
        thrust::raw_pointer_cast(ch_b.data()),
        thrust::raw_pointer_cast(ch_g.data()),
        thrust::raw_pointer_cast(ch_r.data()),
        width, height, channels
    );

    cudaStream_t streams[3];
    for(int i=0; i<3; i++) cudaStreamCreate(&streams[i]);

    run_kernels(
        thrust::raw_pointer_cast(ch_b.data()), 
        thrust::raw_pointer_cast(out_b.data()), 
        thrust::raw_pointer_cast(temp_b.data()), 
        width, height, filter_h, filter_w, normalized, streams[0]
    );

    run_kernels(
        thrust::raw_pointer_cast(ch_g.data()), 
        thrust::raw_pointer_cast(out_g.data()), 
        thrust::raw_pointer_cast(temp_g.data()), 
        width, height, filter_h, filter_w, normalized, streams[1]
    );

    run_kernels(
        thrust::raw_pointer_cast(ch_r.data()), 
        thrust::raw_pointer_cast(out_r.data()), 
        thrust::raw_pointer_cast(temp_r.data()), 
        width, height, filter_h, filter_w, normalized, streams[2]
    );

    for (int i = 0; i < 3; i++) cudaStreamSynchronize(streams[i]);

    auto output = torch::empty_like(input);
    
    merge_channels_kernel<<<gridSize, blockSize>>>(
        thrust::raw_pointer_cast(out_b.data()),
        thrust::raw_pointer_cast(out_g.data()),
        thrust::raw_pointer_cast(out_r.data()),
        output.data_ptr<unsigned char>(),
        width, height, channels
    );

    for (int i = 0; i < 3; i++) cudaStreamDestroy(streams[i]);

    return output;
}