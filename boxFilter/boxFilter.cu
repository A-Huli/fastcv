%%writefile box_filter_cuda.cu
#include <iostream>
#include <vector>
#include <string>
#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include "nvtx3.hpp"

using namespace std;
using namespace cv;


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

// --- MAIN ---

int main() {
    nvtx3::scoped_range r{"main"};
    bool norm = true;
    int filtr_h = 31;
    int filtr_w = 31;
    string input_file = "nvidia.jpg";

    Mat img_cv = imread(input_file);
    if (img_cv.empty()) { cout << "Brak pliku" << endl; return -1; }

    int width = img_cv.cols;
    int height = img_cv.rows;
    int channels = img_cv.channels();
    int num_pixels = width * height;

    thrust::device_vector<unsigned char> input(img_cv.data, img_cv.data + (num_pixels * channels));

    thrust::device_vector<float> ch_b(num_pixels);
    thrust::device_vector<float> ch_g(num_pixels);
    thrust::device_vector<float> ch_r(num_pixels);

    thrust::device_vector<float> out_b(num_pixels);
    thrust::device_vector<float> out_g(num_pixels);
    thrust::device_vector<float> out_r(num_pixels);

    thrust::device_vector<float> temp_b(num_pixels);
    thrust::device_vector<float> temp_g(num_pixels);
    thrust::device_vector<float> temp_r(num_pixels);

    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, (height + blockSize.y - 1) / blockSize.y);

    split_channels_kernel<<<gridSize, blockSize>>>(
        thrust::raw_pointer_cast(input.data()),
        thrust::raw_pointer_cast(ch_b.data()),
        thrust::raw_pointer_cast(ch_g.data()),
        thrust::raw_pointer_cast(ch_r.data()),
        width, height, channels
    );

    // asynchro
    cudaStream_t streams[3];
    {
        nvtx3::scoped_range r{"async"};
        for(int i=0; i<3; i++) cudaStreamCreate(&streams[i]);

        // channel B - Stream 0
        run_kernels(
            thrust::raw_pointer_cast(ch_b.data()),
            thrust::raw_pointer_cast(out_b.data()),
            thrust::raw_pointer_cast(temp_b.data()),
            width, height, filtr_h, filtr_w, norm, streams[0]
        );

        // channel G - Stream 1
        run_kernels(
            thrust::raw_pointer_cast(ch_g.data()),
            thrust::raw_pointer_cast(out_g.data()),
            thrust::raw_pointer_cast(temp_g.data()),
            width, height, filtr_h, filtr_w, norm, streams[1]
        );
        // channel R - Stream 2
        run_kernels(
            thrust::raw_pointer_cast(ch_r.data()),
            thrust::raw_pointer_cast(out_r.data()),
            thrust::raw_pointer_cast(temp_r.data()),
            width, height, filtr_h, filtr_w, norm, streams[2]
        );


        for (int i = 0; i < 3; i++) cudaStreamSynchronize(streams[i]);
    
    }
    thrust::device_vector<unsigned char> output(num_pixels * channels);
    merge_channels_kernel<<<gridSize, blockSize>>>(
        thrust::raw_pointer_cast(out_b.data()),
        thrust::raw_pointer_cast(out_g.data()),
        thrust::raw_pointer_cast(out_r.data()),
        thrust::raw_pointer_cast(output.data()),
        width, height, channels
    );

    Mat result_img(height, width, CV_8UC3);
    {
        nvtx3::scoped_range r{"copy"};
        thrust::copy(output.begin(), output.end(), result_img.data);
    }
    imwrite("wynik_cuda.jpg", result_img);

    for (int i = 0; i < 3; i++) cudaStreamDestroy(streams[i]);

    return 0;
}