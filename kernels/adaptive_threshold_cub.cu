#include <torch/extension.h>
#include <iostream>
#include <vector>
#include <cstdio>

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <cub/cub.cuh>

#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <thrust/transform.h>
#include <thrust/copy.h>
#include <thrust/sequence.h>

#include <nvtx3/nvToolsExt.h>

const uint32_t COLOR_GREEN = 0xFF00FF00;
const uint32_t COLOR_RED   = 0xFFFF0000;
const uint32_t COLOR_BLUE  = 0xFF0000FF;

void pushRangeCUB(const char* label, uint32_t color) {
    nvtxEventAttributes_t eventAttrib = {0};
    eventAttrib.version = NVTX_VERSION;
    eventAttrib.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    eventAttrib.colorType = NVTX_COLOR_ARGB;
    eventAttrib.color = color;
    eventAttrib.messageType = NVTX_MESSAGE_TYPE_ASCII;
    eventAttrib.message.ascii = label;
    nvtxRangePushEx(&eventAttrib);
}

void popRangeCUB() {
    nvtxRangePop();
}

// Inicjalizacja bufora SAT
__global__ void initSATKernel(const unsigned char* src, unsigned int* dst, int numPixels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numPixels) {
        dst[idx] = (unsigned int)src[idx];
    }
}

// Korekta wierszy po globalnym skanie
__global__ void adjustRowsKernel(unsigned int* d_sat, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;
    if (y == 0) return; 

    unsigned int prev_row_last_val = d_sat[y * width - 1];
    d_sat[y * width + x] -= prev_row_last_val;
}

// Skanowanie pionowe
__global__ void columnScanKernel(unsigned int* d_img, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    for (int y = 1; y < height; ++y) {
        d_img[y * width + x] += d_img[(y - 1) * width + x];
    }
}

// Finalne progowanie z użyciem obrazu całkowego
template <int R>
__global__ void thresholdSATKernel(const unsigned int* sat, unsigned char* d_out, 
                                   int width, int height, int C_param) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int x0 = max(0, x - R);
    int y0 = max(0, y - R);
    int x1 = min(width - 1, x + R);
    int y1 = min(height - 1, y + R);

    unsigned int A = (x0 > 0 && y0 > 0) ? sat[(y0 - 1) * width + (x0 - 1)] : 0;
    unsigned int B = (y0 > 0)           ? sat[(y0 - 1) * width + x1]       : 0;
    unsigned int C_val = (x0 > 0)       ? sat[y1 * width + (x0 - 1)]       : 0;
    unsigned int D =                      sat[y1 * width + x1];

    unsigned int sum = D - B - C_val + A;
    int count = (x1 - x0 + 1) * (y1 - y0 + 1);
    
    unsigned int mean = sum / count;
    
    // Odtworzenie wartości piksela z SAT
    unsigned int pA = (x > 0 && y > 0) ? sat[(y - 1) * width + (x - 1)] : 0;
    unsigned int pB = (y > 0)          ? sat[(y - 1) * width + x]       : 0;
    unsigned int pC = (x > 0)          ? sat[y * width + (x - 1)]       : 0;
    unsigned int pD =                    sat[y * width + x];
    
    unsigned char pixelVal = (unsigned char)(pD - pB - pC + pA);

    if ((int)pixelVal > ((int)mean - C_param)) {
        d_out[y * width + x] = 255;
    } else {
        d_out[y * width + x] = 0;
    }
}

torch::Tensor adaptive_threshold_cub(torch::Tensor img, int C_param) {
    int height = img.size(0);
    int width = img.size(1);
    int numPixels = width * height;

    auto optionsUI = torch::TensorOptions().dtype(torch::kInt32).device(img.device());
    auto optionsUC = torch::TensorOptions().dtype(torch::kUInt8).device(img.device());
    
    torch::Tensor sat_tensor = torch::empty({height, width}, optionsUI);
    torch::Tensor out_tensor = torch::empty({height, width}, optionsUC);
    
    thrust::device_vector<unsigned char> d_gray(numPixels);

    uchar3* d_in_rgb_ptr = (uchar3*)img.data_ptr<unsigned char>();
    unsigned int* d_sat_ptr = (unsigned int*)sat_tensor.data_ptr<int>();
    unsigned char* d_out_ptr = out_tensor.data_ptr<unsigned char>();

    // Konwersja RGB -> Grayscale
    pushRangeCUB("RGB to Gray", COLOR_BLUE);
    thrust::device_ptr<uchar3> t_in_rgb(d_in_rgb_ptr);
    thrust::transform(t_in_rgb, t_in_rgb + numPixels, d_gray.begin(),
        [] __device__ (const uchar3& p) {
            return (unsigned char)(0.114f * p.x + 0.587f * p.y + 0.299f * p.z);
        }
    );
    popRangeCUB();
    cudaDeviceSynchronize();
    
    // Inicjalizacja bufora SAT
    pushRangeCUB("Init SAT", COLOR_BLUE);
    unsigned char* raw_gray = thrust::raw_pointer_cast(d_gray.data());
    int threads = 256;
    int blocks = (numPixels + threads - 1) / threads;
    initSATKernel<<<blocks, threads>>>(raw_gray, d_sat_ptr, numPixels);
    popRangeCUB();
    cudaGetLastError();
    cudaDeviceSynchronize();

    // Globalny Skan
    pushRangeCUB("CUB Global Scan", COLOR_RED);
    void* d_temp_storage = NULL;
    size_t temp_storage_bytes = 0;

    // Zapytanie o rozmiar bufora
    cub::DeviceScan::InclusiveSum(d_temp_storage, temp_storage_bytes,
        d_sat_ptr, d_sat_ptr, numPixels);
    
    thrust::device_vector<uint8_t> d_temp_storage_vec(temp_storage_bytes);
    d_temp_storage = thrust::raw_pointer_cast(d_temp_storage_vec.data());

    // Właściwy skan
    cub::DeviceScan::InclusiveSum(d_temp_storage, temp_storage_bytes,
        d_sat_ptr, d_sat_ptr, numPixels);
    popRangeCUB();
    cudaDeviceSynchronize();

    // Korekta wierszy
    pushRangeCUB("Adjust Rows", COLOR_RED);
    const int BLOCK = 16;
    dim3 block(BLOCK, BLOCK);
    dim3 grid((width + BLOCK - 1)/BLOCK, (height + BLOCK - 1)/BLOCK);
    adjustRowsKernel<<<grid, block>>>(d_sat_ptr, width, height);
    cudaGetLastError();
    cudaDeviceSynchronize();
    popRangeCUB();

    // Skanowanie kolumn
    pushRangeCUB("Column Scan", COLOR_RED);
    int threadsCol = 256;
    int blocksCol = (width + threadsCol - 1) / threadsCol;
    columnScanKernel<<<blocksCol, threadsCol>>>(d_sat_ptr, width, height);
    cudaGetLastError();
    cudaDeviceSynchronize();
    popRangeCUB();

    // Progowanie adaptacyjne
    pushRangeCUB("Threshold Kernel", COLOR_GREEN);
    thresholdSATKernel<12><<<grid, block>>>(d_sat_ptr, d_out_ptr, width, height, C_param);
    cudaGetLastError();
    cudaDeviceSynchronize();
    popRangeCUB();

    return out_tensor;
}