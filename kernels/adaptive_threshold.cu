#include <torch/extension.h>
#include <iostream>

#include <nvtx3/nvToolsExt.h>

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <thrust/host_vector.h>
#include <thrust/device_vector.h>

const uint32_t COLOR_GREEN = 0xFF00FF00;
const uint32_t COLOR_RED   = 0xFFFF0000;
const uint32_t COLOR_BLUE  = 0xFF0000FF;

// Funkcje do NVTX
void pushRange(const char* label, uint32_t color) {
    nvtxEventAttributes_t eventAttrib = {0};
    eventAttrib.version = NVTX_VERSION;
    eventAttrib.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    eventAttrib.colorType = NVTX_COLOR_ARGB;
    eventAttrib.color = color;
    eventAttrib.messageType = NVTX_MESSAGE_TYPE_ASCII;
    eventAttrib.message.ascii = label;
    nvtxRangePushEx(&eventAttrib);
}

void popRange() {
    nvtxRangePop();
}

// Funkcja pomocnicza
__device__ int clamp(int value, int minVal, int maxVal) {
    if (value < minVal) return minVal;
    if (value > maxVal) return maxVal;
    return value;
}

template <int BLOCK_W, int RADIUS>
__global__ void adaptiveThresholdKernel(const unsigned char* d_in, unsigned char* d_out, 
                                        int width, int height, int C) {
    // Definicja shared memory
    const int SMD = BLOCK_W + 2 * RADIUS;
    __shared__ unsigned char sm[SMD * SMD];

    int globalBlockX = blockIdx.x * blockDim.x - RADIUS;
    int globalBlockY = blockIdx.y * blockDim.y - RADIUS;

    // Linearyzacja watkow 
    int tid = threadIdx.y * blockDim.x + threadIdx.x; 
    int numThreads = blockDim.x * blockDim.y;

    // Ładowanie danych z obrazu do shared mem
    for (int i = tid; i < SMD * SMD; i += numThreads) {
        // zamiana indeksu 1D na wspolrzedne 2D
        int sm_y = i / SMD;
        int sm_x = i % SMD;

        // przeliczenie na wspolrzedne globalne obrazu
        int global_x = clamp(globalBlockX + sm_x, 0, width - 1);
        int global_y = clamp(globalBlockY + sm_y, 0, height - 1);

        sm[i] = d_in[global_y * width + global_x];
    }

    __syncthreads();

    // Wspolrzedne watku w obrazie
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int suma = 0;
        
        //Nasza pozycja wewnatrz Shared Memory
        int local_x = threadIdx.x + RADIUS;
        int local_y = threadIdx.y + RADIUS;

        // Pętla liczaca sume
        for (int dy = -RADIUS; dy <= RADIUS; ++dy) {
            for (int dx = -RADIUS; dx <= RADIUS; ++dx) {
                suma += sm[(local_y + dy) * SMD + (local_x + dx)];
            }
        }

        int count = (2 * RADIUS + 1) * (2 * RADIUS + 1);
        int mean = suma / count;

        // Progowanie
        unsigned char pixelVal = sm[local_y * SMD + local_x];
        if (pixelVal > (mean - C)) {
            d_out[y * width + x] = 255;
        } else {
            d_out[y * width + x] = 0;
        }
    }
}

torch::Tensor adaptive_threshold(torch::Tensor img, int C_param) {

    int height = img.size(0);
    int width = img.size(1);
    int numPixels = width * height;

    // Przygotowanie wyjscia i bufora gray na GPU
    auto options = torch::TensorOptions().dtype(torch::kUInt8).device(img.device());
    torch::Tensor gray_tensor = torch::empty({height, width}, options);
    torch::Tensor out_tensor = torch::empty({height, width}, options);

    // Parametry algorytmu
    const int BLOCK_SIZE = 16;
    const int R_VAL = 12;
    dim3 blockSize(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, 
                  (height + blockSize.y - 1) / blockSize.y);

    pushRange("Memory transfer", COLOR_BLUE);

    // Wskazniki na pamiec GPU
    uchar3* d_in_rgb_ptr = (uchar3*)img.data_ptr<unsigned char>();
    unsigned char* d_gray_ptr = gray_tensor.data_ptr<unsigned char>();
    unsigned char* d_out_ptr = out_tensor.data_ptr<unsigned char>();

    // Konwersja RGB -> Gray
    thrust::device_ptr<uchar3> t_in_rgb(d_in_rgb_ptr);
    thrust::device_ptr<unsigned char> t_gray(d_gray_ptr);

    popRange();

    pushRange("Greyscale conversion", COLOR_GREEN);

    thrust::transform(t_in_rgb, t_in_rgb + numPixels, t_gray,
        [] __device__ (const uchar3& p) {
            return (unsigned char)(0.114f * p.x + 0.587f * p.y + 0.299f * p.z);
        }
    );

    popRange();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    pushRange("GPU", COLOR_RED);

    //Uruchomienie kernela
    adaptiveThresholdKernel<BLOCK_SIZE, R_VAL><<<gridSize, blockSize>>>(
        d_gray_ptr, d_out_ptr, width, height, C_param
    );

    cudaEventSynchronize(stop);

    // Znacznik stop: GPU
    popRange();

    float gpu_milliseconds = 0;

    // Wyswietlanie
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return out_tensor;
}