#include <iostream>
#include <algorithm>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/transform_reduce.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/execution_policy.h>
#include <thrust/extrema.h>
#include <cub/cub.cuh>

using pixelType = unsigned char;
#define blockSize 16

struct pixelDiff {
    __host__ __device__ unsigned long long int operator()(const thrust::tuple<pixelType, pixelType>& t) const {
        int inVal = (int)thrust::get<0>(t);
        int outVal = (int)thrust::get<1>(t);
        return (unsigned long long int)abs(inVal - outVal);
    }
};

template <typename T>
__device__ void bubbleSort(T* table, int length) {
    for (int i = 0; i < length - 1; ++i) {
        for (int j = 0; j < length - i - 1; ++j) {
            if (table[j] > table[j + 1]) {
                T temp = table[j];
                table[j] = table[j + 1];
                table[j + 1] = temp;
            }
        }
    }
}

template <int windowRadius>
__global__ void medianBlurKernel(const pixelType* inputImage, pixelType* outputImage, int width, int height) {
    constexpr int tileSize = blockSize + 2 * windowRadius;
    constexpr int diameter = 2 * windowRadius + 1;
    constexpr int numberOfElements = diameter * diameter;

    __shared__ pixelType sharedMemory[tileSize][tileSize][3];
    
    int globalX = blockIdx.x * blockDim.x + threadIdx.x;
    int globalY = blockIdx.y * blockDim.y + threadIdx.y;
    int localX = threadIdx.x + windowRadius;
    int localY = threadIdx.y + windowRadius;
    int firstOfX = blockIdx.x * blockDim.x - windowRadius;
    int firstOfY = blockIdx.y * blockDim.y - windowRadius;

    for (int row = threadIdx.y; row < tileSize; row += blockDim.y) {
        for (int column = threadIdx.x; column < tileSize; column += blockDim.x) {
            int currentX = firstOfX + column;
            int currentY = firstOfY + row;
            if (currentX < 0) currentX = 0;
            if (currentY < 0) currentY = 0; 
            if (currentX >= width) currentX = width - 1; 
            if (currentY >= height) currentY = height - 1;
            int offset = (currentY * width + currentX) * 3;
            sharedMemory[row][column][0] = inputImage[offset];
            sharedMemory[row][column][1] = inputImage[offset + 1];
            sharedMemory[row][column][2] = inputImage[offset + 2];
        }
    }

    __syncthreads();

    if (globalX < width && globalY < height) {
        pixelType window[numberOfElements];
        for (int colourChannel = 0; colourChannel < 3; ++colourChannel) {
            int counter = 0;
            for (int windowY = -windowRadius; windowY <= windowRadius; ++windowY) {
                for (int windowX = -windowRadius; windowX <= windowRadius; ++windowX) {
                    window[counter] = sharedMemory[localY + windowY][localX + windowX][colourChannel];
                    ++counter;
                }
            }
            bubbleSort<pixelType>(window, numberOfElements);
            outputImage[(globalY * width + globalX) * 3 + colourChannel] = window[numberOfElements / 2];
        }
    }
}

int reduceCUB(pixelType* inputData, int numberOfElements, cudaStream_t stream) {
    void* temporaryMemory = NULL;
    size_t temporaryBytes = 0;
    pixelType* reduceResult = NULL;
    pixelType hostResult = 0;
    cudaMalloc((void**)&reduceResult, sizeof(pixelType));
    cub::DeviceReduce::Max(temporaryMemory, temporaryBytes, inputData, reduceResult, numberOfElements, stream);
    cudaMalloc(&temporaryMemory, temporaryBytes);
    cub::DeviceReduce::Max(temporaryMemory, temporaryBytes, inputData, reduceResult, numberOfElements, stream);
    cudaMemcpyAsync(&hostResult, reduceResult, sizeof(pixelType), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    cudaFree(temporaryMemory);
    cudaFree(reduceResult);
    return (int)hostResult;
}

torch::Tensor medianBlur(torch::Tensor inputTensor, int ksize, bool debug_info = false) {
    TORCH_CHECK(inputTensor.device().type() == torch::kCUDA);
    TORCH_CHECK(inputTensor.dtype() == torch::kByte || inputTensor.dtype() == torch::kUInt8);
    TORCH_CHECK(inputTensor.dim() == 3 && inputTensor.size(2) == 3);
    inputTensor = inputTensor.contiguous();
    int height = inputTensor.size(0);
    int width = inputTensor.size(1);
    int sumOfElements = width * height * 3;
    auto outputTensor = torch::empty_like(inputTensor);
    pixelType* inputData = inputTensor.data_ptr<pixelType>();
    pixelType* outputData = outputTensor.data_ptr<pixelType>();

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 dimBlock(blockSize, blockSize);
    dim3 dimGrid((width + dimBlock.x - 1) / dimBlock.x, (height + dimBlock.y - 1) / dimBlock.y);

    switch (ksize) {
        case 3:
            medianBlurKernel<1><<<dimGrid, dimBlock, 0, stream>>>(inputData, outputData, width, height);
            break;
        case 5:
            medianBlurKernel<2><<<dimGrid, dimBlock, 0, stream>>>(inputData, outputData, width, height);
            break;
        case 7:
            medianBlurKernel<3><<<dimGrid, dimBlock, 0, stream>>>(inputData, outputData, width, height);
            break;
        default:
            TORCH_CHECK(false, "Unsupported kernel size. Use 3, 5, or 7.");
    }
    
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (debug_info) {
        thrust::device_ptr<pixelType> inPtr(inputData);
        thrust::device_ptr<pixelType> outPtr(outputData);
        unsigned long long int diffSum = thrust::transform_reduce(
            thrust::cuda::par.on(stream),
            thrust::make_zip_iterator(thrust::make_tuple(inPtr, outPtr)),
            thrust::make_zip_iterator(thrust::make_tuple(inPtr + sumOfElements, outPtr + sumOfElements)),
            pixelDiff(),
            0ULL,
            thrust::plus<unsigned long long int>()
        );
        int maxPixelCUB = reduceCUB(outputData, sumOfElements, stream);
        thrust::device_ptr<pixelType> maxIter = thrust::max_element(thrust::cuda::par.on(stream), outPtr, outPtr + sumOfElements);
        int maxPixelThrust = (int)*maxIter;
        std::cout << "SAD Score: " << diffSum << std::endl;
        std::cout << "Max Value CUB: " << maxPixelCUB << " | Thrust: " << maxPixelThrust << std::endl;
    }
    return outputTensor;
}