#include <torch/extension.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cuda_runtime_api.h>
#include <thrust/for_each.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>
#include <thrust/extrema.h>
#include <thrust/pair.h>
#include <thrust/device_ptr.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>
#include <thrust/device_vector.h>
#include "nvtx3.hpp"

using namespace std;

__global__
void updateCentroidsKernel(float* sum, int* counter, float* centroid, int k, int dataDim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < k) {
        int count = counter[i];
        if (count > 0) {
            for (int j = 0; j < dataDim; j++) {
                centroid[i * dataDim + j] = sum[i * dataDim + j] / static_cast<float>(count);
            }
        }
    }
}

__global__
void calculateRetval(float* pixels, int* labels, float* centroids, float* distances, int n, int dataDim) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (size_t i = index; i < n; i += stride) {
        float distance = 0.0f;
        int centroidIdx = labels[i];

        for (int j = 0; j < dataDim; j++) {
            float difference = pixels[i * dataDim + j] - centroids[centroidIdx * dataDim + j];
            distance += difference * difference;
        }
        distances[i] = sqrtf(distance);
    }
}

__global__
void euclideaDistance(int pixelAmount, int centroidAmount, int dataDim, int* label, float* pixels, float* centroids)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (size_t i = index; i < pixelAmount; i += stride)
    {
        float minDistance = 1e30f;
        int bestCentroid{ -1 };

        int pixel = i * dataDim;

        for (size_t j = 0; j < centroidAmount; j++)
        {
            float tempDistance{ 0.0f };
            for (size_t k = 0; k < dataDim; k++)
            {
                tempDistance += (pixels[pixel + k] - centroids[j * dataDim + k]) * (pixels[pixel + k] - centroids[j * dataDim + k]);
            }
            if (tempDistance <= minDistance)
            {
                bestCentroid = j;
                minDistance = tempDistance;
            }
        }
        label[i] = bestCentroid;
    }
}

__global__
void controidsUpdate(float* sum, int* counter, float* pixel, int* label, int n, int dataDim, int k) {
   extern __shared__ float shrmem[];

   float* shrsum = shrmem;

   int* shrcounter = (int*)&shrmem[k*dataDim];

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int thrIdx = threadIdx.x;

    for (int i = thrIdx; i < k * dataDim; i += blockDim.x) {
        shrsum[i] = 0.0f;
    }
    for (int i = thrIdx; i < k; i += blockDim.x) {
        shrcounter[i] = 0;
    }

    __syncthreads();

    for (size_t i = index; i < n; i += stride) {
        int idx = i * dataDim;
        int lbl = label[i];

        for (size_t j = 0; j < dataDim; j++) {
            atomicAdd(&shrsum[lbl*dataDim + j], pixel[idx + j]);
        }
        atomicAdd(&shrcounter[lbl],1);
    }

    __syncthreads();

    for (int i = thrIdx; i < k * dataDim; i += blockDim.x) {
        atomicAdd(&sum[i], shrsum[i]);
    }

    for (int i = thrIdx; i < k; i += blockDim.x) {
        atomicAdd(&counter[i], shrcounter[i]);
    }
}

std::vector<torch::Tensor> kmeans(torch::Tensor img, int k, int nIterations) {

    img = img.contiguous();

    auto data = img.reshape({-1, img.size(-1)}).contiguous();

    int pixelsAmount = data.size(0);
    int dataDim = data.size(1);
    int centroidsAmount = k;

    float* pixels = data.data_ptr<float>();

    auto labelsTensor = torch::empty({pixelsAmount}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    int* lbl = labelsTensor.data_ptr<int>();

    auto centroidsTensor = torch::rand({centroidsAmount, dataDim}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));

    float* cnt = centroidsTensor.data_ptr<float>();

    auto sumTensor = torch::zeros({centroidsAmount, dataDim}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    float* sum = sumTensor.data_ptr<float>();

    auto counterTensor = torch::zeros({centroidsAmount}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    int* counter = counterTensor.data_ptr<int>();

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int blockSize = 256;
    const int numBlocks = (pixelsAmount + blockSize - 1) / blockSize;

    size_t sharedBytes = (centroidsAmount * dataDim * sizeof(float)) + (centroidsAmount * sizeof(int));
    int blocksNum = (centroidsAmount + blockSize - 1) / blockSize;

    for (size_t _ = 0; _ < nIterations; _++)
    {
        euclideaDistance<<<numBlocks, blockSize, 0, stream>>>(pixelsAmount, centroidsAmount, dataDim, lbl, pixels, cnt);

        sumTensor.zero_();
        counterTensor.zero_();

        controidsUpdate<<<numBlocks, blockSize, sharedBytes, stream>>>(sum, counter, pixels, lbl, pixelsAmount, dataDim, centroidsAmount);

        updateCentroidsKernel<<<blocksNum, blockSize, 0, stream>>>(sum, counter, cnt, centroidsAmount, dataDim);
    }

    cudaStreamSynchronize(stream);

    auto retvalTensor = torch::empty({pixelsAmount}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    float* retvalPointer = retvalTensor.data_ptr<float>();

    calculateRetval<<<numBlocks, blockSize, 0, stream>>>(pixels, lbl, cnt, retvalPointer, pixelsAmount, dataDim);

    auto fancyIterator = thrust::make_transform_iterator(retvalPointer, [] __host__ __device__ (float val) { return val * val; });

    float retval = thrust::reduce(thrust::cuda::par.on(stream), fancyIterator, fancyIterator + pixelsAmount, 0.0f);

    return { labelsTensor, centroidsTensor, torch::tensor(retval) };
}