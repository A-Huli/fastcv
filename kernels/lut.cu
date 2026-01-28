#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <thrust/device_vector.h>
#include <thrust/tabulate.h>
#include <thrust/transform.h>
#include <thrust/execution_policy.h>
#include <thrust/device_ptr.h>

#include <iostream>
#include <cstring>
#include <algorithm>

//NVTX macro
#define NVTX_PUSH(name) nvtxRangePushA(name)
#define NVTX_POP()      nvtxRangePop()

//Kernel Lut
__global__ void lut(unsigned char* in, unsigned char* out, int n, unsigned char* lut)
{
    __shared__ unsigned char sharedLut[256];

    for (int i = threadIdx.x; i < 256; i += blockDim.x)
        sharedLut[i] = lut[i];

    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < n)
        out[idx] = sharedLut[in[idx]];
}

//loading an image
cv::Mat load(std::string& path, int width, int height)
{
    if (!path.empty()) {
        cv::Mat img = cv::imread(path, cv::IMREAD_UNCHANGED);

        if (img.depth() != CV_8U)
            img.convertTo(img, CV_8U);

        if (img.channels() == 4)
            cv::cvtColor(img, img, cv::COLOR_BGRA2BGR);

        if (img.channels() != 1 && img.channels() != 3)
            cv::cvtColor(img, img, cv::COLOR_BGR2GRAY);

        return img;
    }

    cv::Mat img(height, width, CV_8UC3);
    cv::randu(img, 0, 256);
    return img;
}

int main(int argc, char** argv)
{
    std::string path = (argc > 1) ? argv[1] : "";

    cv::Mat input = load(path, 960, 540); // w przypadku braku obrazu wielkosc wyswietlanego obrazu

	int nbytes = (int)(input.total() * input.elemSize()); // rozmiar obrazu w bajtach

    //Cpu LUT
    cv::Mat lut_cpu(1, 256, CV_8U);
    for (int i = 0; i < 256; i++)
        lut_cpu.at<unsigned char>(i) = (unsigned char)(255 - i);

    cv::Mat out_cpu;
    cv::TickMeter tm;
    tm.start();
    cv::LUT(input, lut_cpu, out_cpu);
    tm.stop();

    std::cout << "CPU cv::LUT time: " << tm.getTimeMilli() << " ms\n"; // wypisanie czasu luta na cpu

    // Stream and pinned memory
    cudaStream_t stream;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

    unsigned char* h_in, * h_outK, * h_outT;
    cudaMallocHost(&h_in, nbytes);
    cudaMallocHost(&h_outK, nbytes);
    cudaMallocHost(&h_outT, nbytes);

    std::memcpy(h_in, input.data, nbytes);

    unsigned char* d_in, * d_outK, * d_outT;
    cudaMalloc(&d_in, nbytes);
    cudaMalloc(&d_outK, nbytes);
    cudaMalloc(&d_outT, nbytes);

    //GPU time
    cudaEvent_t evStart, evStop;
    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);
    cudaEvent_t evStart2, evStop2;
    cudaEventCreate(&evStart2);
    cudaEventCreate(&evStop2);
    float t1 = 0.0f;
    float t2 = 0.0f;

	//LUT Thrust
    thrust::device_vector<unsigned char> d_lut(256);
    NVTX_PUSH("LUT Thrust");
    NVTX_PUSH("H2D");
    cudaMemcpyAsync(d_in, h_in, nbytes, cudaMemcpyHostToDevice, stream);
    NVTX_POP();
    NVTX_PUSH("Create LUT");
    auto pol = thrust::cuda::par.on(stream);
    thrust::tabulate(pol, d_lut.begin(), d_lut.end(),
        [] __host__ __device__(int i) {
        unsigned char x = (unsigned char)i;
        return (unsigned char)(255 - x);
    });
    NVTX_POP();

    unsigned char* d_lut_ptr = thrust::raw_pointer_cast(d_lut.data());

	//Gpu Thrust LUT and timing
    NVTX_PUSH("thrust transform");
    cudaEventRecord(evStart, stream);

    thrust::transform(pol, thrust::device_pointer_cast(d_in), thrust::device_pointer_cast(d_in) + nbytes, thrust::device_pointer_cast(d_outT),
        [d_lut_ptr] __host__ __device__(unsigned char x) {
        return d_lut_ptr[x];
    }
    );

    cudaEventRecord(evStop, stream);
    NVTX_POP();
    NVTX_POP();

    //LUT Kernel 
    int block = 256;
    int grid = (nbytes + block - 1) / block;

    NVTX_PUSH("LUT Kernel");
    cudaEventRecord(evStart2, stream);

    lut <<< grid, block, 0, stream >>> (d_in, d_outK, nbytes, d_lut_ptr);

    cudaEventRecord(evStop2, stream);
    NVTX_POP();

    // D2H copy
    cudaMemcpyAsync(h_outK, d_outK, nbytes, cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_outT, d_outT, nbytes, cudaMemcpyDeviceToHost, stream);

    cudaStreamSynchronize(stream);
    cudaDeviceSynchronize();
    cudaEventElapsedTime(&t1, evStart, evStop);
    std::cout << "LUT Thrust time: " << t1 << " ms\n";
    cudaEventElapsedTime(&t2, evStart2, evStop2);
    std::cout << "LUT Kernel time: " << t2 << " ms\n";

	//Wizualizacja wynikow
    cv::imshow("input", input);
    cv::imshow("cpu", out_cpu);
    cv::imshow("gpu kernel", cv::Mat(input.rows, input.cols, input.type(), h_outK));
    cv::imshow("gpu thrust", cv::Mat(input.rows, input.cols, input.type(), h_outT));
    cv::waitKey(0);

    // cleanup
    cudaEventDestroy(evStart);
    cudaEventDestroy(evStop);
    cudaFree(d_in);
    cudaFree(d_outK);
    cudaFree(d_outT);
    cudaFreeHost(h_in);
    cudaFreeHost(h_outK);
    cudaFreeHost(h_outT);
    cudaStreamDestroy(stream);

    return 0;
}
