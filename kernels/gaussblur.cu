%%writefile wersja4.cu

#include <iostream>
#include <opencv2/opencv.hpp>
#include <chrono>
#include <cmath>
#include <vector>
#include <algorithm>
#include <thrust/device_vector.h>
#include <thrust/transform.h>
#include <thrust/reduce.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/execution_policy.h>
#include <nvtx3/nvToolsExt.h>
#include <cuda_profiler_api.h>
#include <cub/cub.cuh>

struct Gauss_gen{
    thrust::pair<int,float> gauss_pair; //1-center,2-sigma 

    __device__ float operator()(int i){
        int x=i-gauss_pair.first;
        return exp(-(x*x)/(2.0f*gauss_pair.second*gauss_pair.second));
    }
};

struct Gauss_gen_norm{
    thrust::pair<int,float> gauss_pair; //1-center,2-sigma 
    float sum;

    __device__ float operator()(int i){
        int x=i-gauss_pair.first;
        float gauss=exp(-(x*x)/(2.0f*gauss_pair.second*gauss_pair.second));
        return gauss/sum;
    }
};

__global__ void Horizontal(uchar3* in, uchar3* out, float* kernel, int width, int height, int ksize) {
    extern __shared__ uchar3 tile[];
    int half = ksize/2;
    float sumR= 0, sumG=0, sumB=0;

    int tile_w= blockDim.x + 2* half; 
    int idx= threadIdx.y *tile_w + threadIdx.x+half;

    int x= blockIdx.x* blockDim.x+ threadIdx.x;
    int y= blockIdx.y* blockDim.y+ threadIdx.y;

    if (x<width && y<height) //zabezpieczenie
        tile[idx]= in[y*width+x];
    else
        tile[idx]= make_uchar3(0,0,0);

    if(threadIdx.x<half){ //po lewej od środkowego piksela
        int px= x-half;
        if (px<0) px=0;
        tile[threadIdx.y*tile_w +threadIdx.x]= in[y*width+px];
    }

    if(threadIdx.x>=blockDim.x - half){ // po prawej od środkwoego piksela
        int px= x+half;
        if(px>=width) px=width-1;
        tile[threadIdx.y*tile_w +threadIdx.x + 2*half] = in[y*width+px];
    }
    __syncthreads();
    if (x<width && y<height) {
    for(int i=0; i<ksize;i++){

        uchar3 pixel= tile[idx +(i-half)];
        sumR= sumR+pixel.z*kernel[i];
        sumG= sumG+ pixel.y*kernel[i];
        sumB = sumB+pixel.x*kernel[i];
    }
    out[y*width+x] = make_uchar3(sumB,sumG,sumR);
    }

}
__global__ void Vertical(uchar3* in, uchar3* out, float* kernel, int width, int height, int ksize) {
    extern __shared__ uchar3 tile[];
    int half = ksize/2;
    float sumR= 0, sumG=0, sumB=0;

    int tile_h= blockDim.y + 2*half;
    int idx= (threadIdx.y+ half)*blockDim.x +threadIdx.x;

    int x= blockIdx.x* blockDim.x+ threadIdx.x;
    int y= blockIdx.y* blockDim.y+ threadIdx.y;

    if (x<width && y<height){ //zabezpieczenie
        tile[idx]= in[y*width+x];}
    else {
        tile[idx] = make_uchar3(0,0,0);}

    if (threadIdx.y<half) {// na górze od środkowego
        int py= y-half;
        if (py<0) py=0;
        tile[threadIdx.y* blockDim.x+ threadIdx.x]= in[py* width+ x];
    }

    if (threadIdx.y >=blockDim.y -half){ //na dole od środka
        int py= y+half;
        if(py>=height) py=height-1;
        tile[(threadIdx.y + 2*half)*blockDim.x + threadIdx.x]= in[py*width+x];
    }

    __syncthreads();
    
    if (x<width && y<height) {
    for(int i=0; i<ksize;i++){

        uchar3 pixel= tile[idx +(i-half)*blockDim.x];
        sumR= sumR+pixel.z*kernel[i];
        sumG= sumG+ pixel.y*kernel[i];
        sumB = sumB+pixel.x*kernel[i];
    }
    out[y*width+x] = make_uchar3(sumB,sumG,sumR);
    }
}

int GaussianBlurFastCV(cv::Mat& source,cv::Mat& final, cv::Size size, float sigma){
    int height= source.rows;
    int width= source.cols;
    int center_h=size.width/2;
    int center_v=size.height/2;

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    nvtxRangePush("Tworzenie Kernela");
    thrust::device_vector<float> d_kernel_h(size.width);

    thrust::counting_iterator<int> count(0);
    auto gauss_vec_h=thrust::make_transform_iterator(count,Gauss_gen{thrust::make_pair(center_h,sigma)});//generuje wektor z wartosciami gaussa
    float sum_h=thrust::reduce(thrust::device,gauss_vec_h,gauss_vec_h+size.width);//suma wektora

    thrust::transform(thrust::device,count,count+size.width,d_kernel_h.begin(),Gauss_gen_norm{thrust::make_pair(center_h,sigma),sum_h});
    float* d_kernel_horizontal=thrust::raw_pointer_cast(d_kernel_h.data());

    thrust::device_vector<float> d_kernel_v(size.height);

    auto gauss_vec_v=thrust::make_transform_iterator(count,Gauss_gen{thrust::make_pair(center_v,sigma)});//generuje wektor z wartosciami gaussa
    float sum_v=thrust::reduce(thrust::device,gauss_vec_v,gauss_vec_v+size.height);//suma wektora

    thrust::transform(thrust::device,count,count+size.height,d_kernel_v.begin(),Gauss_gen_norm{thrust::make_pair(center_v,sigma),sum_v});
    float* d_kernel_vertical=thrust::raw_pointer_cast(d_kernel_v.data());
    nvtxRangePop();

    uchar3 *d_input, *d_temp, *d_output;

    size_t imgSize= width* height* sizeof(uchar3);

//nie zmieniać
    nvtxRangePush("Alokacja");
    cudaError_t err = cudaMalloc(&d_input, imgSize);
    if (err!= cudaSuccess){
        printf("cudaMalloc d_input failed: %s\n", cudaGetErrorString(err));
        return 1;
    }
    err = cudaMalloc(&d_temp, imgSize);
    if (err!= cudaSuccess){
        printf("cudaMalloc d_temp failed: %s\n", cudaGetErrorString(err));
        return 1;
    }
    err =cudaMalloc(&d_output, imgSize);
    if (err!= cudaSuccess){
        printf("cudaMalloc d_output failed: %s\n", cudaGetErrorString(err));
        return 1;
    }
    nvtxRangePop();
    nvtxRangePush("H2D");
    err = cudaMemcpyAsync(d_input, source.ptr(), imgSize, cudaMemcpyHostToDevice, stream);
    if (err!= cudaSuccess){
        printf("cudaMempcpy H2D d_input failed: %s\n", cudaGetErrorString(err));
        return 1;
    }
    nvtxRangePop();
    cudaGetLastError(); // Clear any previous errors - czysci spis bledow

    dim3 block(16,16);
    dim3 grid((width+ block.x-1)/ block.x, (height+ block.y-1)/ block.y);

    //przygotowanie pod shared memory
    int half_hor= size.width/2;
    int tile_hor=block.x+2*half_hor ;
    size_t sharedHor= tile_hor*block.y*sizeof(uchar3);

    int half_ver = size.height/2;
    int tile_ver= block.y+2*half_ver;
    size_t sharedVer= tile_ver*block.x*sizeof(uchar3);

    nvtxRangePush("Konwolucja_H");
    Horizontal<<<grid, block, sharedHor, stream>>>(d_input, d_temp, d_kernel_horizontal, width, height, size.width);
    err = cudaGetLastError();
    if (err != cudaSuccess) { // Error horizontal kernela
        printf("Kernel Horizontal launch error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    nvtxRangePop();
    nvtxRangePush("Konwolucja_W");
    Vertical<<<grid, block, sharedVer, stream>>>(d_temp, d_output, d_kernel_vertical, width, height, size.height);
    err = cudaGetLastError(); //Error vertical kernela
    if (err != cudaSuccess) {
        printf("Kernel Vertical error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    nvtxRangePop();
    
    nvtxRangePush("Synchronizacja");
    //Wait for kernel to complete - Sprawdzenie czy kernele się wykonały
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        printf("Kernel execution error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    nvtxRangePop();
    nvtxRangePush("D2H");
    final.create(source.size(), source.type());
    err = cudaMemcpyAsync(final.ptr(), d_output, imgSize, cudaMemcpyDeviceToHost, stream);
        if (err!= cudaSuccess){
        printf("cudaMempcy D2H final failed: %s\n", cudaGetErrorString(err));
        return 1;
    }
    nvtxRangePop();
    nvtxRangePush("Synchronizacja_Strumieni");
    cudaStreamSynchronize(stream);
    nvtxRangePop();
    nvtxRangePush("Czyszczenie");

    //Cleanup
    cudaStreamDestroy(stream);
    cudaFree(d_input);
    cudaFree(d_temp);
    cudaFree(d_output);
    nvtxRangePop();

    return 0;
//
}


int main()
{
  cudaProfilerStop();
  // Obliczanie czasu przetwarzania obrazu dla CPU (opencv)
  cv::Mat zdj = cv::imread("test.jpg");
  cv::Mat zdj_opencv;
  cv::Mat zdj_fastcv;

  GaussianBlurFastCV(zdj, zdj_fastcv,cv::Size(7,7),10);
  auto start = std::chrono::high_resolution_clock::now();
  cv::GaussianBlur(zdj, zdj_opencv, cv::Size(33,33), 10);
  auto end = std::chrono::high_resolution_clock::now();

  std::chrono::duration<double> diffOpen = end - start;
  std::cout<<"Czas wykonania OpenCV: " << diffOpen.count() << "s\n";
  cudaProfilerStart();
  auto start2 = std::chrono::high_resolution_clock::now();
  GaussianBlurFastCV(zdj, zdj_fastcv,cv::Size(33,33),10);
  auto end2 = std::chrono::high_resolution_clock::now();

  std::chrono::duration<double> diffFast = end2 - start2;
  std::cout<<"Czas wykonania FastCV: " << diffFast.count() << "s\n";
  cudaProfilerStop();
  cv::imwrite("zdj_opencv.jpg", zdj_opencv);
  cv::imwrite("zdj_fastcv.jpg", zdj_fastcv);

  return 0;
}