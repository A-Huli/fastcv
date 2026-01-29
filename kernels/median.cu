#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/copy.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>
#include <thrust/transform.h>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
#include <cub/cub.cuh>
#include <nvtx3/nvToolsExt.h>
#include <iostream>

__global__ void medianShared(const unsigned char* input, unsigned char* output, int width, int height){
    __shared__ unsigned char s_data[18][18];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int s_x = tx+1;
    int s_y = ty+1;

    if (x< width && y< height){
        s_data[s_y][s_x] = input[y * width + x];
    }
    else{
        s_data[s_y][s_x] = 0;
    }
    // top
    if(ty==0){
        if(y>0 && x<width){
            s_data[0][s_x] = input[(y-1) * width + x];
        }
        else{
            s_data[0][s_x] = 0;
        }
    }
    //left
    if(tx==0){
        if(x>0 && y < height){
            s_data[s_y][0] = input[y * width + x - 1];
        }else{
            s_data[s_y][0] = 0;
        }
    }
    //bottom
    if(ty==blockDim.y-1){
        if(y<height-1 && x<width){
            s_data[17][s_x] = input[(y+1)*width+x];
        }else{
            s_data[17][s_x] = 0;
        }
    }
    //right
    if(tx==blockDim.x-1){
        if(x<width-1 && y<height){
            s_data[s_y][17] = input[y*width+x+1];
        }else{
            s_data[s_y][17] = 0;
        }
    }
    //corners
    if(tx==0 && ty ==0){
        if(x>0 && y>0){
            s_data[0][0] = input[(y-1)*width+x-1];
        }else{
            s_data[0][0] = 0;
        }
    }
    if(tx==blockDim.x-1 && ty ==0){
        if(x<width-1 && y>0){
            s_data[0][17] = input[(y-1)*width+x+1];
        }else{
            s_data[0][17] = 0;
        }
    }
    if(tx==0 && ty ==blockDim.y-1){
        if(x>0 && y>0){
            s_data[17][0] = input[(y+1)*width+x-1];
        }else{
            s_data[17][0] = 0;
        }
    }
    if(tx==blockDim.x-1 && ty ==blockDim.y-1){
        if(x>0 && y>0){
            s_data[17][17] = input[(y+1)*width+x+1];
        }else{
            s_data[17][17] = 0;
        }
    }


    __syncthreads();

    //median filter
    if(x<width && y<height){
        int window[9];

        int z = 0;
        for(int i =-1; i<=1;i++){
            for(int j=-1;j<=1;j++){
                window[z] = s_data[s_y+i][s_x+j];
                z +=1;
            }
        }
        
        int temp=0;
        for(int i=0;i<9;i++){
            for(int j=i+1;j<9;j++){
                if(window[i]>window[j]){
                    temp=window[i];
                    window[i]=window[j];
                    window[j]=temp;
                }
            }
        }
        output[y*width+x] = window[4];
    }
}

struct PixelDifference {
    __host__ __device__
    unsigned char operator()(const thrust::tuple<unsigned char, unsigned char>& t) const {
        int val_gpu = thrust::get<0>(t);
        int val_cpu = thrust::get<1>(t);
        return (unsigned char)abs(val_gpu - val_cpu);
    }
};


torch::Tensor median_run(torch::Tensor img){
    TORCH_CHECK(img.device().type() == torch::kCUDA);
    TORCH_CHECK(img.dtype() == torch::kByte);
    img = img.contiguous();

    const auto height = img.size(0);
    const auto width = img.size(1);
    auto output = torch::empty({height, width}, torch::TensorOptions().dtype(torch::kByte).device(img.device()));

    unsigned char* d_input = img.data_ptr<unsigned char>();
    unsigned char* d_output = output.data_ptr<unsigned char>();

    nvtxRangePush("Initialize");
    int block_size = 16;
    dim3 dimBlock(block_size, block_size);
    dim3 dimGrid((width + block_size-1)/block_size, (height+block_size-1)/block_size);
    nvtxRangePop(); 

    nvtxRangePush("GPU Median Filter");
    medianShared<<<dimGrid, dimBlock>>>(d_input, d_output, width, height);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    nvtxRangePop();

    return output;
}


void median_check(torch::Tensor gpu_out, torch::Tensor cpu_ref){
    unsigned char* d_output = gpu_out.data_ptr<unsigned char>();
    unsigned char* d_reference = cpu_ref.data_ptr<unsigned char>();
    
    int width = gpu_out.size(1);
    int height = gpu_out.size(0);
    size_t size = width*height*sizeof(unsigned char);

    nvtxRangePush("Difference Map Calculation");
    thrust::device_vector<unsigned char> d_outputV(d_output, d_output + size);
    thrust::device_vector<unsigned char> d_referenceV(d_reference, d_reference + size);
    thrust::device_vector<unsigned char> d_differenceV(size);

    thrust::transform(
        thrust::device,
        thrust::make_zip_iterator(thrust::make_tuple(d_outputV.begin(), d_referenceV.begin())),
        thrust::make_zip_iterator(thrust::make_tuple(d_outputV.end(), d_referenceV.end())),
        d_differenceV.begin(),
        PixelDifference()
    );
    nvtxRangePop();

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);

    //thrust
    nvtxRangePush("Thrust Reduction");
    cudaEventRecord(start);
    int thrust_error_sum = thrust::reduce(thrust::device, d_differenceV.begin(), d_differenceV.end(), 0, thrust::plus<int>());
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float thrust_time=0;
    cudaEventElapsedTime(&thrust_time, start, stop);
    nvtxRangePop();

    // CUB
    nvtxRangePush("CUB Reduction");
    unsigned char* d_differenceV_ptr = thrust::raw_pointer_cast(d_differenceV.data());
    int diff_size = d_differenceV.size();
    thrust::device_vector<int> d_cub_error_sum(1);
    int* d_output_ptr = thrust::raw_pointer_cast(d_cub_error_sum.data());
    void* d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;
    
    cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, d_differenceV_ptr, d_output_ptr, diff_size);
    cudaMalloc(&d_temp_storage, temp_storage_bytes);

    cudaEventRecord(start);
    cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, d_differenceV_ptr, d_output_ptr, diff_size);
    cudaDeviceSynchronize(); 
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float cub_time=0;
    cudaEventElapsedTime(&cub_time, start, stop);
    nvtxRangePop();

    int sum_cub = d_cub_error_sum[0];
    cudaFree(d_temp_storage);

    std::cout<<"Score thrust: "<<thrust_error_sum<<std::endl;
    std::cout<<"Score CUB: "<<sum_cub<<std::endl;
    std::cout<<"Thrust time: "<<thrust_time <<"ms"<<std::endl;
    std::cout<<"CUB time: "<<cub_time <<"ms"<<std::endl;
}