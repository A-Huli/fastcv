#include <iostream>
#include <opencv2/opencv.hpp>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/tabulate.h>
#include <thrust/transform.h>
#include <thrust/execution_policy.h>
#include <cuda/std/mdspan>
#include <nvtx3/nvToolsExt.h>
#include <torch/extension.h>
using namespace std;

struct square
{
  __host__ __device__
  float operator()(float x) const
  {
    return x * x;
  }
};

struct normal
{
  float* d_ptr;
  float* norm;

  normal(float* data, float* norms) : d_ptr(data), norm(norms) {};

  __device__ void operator()(int i)
  {
    d_ptr[i] *= norm[i];
  }
};

int ceil_div(int a, int b) 
{
  return (a + b - 1) / b;
}

template <typename SpanType1, typename SpanType2>
__device__ float squareDiffTemplateMatching(SpanType1 temp, SpanType2 img){
    float sum = 0;

    for(int i = 0; i < temp.extent(0); i++)
    {
        for(int j = 0; j <  temp.extent(1); j++)
        {         
            sum += (temp(i, j) - img(i, j)) * (temp(i, j) - img(i, j));
        }
    }

    return sum;
}

template <typename SpanType1, typename SpanType2>
__device__ float CorrCoeffTemplateMatching(SpanType1 temp, SpanType2 img){
    float multiplication = 0;

    for(int i = 0; i < temp.extent(0); i++)
    {
        for(int j = 0; j <  temp.extent(1); j++)
        {         
            multiplication += temp(i, j) * img(i, j);
        }
    }

    return multiplication;
}

template <typename SpanType1, typename SpanType2>
__global__ void normalize_factors_kernel(SpanType1 temp, SpanType2 original_img, float temp_sum, float* norm_matrix, int res_width)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    float image_sum_of_square = 0;

    for(int i = row; i < temp.extent(0)+row; i++)
    {
        for(int j = col; j < temp.extent(1)+col; j++)
        {
            image_sum_of_square += original_img(i,j)*original_img(i,j);
        }
    }

    norm_matrix[row*res_width + col] = 1/sqrt(image_sum_of_square*temp_sum);
}

void apply_normalization(thrust::device_vector<float>& result, thrust::device_vector<float>& norm_matrix)
{
    void* d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;
    auto operation = normal(thrust::raw_pointer_cast(result.data()), thrust::raw_pointer_cast(norm_matrix.data()));

    cub::DeviceFor::ForEachN(d_temp_storage, temp_storage_bytes, thrust::make_counting_iterator(0), result.size(), operation);

    cudaMalloc(&d_temp_storage, temp_storage_bytes);

    cub::DeviceFor::ForEachN(d_temp_storage, temp_storage_bytes, thrust::make_counting_iterator(0), result.size(), operation);

    cudaFree(d_temp_storage);
}

torch::Tensor templateMatching(torch::Tensor openImgTensor, torch::Tensor openTempTensor, int choose = 0){
    nvtx3::scoped_range r("Template match");
    nvtxRangePushA("Prepare data");
    auto img_c = openImgTensor.contiguous();
    auto temp_c = openTempTensor.contiguous();

    int img_row = img_c.size(0);
    int img_col = img_c.size(1);
    int temp_row = temp_c.size(0);
    int temp_col = temp_c.size(1);
    int res_height = img_c.size(0) - temp_c.size(0) + 1; 
    int res_width = img_c.size(1) - temp_c.size(1) + 1; 
    
    const float* raw_pointer_temp = temp_c.data_ptr<float>();
    const float* raw_pointer_img = img_c.data_ptr<float>();

    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(img_c.device());
    torch::Tensor output = torch::empty({res_height, res_width}, options);
    float* raw_output_ptr = output.data_ptr<float>();

    thrust::device_vector<float> d_result(output.numel());
    thrust::device_ptr<float> template_device_pointer = thrust::device_pointer_cast(temp_c.data_ptr<float>());

    auto matrix = cuda::std::mdspan(raw_pointer_img, img_row, img_col);
    auto temp_span = cuda::std::mdspan(raw_pointer_temp, temp_row, temp_col);
    nvtxRangePushA("Template summation");
    float temp_sum_of_squares = thrust::reduce(thrust::make_transform_iterator(template_device_pointer, square()), thrust::make_transform_iterator(template_device_pointer + temp_c.numel(), square()), 0.0f);
    nvtxRangePop();
    thrust::device_vector<float> norm_matrix(res_width*res_height);
    
    dim3 threadsPerBlock(32, 32); 
    dim3 numBlocks(ceil_div(res_width, threadsPerBlock.x), ceil_div(res_height, threadsPerBlock.y));

    cudaStream_t compute_stream;
    cudaStreamCreate(&compute_stream);
    nvtxRangePop();
    
    switch (choose){
    case 0:
        nvtxRangePushA("SQDIFF");
        thrust::tabulate(thrust::device, d_result.begin(), d_result.end(), [temp_span, matrix, temp_row, temp_col, res_height, res_width, img_row, img_col] __device__(int id) {
            int column = id % res_width;
            int row    = id / res_width;
            
            auto sub = cuda::std::submdspan(matrix, cuda::std::pair{row, temp_row + row}, cuda::std::pair{column,temp_col + column});

            return squareDiffTemplateMatching(temp_span, sub);
        });
        nvtxRangePop();
        break;
    case 1:
        nvtxRangePushA("CCORR");
        thrust::tabulate(thrust::device, d_result.begin(), d_result.end(), [temp_span, matrix, temp_row, temp_col, res_height, res_width, img_row, img_col] __device__(int id) {
            int column = id % res_width;
            int row    = id / res_width;
            
            auto sub = cuda::std::submdspan(matrix, cuda::std::pair{row, temp_row + row}, cuda::std::pair{column,temp_col + column});

            return CorrCoeffTemplateMatching(temp_span, sub);
        });
        nvtxRangePop();
        break;
    case 2:
        nvtxRangePushA("SQDIFF_NORMED");
        thrust::tabulate(thrust::device, d_result.begin(), d_result.end(), [temp_span, matrix, temp_row, temp_col, res_height, res_width, img_row, img_col] __device__(int id) {
            int column = id % res_width;
            int row    = id / res_width;
            
            auto sub = cuda::std::submdspan(matrix, cuda::std::pair{row, temp_row + row}, cuda::std::pair{column,temp_col + column});

            return squareDiffTemplateMatching(temp_span, sub);
        });

        nvtxRangePushA("Normalize kernel");
        normalize_factors_kernel<<<numBlocks, threadsPerBlock, 0, compute_stream>>>(temp_span, matrix, temp_sum_of_squares, thrust::raw_pointer_cast(norm_matrix.data()), res_width);
        nvtxRangePop();   
        nvtxRangePushA("Apply normalize matrix");
        apply_normalization(d_result, norm_matrix);
        nvtxRangePop();   
        nvtxRangePop();
        break;
    case 3:
        nvtxRangePushA("CCORR_NORMED");
        thrust::tabulate(thrust::device, d_result.begin(), d_result.end(), [temp_span, matrix, temp_row, temp_col, res_height, res_width, img_row, img_col] __device__(int id) {
            int column = id % res_width;
            int row    = id / res_width;
            
            auto sub = cuda::std::submdspan(matrix, cuda::std::pair{row, temp_row + row}, cuda::std::pair{column,temp_col + column});

            return CorrCoeffTemplateMatching(temp_span, sub);
        });

        nvtxRangePushA("Normalize kernel");
        normalize_factors_kernel<<<numBlocks, threadsPerBlock, 0, compute_stream>>>(temp_span, matrix, temp_sum_of_squares, thrust::raw_pointer_cast(norm_matrix.data()), res_width);
        nvtxRangePop();   
        nvtxRangePushA("Apply normalize matrix");
        apply_normalization(d_result, norm_matrix);
        nvtxRangePop();   
        nvtxRangePop();        
        break;
    }


    nvtxRangePushA("Copy to output tensor");
    thrust::copy(d_result.begin(), d_result.end(), raw_output_ptr);
    nvtxRangePop();     

    nvtxRangePushA("Stream Destroy");
    cudaStreamDestroy(compute_stream);
    nvtxRangePop();  

    return output;
}