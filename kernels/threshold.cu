#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/extrema.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/transform.h>
#include <torch/extension.h>

#include <cub/cub.cuh>

#include "threshold.cuh"

using HistData  = uint32_t;
using InputData = uint8_t;
using thrust::device_ptr;
using thrust::device_vector;

__global__ void variance_kernel(const HistData *counts, const HistData *weights, double *variances, int num_levels) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_levels) return;

  HistData totalCount = counts[num_levels - 1];
  HistData totalSum   = weights[num_levels - 1];

  HistData backgroundCount = counts[idx];
  if (backgroundCount == 0 || backgroundCount == totalCount) {
    variances[idx] = 0.0f;
    return;
  }
  HistData foregroundCount = totalCount - backgroundCount;
  HistData backgroundSum   = weights[idx];
  HistData foregroundSum   = totalSum - backgroundSum;
  double   backgroundMean  = static_cast<double>(backgroundSum) / backgroundCount;
  double   foregroundMean  = static_cast<double>(foregroundSum) / foregroundCount;
  double   meanDiff        = backgroundMean - foregroundMean;

  variances[idx] = static_cast<double>(backgroundCount) * static_cast<double>(foregroundCount) * meanDiff * meanDiff;
}

device_vector<HistData> get_histogram(
    const InputData *d_samples, size_t num_samples, int num_levels, double lower_level, double upper_level) {
  nvtx3::scoped_range     r("histogram");
  device_vector<HistData> d_histogram(num_levels);
  void                   *d_temp_storage     = nullptr;
  size_t                  temp_storage_bytes = 0;

  cub::DeviceHistogram::HistogramEven(d_temp_storage,
                                      temp_storage_bytes,
                                      d_samples,
                                      d_histogram.data().get(),
                                      num_levels + 1,
                                      lower_level,
                                      upper_level,
                                      num_samples);

  cudaMalloc(&d_temp_storage, temp_storage_bytes);

  cub::DeviceHistogram::HistogramEven(d_temp_storage,
                                      temp_storage_bytes,
                                      d_samples,
                                      d_histogram.data().get(),
                                      num_levels + 1,
                                      lower_level,
                                      upper_level,
                                      num_samples);

  cudaFree(d_temp_storage);

  return d_histogram;
}

std::tuple<double, torch::Tensor> threshold(torch::Tensor src_img,
                                            double        threshold,
                                            double        maxValue,
                                            thresholds    thresholdType) {
  nvtx3::scoped_range r("thresholding");
  torch::Tensor       dst_img    = torch::empty_like(src_img);
  const int           num_levels = 256;
  InputData          *src_ptr    = static_cast<InputData *>(src_img.data_ptr());
  InputData          *dst_ptr    = static_cast<InputData *>(dst_img.data_ptr());

  if (thresholdType & thresholds::OTSU) {
    nvtx3::scoped_range r_o("otsu");
    auto                d_histogram     = get_histogram(src_ptr, src_img.numel(), num_levels, 0, num_levels);
    auto                d_histogram_ptr = d_histogram.data().get();
    nvtx3::scoped_range r1("weights_transform");

    device_vector<HistData> d_weights(num_levels);
    auto                    counting_iter = thrust::make_counting_iterator(0);

    thrust::transform(thrust::device,
                      counting_iter,
                      counting_iter + num_levels,
                      d_weights.begin(),
                      [d_histogram_ptr] __device__(int idx) { return idx * d_histogram_ptr[idx]; });

    thrust::inclusive_scan(thrust::device, d_weights.begin(), d_weights.end(), d_weights.begin());
    thrust::inclusive_scan(thrust::device, d_histogram.begin(), d_histogram.end(), d_histogram.begin());
    nvtxRangePop();

    nvtx3::scoped_range r2("variance_kernel");
    int block_size = num_levels;
    int grid_size  = (num_levels + block_size - 1) / block_size;

    device_vector<double> d_variance(num_levels);
    variance_kernel<<<grid_size, block_size>>>(
        d_histogram.data().get(), d_weights.data().get(), d_variance.data().get(), num_levels);

    nvtxRangePop();
    auto threshold_it = thrust::max_element(thrust::device, d_variance.begin(), d_variance.end());
    threshold         = threshold_it - d_variance.begin();
    nvtxRangePop();

  }

  if (thresholdType & thresholds::BINARY) {
    nvtx3::scoped_range r_b("binary");
    thrust::transform(
        thrust::device, src_ptr, src_ptr + src_img.numel(), dst_ptr, [threshold, maxValue] __device__(InputData pixel) {
          return (pixel > threshold) ? maxValue : 0;
        });
    nvtxRangePop();
  }
  if (thresholdType & thresholds::BINARY_INV) {
    nvtx3::scoped_range r_bi("binary_inv");
    thrust::transform(
        thrust::device, src_ptr, src_ptr + src_img.numel(), dst_ptr, [threshold, maxValue] __device__(InputData pixel) {
          return (pixel > threshold) ? 0 : maxValue;
        });
    nvtxRangePop();
  }
  return std::make_tuple(threshold, dst_img);
}
