#pragma once
#include <torch/extension.h>

enum class thresholds {
  BINARY = 0,
  OTSU = 1,
};

torch::Tensor threshold(torch::Tensor src_img, torch::Tensor dst_img,
                        double threshold, double maxValue,
                        thresholds thresholdType);
