#pragma once
#include <torch/extension.h>

enum class thresholds {
  OTSU       = 1 << 0,
  BINARY     = 1 << 1,
  BINARY_INV = 1 << 2,
};

static std::underlying_type_t<thresholds> operator&(thresholds a, thresholds b) {
  return static_cast<std::underlying_type_t<thresholds>>(a) & static_cast<std::underlying_type_t<thresholds>>(b);
}

std::tuple<double, torch::Tensor> threshold(torch::Tensor src_img,
                                            double        threshold,
                                            double        maxValue,
                                            thresholds    thresholdType);
