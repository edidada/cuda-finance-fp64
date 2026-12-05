#pragma once

#include <cstddef>

#include "finance/types.hpp"

namespace finance::lab03 {

/// Scalar reference reduction.
Real sum_cpu(const Real* values, std::size_t n);

/// Grid-stride reduction using one atomicAdd per block.
Real sum_gpu_atomic(const Real* values, std::size_t n);

/// Warp shuffle reduction (no atomics inside a block).
Real sum_gpu_warp(const Real* values, std::size_t n);

/// CUB DeviceReduce::Sum, the production quality baseline.
Real sum_cub(const Real* values, std::size_t n);

bool cuda_available();

}  // namespace finance::lab03
