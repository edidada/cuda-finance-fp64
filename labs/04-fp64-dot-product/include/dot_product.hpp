#pragma once

#include <cstddef>

#include "finance/types.hpp"

namespace finance::lab04 {

Real dot_cpu(const Real* a, const Real* b, std::size_t n);

/// Warp shuffle reduction, one atomicAdd per block.
Real dot_gpu_warp(const Real* a, const Real* b, std::size_t n);

/// cuBLAS cublasDdot baseline.
Real dot_cublas(const Real* a, const Real* b, std::size_t n);

bool cuda_available();

}  // namespace finance::lab04
