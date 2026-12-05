#pragma once

#include <cstddef>

#include "finance/types.hpp"

namespace finance::lab02 {

/// out[i] = a[i] + b[i] on the CPU (scalar FP64 reference).
void vector_add_cpu(const Real* a, const Real* b, Real* out, std::size_t n);

/// out[i] = a[i] + b[i] on the GPU. Throws FinanceError when no device is
/// usable or a CUDA call fails.
void vector_add_gpu(const Real* a, const Real* b, Real* out, std::size_t n);

bool cuda_available();

Real max_abs_error(const Real* a, const Real* b, std::size_t n);

}  // namespace finance::lab02
