#pragma once

#include <cuda_runtime.h>

#include <sstream>
#include <string>

#include "finance/error.hpp"

namespace finance::detail {

inline void check_cuda(cudaError_t status, const char* expression,
                       const char* file, int line) {
  if (status == cudaSuccess) {
    return;
  }
  std::ostringstream message;
  message << "CUDA call failed: " << expression << " -> "
          << cudaGetErrorString(status) << " (" << file << ':' << line << ')';
  // Clear the sticky error so later calls can report their own failure.
  cudaGetLastError();
  throw FinanceError(ErrorCode::cuda_error, message.str());
}

inline const char* cuda_error_name(cudaError_t status) noexcept {
  return cudaGetErrorString(status);
}

}  // namespace finance::detail

#define FINANCE_CUDA_CHECK(expression)                                    \
  ::finance::detail::check_cuda((expression), #expression, __FILE__, __LINE__)
