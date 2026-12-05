#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <sstream>
#include <string>

#include "finance/error.hpp"

namespace finance::lab02 {

constexpr int kBlockSize = 256;

inline int grid_size(std::size_t n) {
  const std::size_t blocks = (n + kBlockSize - 1) / kBlockSize;
  return static_cast<int>(blocks > 65535 ? 65535 : blocks);
}

inline void check_cuda(cudaError_t status, const char* expression,
                       const char* file, int line) {
  if (status == cudaSuccess) {
    return;
  }
  std::ostringstream message;
  message << "CUDA call failed: " << expression << " -> "
          << cudaGetErrorString(status) << " (" << file << ':' << line << ')';
  cudaGetLastError();
  throw FinanceError(ErrorCode::cuda_error, message.str());
}

}  // namespace finance::lab02

#define LAB02_CUDA_CHECK(expression) \
  ::finance::lab02::check_cuda((expression), #expression, __FILE__, __LINE__)
