#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <sstream>
#include <string>

#include "finance/error.hpp"

namespace finance::lab05 {

constexpr int kTile = 16;
constexpr int kRegisterTile = 32;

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

inline dim3 tile_grid(std::size_t rows, std::size_t cols, int tile) {
  return dim3(static_cast<unsigned int>((cols + tile - 1) / tile),
              static_cast<unsigned int>((rows + tile - 1) / tile));
}

}  // namespace finance::lab05

#define LAB05_CUDA_CHECK(expression) \
  ::finance::lab05::check_cuda((expression), #expression, __FILE__, __LINE__)
