#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

#include "finance/types.hpp"
#include "kernel_config.cuh"

namespace finance::lab05 {

/// RAII wrapper for a device array of FP64 values.
class DeviceMatrix {
 public:
  explicit DeviceMatrix(std::size_t count) : count_(count) {
    if (count_ > 0) {
      LAB05_CUDA_CHECK(
          cudaMalloc(reinterpret_cast<void**>(&data_), count_ * sizeof(Real)));
    }
  }

  ~DeviceMatrix() {
    if (data_ != nullptr) {
      cudaFree(data_);
      data_ = nullptr;
    }
  }

  DeviceMatrix(const DeviceMatrix&) = delete;
  DeviceMatrix& operator=(const DeviceMatrix&) = delete;

  void upload(const std::vector<Real>& host, cudaStream_t stream = nullptr) {
    if (count_ > 0) {
      LAB05_CUDA_CHECK(cudaMemcpyAsync(data_, host.data(),
                                       count_ * sizeof(Real),
                                       cudaMemcpyHostToDevice, stream));
    }
  }

  void download(std::vector<Real>& host, cudaStream_t stream = nullptr) const {
    if (count_ > 0) {
      LAB05_CUDA_CHECK(cudaMemcpyAsync(host.data(), data_,
                                       count_ * sizeof(Real),
                                       cudaMemcpyDeviceToHost, stream));
    }
  }

  Real* data() noexcept { return data_; }
  const Real* data() const noexcept { return data_; }

 private:
  Real* data_ = nullptr;
  std::size_t count_ = 0;
};

inline void validate_device_dimensions(std::size_t rows, std::size_t cols,
                                       std::size_t inner) {
  constexpr std::size_t kMax = 2147483647;
  if (rows > kMax || cols > kMax || inner > kMax) {
    throw FinanceError(ErrorCode::invalid_argument,
                       "matrix dimensions exceed the CUDA int limit");
  }
}

}  // namespace finance::lab05
