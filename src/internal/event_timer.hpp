#pragma once

#include <cuda_runtime.h>

#include "finance/types.hpp"
#include "internal/cuda_check.hpp"

namespace finance::detail {

/// CUDA event based wall clock timer.
class EventTimer {
 public:
  EventTimer() {
    FINANCE_CUDA_CHECK(cudaEventCreate(&start_));
    FINANCE_CUDA_CHECK(cudaEventCreate(&stop_));
  }

  ~EventTimer() {
    if (start_ != nullptr) {
      cudaEventDestroy(start_);
      start_ = nullptr;
    }
    if (stop_ != nullptr) {
      cudaEventDestroy(stop_);
      stop_ = nullptr;
    }
  }

  EventTimer(const EventTimer&) = delete;
  EventTimer& operator=(const EventTimer&) = delete;

  void start(cudaStream_t stream = nullptr) {
    FINANCE_CUDA_CHECK(cudaEventRecord(start_, stream));
  }

  /// Returns the elapsed time in milliseconds between start() and now.
  Real elapsed_ms(cudaStream_t stream = nullptr) {
    FINANCE_CUDA_CHECK(cudaEventRecord(stop_, stream));
    FINANCE_CUDA_CHECK(cudaEventSynchronize(stop_));
    float milliseconds = 0.0F;
    FINANCE_CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start_, stop_));
    return static_cast<Real>(milliseconds);
  }

 private:
  cudaEvent_t start_ = nullptr;
  cudaEvent_t stop_ = nullptr;
};

}  // namespace finance::detail
