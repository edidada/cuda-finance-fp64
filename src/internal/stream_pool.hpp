#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

#include "internal/cuda_check.hpp"

namespace finance::detail {

/// Fixed-size pool of non-blocking CUDA streams.
class StreamPool {
 public:
  explicit StreamPool(int count = 4) : streams_(static_cast<std::size_t>(count), nullptr) {
    for (auto& stream : streams_) {
      FINANCE_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
  }

  ~StreamPool() {
    for (auto& stream : streams_) {
      if (stream != nullptr) {
        cudaStreamDestroy(stream);
        stream = nullptr;
      }
    }
  }

  StreamPool(const StreamPool&) = delete;
  StreamPool& operator=(const StreamPool&) = delete;

  cudaStream_t get(std::size_t index) const { return streams_.at(index); }
  int size() const noexcept { return static_cast<int>(streams_.size()); }

  /// Blocks until every pooled stream finished.
  void synchronize() const {
    for (const auto stream : streams_) {
      FINANCE_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
  }

 private:
  std::vector<cudaStream_t> streams_;
};

/// Round-robin stream selection helper.
class StreamRing {
 public:
  explicit StreamRing(const StreamPool& pool) : pool_(pool) {}

  cudaStream_t next() {
    const cudaStream_t stream = pool_.get(cursor_);
    cursor_ = (cursor_ + 1) % static_cast<std::size_t>(pool_.size());
    return stream;
  }

 private:
  const StreamPool& pool_;
  std::size_t cursor_ = 0;
};

}  // namespace finance::detail
