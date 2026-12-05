#pragma once

#include <cstddef>

#include "internal/cuda_check.hpp"

namespace finance::detail {

/// Page-locked host buffer used for asynchronous transfers.
template <typename T>
class PinnedBuffer {
 public:
  PinnedBuffer() = default;

  explicit PinnedBuffer(std::size_t count) { allocate(count); }

  ~PinnedBuffer() { release(); }

  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;

  void allocate(std::size_t count) {
    release();
    if (count == 0) {
      return;
    }
    FINANCE_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&data_),
                                      count * sizeof(T)));
    size_ = count;
  }

  void release() noexcept {
    if (data_ != nullptr) {
      cudaFreeHost(data_);
      data_ = nullptr;
      size_ = 0;
    }
  }

  T* data() noexcept { return data_; }
  const T* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }

 private:
  T* data_ = nullptr;
  std::size_t size_ = 0;
};

}  // namespace finance::detail
