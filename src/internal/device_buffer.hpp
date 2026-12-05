#pragma once

#include <cstddef>
#include <utility>

#include "internal/cuda_check.hpp"

namespace finance::detail {

/// Owning device allocation. Movable, non-copyable.
template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;

  explicit DeviceBuffer(std::size_t count) { allocate(count); }

  ~DeviceBuffer() { release(); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(other.data_), size_(other.size_) {
    other.data_ = nullptr;
    other.size_ = 0;
  }

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      release();
      data_ = other.data_;
      size_ = other.size_;
      other.data_ = nullptr;
      other.size_ = 0;
    }
    return *this;
  }

  void allocate(std::size_t count) {
    release();
    if (count == 0) {
      return;
    }
    FINANCE_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&data_),
                                  count * sizeof(T)));
    size_ = count;
  }

  void release() noexcept {
    if (data_ != nullptr) {
      cudaFree(data_);
      data_ = nullptr;
      size_ = 0;
    }
  }

  T* data() noexcept { return data_; }
  const T* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0; }

  void copy_from_host(const T* source, std::size_t count,
                      cudaStream_t stream = nullptr) {
    FINANCE_CUDA_CHECK(cudaMemcpyAsync(data_, source, count * sizeof(T),
                                       cudaMemcpyHostToDevice, stream));
  }

  void copy_to_host(T* destination, std::size_t count,
                    cudaStream_t stream = nullptr) const {
    FINANCE_CUDA_CHECK(cudaMemcpyAsync(destination, data_, count * sizeof(T),
                                       cudaMemcpyDeviceToHost, stream));
  }

 private:
  T* data_ = nullptr;
  std::size_t size_ = 0;
};

}  // namespace finance::detail
