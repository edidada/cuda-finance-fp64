#include <cub/cub.cuh>

#include <algorithm>
#include <cstddef>

#include "finance/cuda.hpp"
#include "internal/cuda_check.hpp"
#include "internal/device_buffer.hpp"

namespace finance::cuda {
namespace {

constexpr int kBlockSize = 256;

int grid_size(std::size_t n) {
  const std::size_t blocks = (n + kBlockSize - 1) / kBlockSize;
  return static_cast<int>(std::min<std::size_t>(blocks, 65535));
}

__global__ void reduce_kernel(const Real* values, Real* output, std::size_t n) {
  Real local = 0.0;
  const std::size_t stride =
      static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t index =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < n; index += stride) {
    local += values[index];
  }

  // Warp level reduction.
  for (int offset = 16; offset > 0; offset >>= 1) {
    local += __shfl_down_sync(0xffffffffU, local, offset);
  }

  __shared__ Real warp_sums[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    warp_sums[warp] = local;
  }
  __syncthreads();

  if (warp == 0) {
    const int warp_count = (blockDim.x + 31) >> 5;
    local = (lane < warp_count) ? warp_sums[lane] : 0.0;
    for (int offset = 16; offset > 0; offset >>= 1) {
      local += __shfl_down_sync(0xffffffffU, local, offset);
    }
    if (lane == 0) {
      atomicAdd(output, local);
    }
  }
}

}  // namespace

Real reduce_sum(const Real* values, std::size_t n) {
  if (n == 0) {
    return 0.0;
  }

  // CUB provides a deterministic, high quality device-wide reduction. For
  // n == 0 the API is bypassed above.
  detail::DeviceBuffer<Real> device_values(n);
  detail::DeviceBuffer<Real> device_result(1);

  device_values.copy_from_host(values, n);
  FINANCE_CUDA_CHECK(cudaMemset(device_result.data(), 0, sizeof(Real)));

  std::size_t temporary_bytes = 0;
  cub::DeviceReduce::Sum(nullptr, temporary_bytes, device_values.data(),
                         device_result.data(), static_cast<int>(n));
  detail::DeviceBuffer<unsigned char> temporary(temporary_bytes);

  cub::DeviceReduce::Sum(temporary.data(), temporary_bytes,
                         device_values.data(), device_result.data(),
                         static_cast<int>(n));
  FINANCE_CUDA_CHECK(cudaGetLastError());

  Real result = 0.0;
  device_result.copy_to_host(&result, 1);
  FINANCE_CUDA_CHECK(cudaDeviceSynchronize());
  return result;
}

Real reduce_sum_warp(const Real* values, std::size_t n) {
  if (n == 0) {
    return 0.0;
  }
  detail::DeviceBuffer<Real> device_values(n);
  detail::DeviceBuffer<Real> device_result(1);
  device_values.copy_from_host(values, n);
  FINANCE_CUDA_CHECK(cudaMemset(device_result.data(), 0, sizeof(Real)));

  reduce_kernel<<<grid_size(n), kBlockSize>>>(device_values.data(),
                                              device_result.data(), n);
  FINANCE_CUDA_CHECK(cudaGetLastError());
  FINANCE_CUDA_CHECK(cudaDeviceSynchronize());

  Real result = 0.0;
  device_result.copy_to_host(&result, 1);
  FINANCE_CUDA_CHECK(cudaDeviceSynchronize());
  return result;
}

}  // namespace finance::cuda
