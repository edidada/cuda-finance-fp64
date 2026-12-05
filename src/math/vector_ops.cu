#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstddef>

#include "finance/cuda.hpp"
#include "internal/cublas_check.hpp"
#include "internal/cuda_check.hpp"
#include "internal/device_buffer.hpp"

namespace finance::cuda {
namespace {

constexpr int kBlockSize = 256;

int grid_size(std::size_t n) {
  const std::size_t blocks = (n + kBlockSize - 1) / kBlockSize;
  return static_cast<int>(std::min<std::size_t>(blocks, 65535));
}

__global__ void vector_add_kernel(const Real* a, const Real* b, Real* out,
                                  std::size_t n) {
  const std::size_t stride =
      static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t index =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < n; index += stride) {
    out[index] = a[index] + b[index];
  }
}

__global__ void dot_naive_kernel(const Real* a, const Real* b, Real* output,
                                 std::size_t n) {
  Real local = 0.0;
  const std::size_t stride =
      static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t index =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < n; index += stride) {
    local += a[index] * b[index];
  }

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

void vector_add(const Real* a, const Real* b, Real* out, std::size_t n) {
  if (n == 0) {
    return;
  }
  detail::DeviceBuffer<Real> device_a(n);
  detail::DeviceBuffer<Real> device_b(n);
  detail::DeviceBuffer<Real> device_out(n);

  device_a.copy_from_host(a, n);
  device_b.copy_from_host(b, n);

  vector_add_kernel<<<grid_size(n), kBlockSize>>>(device_a.data(),
                                                  device_b.data(),
                                                  device_out.data(), n);
  FINANCE_CUDA_CHECK(cudaGetLastError());
  FINANCE_CUDA_CHECK(cudaDeviceSynchronize());

  device_out.copy_to_host(out, n);
  FINANCE_CUDA_CHECK(cudaDeviceSynchronize());
}

Real dot(const Real* a, const Real* b, std::size_t n) {
  if (n == 0) {
    return 0.0;
  }

  detail::DeviceBuffer<Real> device_a(n);
  detail::DeviceBuffer<Real> device_b(n);
  device_a.copy_from_host(a, n);
  device_b.copy_from_host(b, n);

  cublasHandle_t handle = nullptr;
  FINANCE_CUBLAS_CHECK(cublasCreate(&handle));

  Real total = 0.0;
  std::size_t offset = 0;
  while (offset < n) {
    const std::size_t remaining = n - offset;
    const int chunk = static_cast<int>(
        std::min<std::size_t>(remaining, static_cast<std::size_t>(INT_MAX)));
    Real partial = 0.0;
    const cublasStatus_t status =
        cublasDdot(handle, chunk, device_a.data() + offset, 1,
                   device_b.data() + offset, 1, &partial);
    if (status != CUBLAS_STATUS_SUCCESS) {
      cublasDestroy(handle);
      raise(ErrorCode::cuda_error, "cublasDdot failed");
    }
    total += partial;
    offset += static_cast<std::size_t>(chunk);
  }

  FINANCE_CUBLAS_CHECK(cublasDestroy(handle));
  return total;
}

Real dot_naive(const Real* a, const Real* b, std::size_t n) {
  if (n == 0) {
    return 0.0;
  }
  detail::DeviceBuffer<Real> device_a(n);
  detail::DeviceBuffer<Real> device_b(n);
  detail::DeviceBuffer<Real> device_result(1);
  device_a.copy_from_host(a, n);
  device_b.copy_from_host(b, n);
  FINANCE_CUDA_CHECK(cudaMemset(device_result.data(), 0, sizeof(Real)));

  dot_naive_kernel<<<grid_size(n), kBlockSize>>>(device_a.data(),
                                                 device_b.data(),
                                                 device_result.data(), n);
  FINANCE_CUDA_CHECK(cudaGetLastError());
  FINANCE_CUDA_CHECK(cudaDeviceSynchronize());

  Real result = 0.0;
  device_result.copy_to_host(&result, 1);
  FINANCE_CUDA_CHECK(cudaDeviceSynchronize());
  return result;
}

}  // namespace finance::cuda
