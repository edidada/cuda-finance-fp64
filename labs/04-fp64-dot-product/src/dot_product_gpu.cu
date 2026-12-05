#include "dot_product.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <climits>
#include <cstddef>

#include "kernel_config.cuh"

namespace finance::lab04 {
namespace {

__device__ Real warp_reduce(Real value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffU, value, offset);
  }
  return value;
}

__global__ void dot_kernel(const Real* a, const Real* b, Real* output,
                           std::size_t n) {
  Real local = 0.0;
  const std::size_t stride =
      static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t index =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < n; index += stride) {
    local += a[index] * b[index];
  }

  local = warp_reduce(local);

  __shared__ Real warp_sums[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    warp_sums[warp] = local;
  }
  __syncthreads();

  if (warp == 0) {
    const int warp_count = (blockDim.x + 31) >> 5;
    Real block_sum = (lane < warp_count) ? warp_sums[lane] : 0.0;
    block_sum = warp_reduce(block_sum);
    if (lane == 0) {
      atomicAdd(output, block_sum);
    }
  }
}

Real* device_alloc(std::size_t n) {
  Real* pointer = nullptr;
  LAB04_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&pointer), n * sizeof(Real)));
  return pointer;
}

}  // namespace

bool cuda_available() {
  int count = 0;
  const cudaError_t status = cudaGetDeviceCount(&count);
  if (status != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return count > 0;
}

Real dot_gpu_warp(const Real* a, const Real* b, std::size_t n) {
  if (n == 0) {
    return 0.0;
  }
  Real* device_a = device_alloc(n);
  Real* device_b = device_alloc(n);
  Real* device_result = device_alloc(1);
  LAB04_CUDA_CHECK(cudaMemcpy(device_a, a, n * sizeof(Real), cudaMemcpyHostToDevice));
  LAB04_CUDA_CHECK(cudaMemcpy(device_b, b, n * sizeof(Real), cudaMemcpyHostToDevice));
  LAB04_CUDA_CHECK(cudaMemset(device_result, 0, sizeof(Real)));

  dot_kernel<<<grid_size(n), kBlockSize>>>(device_a, device_b, device_result, n);
  LAB04_CUDA_CHECK(cudaGetLastError());
  LAB04_CUDA_CHECK(cudaDeviceSynchronize());

  Real result = 0.0;
  LAB04_CUDA_CHECK(cudaMemcpy(&result, device_result, sizeof(Real),
                              cudaMemcpyDeviceToHost));
  LAB04_CUDA_CHECK(cudaFree(device_result));
  LAB04_CUDA_CHECK(cudaFree(device_b));
  LAB04_CUDA_CHECK(cudaFree(device_a));
  return result;
}

Real dot_cublas(const Real* a, const Real* b, std::size_t n) {
  if (n == 0) {
    return 0.0;
  }
  Real* device_a = device_alloc(n);
  Real* device_b = device_alloc(n);
  LAB04_CUDA_CHECK(cudaMemcpy(device_a, a, n * sizeof(Real), cudaMemcpyHostToDevice));
  LAB04_CUDA_CHECK(cudaMemcpy(device_b, b, n * sizeof(Real), cudaMemcpyHostToDevice));

  cublasHandle_t handle = nullptr;
  const cublasStatus_t create_status = cublasCreate(&handle);
  if (create_status != CUBLAS_STATUS_SUCCESS) {
    LAB04_CUDA_CHECK(cudaFree(device_b));
    LAB04_CUDA_CHECK(cudaFree(device_a));
    throw FinanceError(ErrorCode::cuda_error, "cublasCreate failed");
  }

  Real total = 0.0;
  std::size_t offset = 0;
  while (offset < n) {
    const std::size_t remaining = n - offset;
    const int chunk = static_cast<int>(
        std::min<std::size_t>(remaining, static_cast<std::size_t>(INT_MAX)));
    Real partial = 0.0;
    const cublasStatus_t status =
        cublasDdot(handle, chunk, device_a + offset, 1, device_b + offset, 1,
                   &partial);
    if (status != CUBLAS_STATUS_SUCCESS) {
      cublasDestroy(handle);
      LAB04_CUDA_CHECK(cudaFree(device_b));
      LAB04_CUDA_CHECK(cudaFree(device_a));
      throw FinanceError(ErrorCode::cuda_error, "cublasDdot failed");
    }
    total += partial;
    offset += static_cast<std::size_t>(chunk);
  }

  cublasDestroy(handle);
  LAB04_CUDA_CHECK(cudaFree(device_b));
  LAB04_CUDA_CHECK(cudaFree(device_a));
  return total;
}

}  // namespace finance::lab04
