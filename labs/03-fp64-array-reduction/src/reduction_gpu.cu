#include "reduction.hpp"

#include <cub/cub.cuh>

#include <cstddef>

#include "kernel_config.cuh"

namespace finance::lab03 {
namespace {

__global__ void reduce_atomic_kernel(const Real* values, Real* output,
                                     std::size_t n) {
  Real local = 0.0;
  const std::size_t stride =
      static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t index =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < n; index += stride) {
    local += values[index];
  }

  __shared__ Real shared[256];
  shared[threadIdx.x] = local;
  __syncthreads();

  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      shared[threadIdx.x] += shared[threadIdx.x + offset];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    atomicAdd(output, shared[0]);
  }
}

__device__ Real warp_reduce(Real value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffU, value, offset);
  }
  return value;
}

__global__ void reduce_warp_kernel(const Real* values, Real* output,
                                   std::size_t n) {
  Real local = 0.0;
  const std::size_t stride =
      static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t index =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < n; index += stride) {
    local += values[index];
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
  LAB03_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&pointer), n * sizeof(Real)));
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

Real sum_gpu_atomic(const Real* values, std::size_t n) {
  if (n == 0) {
    return 0.0;
  }
  Real* device_values = device_alloc(n);
  Real* device_result = device_alloc(1);
  LAB03_CUDA_CHECK(cudaMemcpy(device_values, values, n * sizeof(Real),
                              cudaMemcpyHostToDevice));
  LAB03_CUDA_CHECK(cudaMemset(device_result, 0, sizeof(Real)));

  reduce_atomic_kernel<<<grid_size(n), kBlockSize>>>(device_values,
                                                     device_result, n);
  LAB03_CUDA_CHECK(cudaGetLastError());
  LAB03_CUDA_CHECK(cudaDeviceSynchronize());

  Real result = 0.0;
  LAB03_CUDA_CHECK(cudaMemcpy(&result, device_result, sizeof(Real),
                              cudaMemcpyDeviceToHost));
  LAB03_CUDA_CHECK(cudaFree(device_result));
  LAB03_CUDA_CHECK(cudaFree(device_values));
  return result;
}

Real sum_gpu_warp(const Real* values, std::size_t n) {
  if (n == 0) {
    return 0.0;
  }
  Real* device_values = device_alloc(n);
  Real* device_result = device_alloc(1);
  LAB03_CUDA_CHECK(cudaMemcpy(device_values, values, n * sizeof(Real),
                              cudaMemcpyHostToDevice));
  LAB03_CUDA_CHECK(cudaMemset(device_result, 0, sizeof(Real)));

  reduce_warp_kernel<<<grid_size(n), kBlockSize>>>(device_values,
                                                   device_result, n);
  LAB03_CUDA_CHECK(cudaGetLastError());
  LAB03_CUDA_CHECK(cudaDeviceSynchronize());

  Real result = 0.0;
  LAB03_CUDA_CHECK(cudaMemcpy(&result, device_result, sizeof(Real),
                              cudaMemcpyDeviceToHost));
  LAB03_CUDA_CHECK(cudaFree(device_result));
  LAB03_CUDA_CHECK(cudaFree(device_values));
  return result;
}

Real sum_cub(const Real* values, std::size_t n) {
  if (n == 0) {
    return 0.0;
  }
  Real* device_values = device_alloc(n);
  Real* device_result = device_alloc(1);
  LAB03_CUDA_CHECK(cudaMemcpy(device_values, values, n * sizeof(Real),
                              cudaMemcpyHostToDevice));

  std::size_t temporary_bytes = 0;
  cub::DeviceReduce::Sum(nullptr, temporary_bytes, device_values,
                         device_result, static_cast<int>(n));

  void* temporary = nullptr;
  LAB03_CUDA_CHECK(cudaMalloc(&temporary, temporary_bytes));
  cub::DeviceReduce::Sum(temporary, temporary_bytes, device_values,
                         device_result, static_cast<int>(n));
  LAB03_CUDA_CHECK(cudaGetLastError());
  LAB03_CUDA_CHECK(cudaDeviceSynchronize());

  Real result = 0.0;
  LAB03_CUDA_CHECK(cudaMemcpy(&result, device_result, sizeof(Real),
                              cudaMemcpyDeviceToHost));
  LAB03_CUDA_CHECK(cudaFree(temporary));
  LAB03_CUDA_CHECK(cudaFree(device_result));
  LAB03_CUDA_CHECK(cudaFree(device_values));
  return result;
}

}  // namespace finance::lab03
