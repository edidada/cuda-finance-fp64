#include "vector_add.hpp"

#include <cstddef>
#include <vector>

#include "kernel_config.cuh"

namespace finance::lab02 {
namespace {

__global__ void vector_add_kernel(const Real* a, const Real* b, Real* out,
                                  std::size_t n) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < n) {
    out[index] = a[index] + b[index];
  }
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

void vector_add_gpu(const Real* a, const Real* b, Real* out, std::size_t n) {
  if (n == 0) {
    return;
  }

  Real* device_a = nullptr;
  Real* device_b = nullptr;
  Real* device_out = nullptr;

  LAB02_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_a), n * sizeof(Real)));
  LAB02_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_b), n * sizeof(Real)));
  LAB02_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_out), n * sizeof(Real)));

  LAB02_CUDA_CHECK(cudaMemcpy(device_a, a, n * sizeof(Real), cudaMemcpyHostToDevice));
  LAB02_CUDA_CHECK(cudaMemcpy(device_b, b, n * sizeof(Real), cudaMemcpyHostToDevice));

  vector_add_kernel<<<grid_size(n), kBlockSize>>>(device_a, device_b, device_out, n);
  LAB02_CUDA_CHECK(cudaGetLastError());
  LAB02_CUDA_CHECK(cudaDeviceSynchronize());

  LAB02_CUDA_CHECK(cudaMemcpy(out, device_out, n * sizeof(Real), cudaMemcpyDeviceToHost));

  LAB02_CUDA_CHECK(cudaFree(device_out));
  LAB02_CUDA_CHECK(cudaFree(device_b));
  LAB02_CUDA_CHECK(cudaFree(device_a));
}

}  // namespace finance::lab02
