#include "matrix_multiply.hpp"

#include <cstddef>

#include "device_matrix.cuh"

namespace finance::lab05 {
namespace {

__global__ void gemm_naive_kernel(const Real* a, const Real* b, Real* c,
                                  int m, int n, int k) {
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= m || col >= n) {
    return;
  }

  Real total = 0.0;
  for (int inner = 0; inner < k; ++inner) {
    total += a[row * k + inner] * b[inner * n + col];
  }
  c[row * n + col] = total;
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

Matrix multiply_gpu_naive(const Matrix& a, const Matrix& b) {
  validate_shapes(a, b);
  validate_device_dimensions(a.rows, b.cols, a.cols);

  Matrix c(a.rows, b.cols, 0.0);
  DeviceMatrix device_a(a.values.size());
  DeviceMatrix device_b(b.values.size());
  DeviceMatrix device_c(c.values.size());

  device_a.upload(a.values);
  device_b.upload(b.values);
  LAB05_CUDA_CHECK(cudaMemset(device_c.data(), 0, c.values.size() * sizeof(Real)));

  const dim3 block(16, 16);
  const dim3 grid(tile_grid(a.rows, b.cols, 16));
  gemm_naive_kernel<<<grid, block>>>(device_a.data(), device_b.data(),
                                     device_c.data(),
                                     static_cast<int>(a.rows),
                                     static_cast<int>(b.cols),
                                     static_cast<int>(a.cols));
  LAB05_CUDA_CHECK(cudaGetLastError());
  LAB05_CUDA_CHECK(cudaDeviceSynchronize());

  device_c.download(c.values);
  LAB05_CUDA_CHECK(cudaDeviceSynchronize());
  return c;
}

}  // namespace finance::lab05
