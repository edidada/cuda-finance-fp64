#include "matrix_multiply.hpp"

#include <cstddef>

#include "device_matrix.cuh"

namespace finance::lab05 {
namespace {

__global__ void gemm_tiled_kernel(const Real* a, const Real* b, Real* c,
                                  int m, int n, int k) {
  __shared__ Real tile_a[kTile][kTile];
  __shared__ Real tile_b[kTile][kTile];

  const int row = blockIdx.y * kTile + threadIdx.y;
  const int col = blockIdx.x * kTile + threadIdx.x;
  const int tiles = (k + kTile - 1) / kTile;

  Real total = 0.0;
  for (int tile = 0; tile < tiles; ++tile) {
    const int a_col = tile * kTile + threadIdx.x;
    const int b_row = tile * kTile + threadIdx.y;

    tile_a[threadIdx.y][threadIdx.x] =
        (row < m && a_col < k) ? a[row * k + a_col] : 0.0;
    tile_b[threadIdx.y][threadIdx.x] =
        (b_row < k && col < n) ? b[b_row * n + col] : 0.0;

    __syncthreads();

#pragma unroll
    for (int inner = 0; inner < kTile; ++inner) {
      total += tile_a[threadIdx.y][inner] * tile_b[inner][threadIdx.x];
    }
    __syncthreads();
  }

  if (row < m && col < n) {
    c[row * n + col] = total;
  }
}

}  // namespace

Matrix multiply_gpu_tiled(const Matrix& a, const Matrix& b) {
  validate_shapes(a, b);
  validate_device_dimensions(a.rows, b.cols, a.cols);

  Matrix c(a.rows, b.cols, 0.0);
  DeviceMatrix device_a(a.values.size());
  DeviceMatrix device_b(b.values.size());
  DeviceMatrix device_c(c.values.size());

  device_a.upload(a.values);
  device_b.upload(b.values);
  LAB05_CUDA_CHECK(cudaMemset(device_c.data(), 0, c.values.size() * sizeof(Real)));

  const dim3 block(kTile, kTile);
  const dim3 grid(tile_grid(a.rows, b.cols, kTile));
  gemm_tiled_kernel<<<grid, block>>>(device_a.data(), device_b.data(),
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
