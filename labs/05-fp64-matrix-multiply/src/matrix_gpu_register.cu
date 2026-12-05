#include "matrix_multiply.hpp"

#include <cstddef>

#include "device_matrix.cuh"

namespace finance::lab05 {
namespace {

/// 32 x 32 output tile per block, 2 x 2 elements per thread, 16 x 16 threads.
__global__ void gemm_register_kernel(const Real* a, const Real* b, Real* c,
                                     int m, int n, int k) {
  __shared__ Real tile_a[kRegisterTile][kRegisterTile];
  __shared__ Real tile_b[kRegisterTile][kRegisterTile];

  constexpr int kThreadTile = 2;

  const int thread_x = threadIdx.x;
  const int thread_y = threadIdx.y;
  const int row0 = blockIdx.y * kRegisterTile + thread_y * kThreadTile;
  const int col0 = blockIdx.x * kRegisterTile + thread_x * kThreadTile;
  const int tiles = (k + kRegisterTile - 1) / kRegisterTile;
  const int linear = thread_y * blockDim.x + thread_x;

  Real accumulator[kThreadTile][kThreadTile] = {};

  for (int tile = 0; tile < tiles; ++tile) {
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      const int position = linear + item * 256;
      const int tile_row = position / kRegisterTile;
      const int tile_col = position % kRegisterTile;

      const int a_row = blockIdx.y * kRegisterTile + tile_row;
      const int a_col = tile * kRegisterTile + tile_col;
      tile_a[tile_row][tile_col] =
          (a_row < m && a_col < k) ? a[a_row * k + a_col] : 0.0;

      const int b_row = tile * kRegisterTile + tile_row;
      const int b_col = blockIdx.x * kRegisterTile + tile_col;
      tile_b[tile_row][tile_col] =
          (b_row < k && b_col < n) ? b[b_row * n + b_col] : 0.0;
    }

    __syncthreads();

#pragma unroll
    for (int inner = 0; inner < kRegisterTile; ++inner) {
      const Real a0 = tile_a[thread_y * kThreadTile + 0][inner];
      const Real a1 = tile_a[thread_y * kThreadTile + 1][inner];
      const Real b0 = tile_b[inner][thread_x * kThreadTile + 0];
      const Real b1 = tile_b[inner][thread_x * kThreadTile + 1];

      accumulator[0][0] += a0 * b0;
      accumulator[0][1] += a0 * b1;
      accumulator[1][0] += a1 * b0;
      accumulator[1][1] += a1 * b1;
    }

    __syncthreads();
  }

#pragma unroll
  for (int row_offset = 0; row_offset < kThreadTile; ++row_offset) {
#pragma unroll
    for (int col_offset = 0; col_offset < kThreadTile; ++col_offset) {
      const int row = row0 + row_offset;
      const int col = col0 + col_offset;
      if (row < m && col < n) {
        c[row * n + col] = accumulator[row_offset][col_offset];
      }
    }
  }
}

}  // namespace

Matrix multiply_gpu_register(const Matrix& a, const Matrix& b) {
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
  const dim3 grid(tile_grid(a.rows, b.cols, kRegisterTile));
  gemm_register_kernel<<<grid, block>>>(device_a.data(), device_b.data(),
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
