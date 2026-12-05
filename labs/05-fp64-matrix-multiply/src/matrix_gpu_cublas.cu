#include "matrix_multiply.hpp"

#include <cublas_v2.h>

#include <cstddef>

#include "device_matrix.cuh"

namespace finance::lab05 {

Matrix multiply_gpu_cublas(const Matrix& a, const Matrix& b) {
  validate_shapes(a, b);
  validate_device_dimensions(a.rows, b.cols, a.cols);

  Matrix c(a.rows, b.cols, 0.0);
  DeviceMatrix device_a(a.values.size());
  DeviceMatrix device_b(b.values.size());
  DeviceMatrix device_c(c.values.size());

  device_a.upload(a.values);
  device_b.upload(b.values);

  cublasHandle_t handle = nullptr;
  if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
    throw FinanceError(ErrorCode::cuda_error, "cublasCreate failed");
  }

  const Real alpha = 1.0;
  const Real beta = 0.0;

  // Row-major C = A * B computed as C^T = B^T * A^T in column-major storage.
  const cublasStatus_t status = cublasDgemm(
      handle, CUBLAS_OP_N, CUBLAS_OP_N,
      static_cast<int>(b.cols), static_cast<int>(a.rows),
      static_cast<int>(a.cols), &alpha, device_b.data(),
      static_cast<int>(b.cols), device_a.data(), static_cast<int>(a.cols),
      &beta, device_c.data(), static_cast<int>(b.cols));

  cublasDestroy(handle);
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw FinanceError(ErrorCode::cuda_error, "cublasDgemm failed");
  }

  device_c.download(c.values);
  LAB05_CUDA_CHECK(cudaDeviceSynchronize());
  return c;
}

}  // namespace finance::lab05
