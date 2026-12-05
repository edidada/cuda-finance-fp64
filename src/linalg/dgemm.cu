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

void gemm(const Real* a, const Real* b, Real* c,
          std::size_t m, std::size_t n, std::size_t k) {
  if (m == 0 || n == 0) {
    return;
  }
  if (k == 0) {
    std::fill(c, c + m * n, 0.0);
    return;
  }
  if (m > static_cast<std::size_t>(INT_MAX) ||
      n > static_cast<std::size_t>(INT_MAX) ||
      k > static_cast<std::size_t>(INT_MAX)) {
    raise(ErrorCode::invalid_argument,
          "gemm dimensions exceed the cuBLAS int limit");
  }

  detail::DeviceBuffer<Real> device_a(m * k);
  detail::DeviceBuffer<Real> device_b(k * n);
  detail::DeviceBuffer<Real> device_c(m * n);

  device_a.copy_from_host(a, m * k);
  device_b.copy_from_host(b, k * n);

  cublasHandle_t handle = nullptr;
  FINANCE_CUBLAS_CHECK(cublasCreate(&handle));

  const Real alpha = 1.0;
  const Real beta = 0.0;

  // Row-major C = A * B is computed as (C^T = B^T * A^T) in column-major
  // storage, which keeps all three operands in their natural row-major layout.
  const cublasStatus_t status = cublasDgemm(
      handle, CUBLAS_OP_N, CUBLAS_OP_N,
      static_cast<int>(n), static_cast<int>(m), static_cast<int>(k),
      &alpha, device_b.data(), static_cast<int>(n),
      device_a.data(), static_cast<int>(k),
      &beta, device_c.data(), static_cast<int>(n));

  FINANCE_CUBLAS_CHECK(cublasDestroy(handle));
  if (status != CUBLAS_STATUS_SUCCESS) {
    raise(ErrorCode::cuda_error, "cublasDgemm failed");
  }

  device_c.copy_to_host(c, m * n);
  FINANCE_CUDA_CHECK(cudaDeviceSynchronize());
}

}  // namespace finance::cuda
