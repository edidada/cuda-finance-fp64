#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "finance/types.hpp"

namespace finance::lab05 {

using Real = finance::Real;

/// Dense row-major FP64 matrix.
struct Matrix {
  std::size_t rows = 0;
  std::size_t cols = 0;
  std::vector<Real> values;

  Matrix() = default;
  Matrix(std::size_t row_count, std::size_t column_count,
         Real initial = 0.0);

  Real& operator()(std::size_t row, std::size_t column);
  Real operator()(std::size_t row, std::size_t column) const;
};

bool cuda_available();

Matrix random_matrix(std::size_t rows, std::size_t cols, std::uint64_t seed,
                     Real low = -1.0, Real high = 1.0);

void validate_shapes(const Matrix& a, const Matrix& b);

Real max_abs_error(const Matrix& a, const Matrix& b);
Real max_relative_error(const Matrix& a, const Matrix& b);

Matrix multiply_cpu_naive(const Matrix& a, const Matrix& b);
Matrix multiply_cpu_openmp(const Matrix& a, const Matrix& b);

Matrix multiply_gpu_naive(const Matrix& a, const Matrix& b);
Matrix multiply_gpu_tiled(const Matrix& a, const Matrix& b);
Matrix multiply_gpu_register(const Matrix& a, const Matrix& b);
Matrix multiply_gpu_cublas(const Matrix& a, const Matrix& b);

}  // namespace finance::lab05
