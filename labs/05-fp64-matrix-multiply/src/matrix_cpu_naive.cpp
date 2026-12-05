#include "matrix_multiply.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace finance::lab05 {

Matrix::Matrix(std::size_t row_count, std::size_t column_count, Real initial)
    : rows(row_count), cols(column_count), values(row_count * column_count, initial) {}

Real& Matrix::operator()(std::size_t row, std::size_t column) {
  return values[row * cols + column];
}

Real Matrix::operator()(std::size_t row, std::size_t column) const {
  return values[row * cols + column];
}

void validate_shapes(const Matrix& a, const Matrix& b) {
  if (a.cols != b.rows) {
    throw std::invalid_argument("matrix dimensions do not match");
  }
  if (a.values.size() != a.rows * a.cols ||
      b.values.size() != b.rows * b.cols) {
    throw std::invalid_argument("matrix storage is inconsistent");
  }
}

Matrix random_matrix(std::size_t rows, std::size_t cols, std::uint64_t seed,
                     Real low, Real high) {
  Matrix matrix(rows, cols);
  std::mt19937_64 engine(seed);
  const Real scale = (high - low) / 9007199254740992.0;
  for (auto& value : matrix.values) {
    value = low + scale * static_cast<Real>(engine() >> 11U);
  }
  return matrix;
}

Real max_abs_error(const Matrix& a, const Matrix& b) {
  if (a.rows != b.rows || a.cols != b.cols) {
    throw std::invalid_argument("matrix dimensions do not match");
  }
  Real error = 0.0;
  for (std::size_t index = 0; index < a.values.size(); ++index) {
    error = std::max(error, std::fabs(a.values[index] - b.values[index]));
  }
  return error;
}

Real max_relative_error(const Matrix& a, const Matrix& b) {
  if (a.rows != b.rows || a.cols != b.cols) {
    throw std::invalid_argument("matrix dimensions do not match");
  }
  Real error = 0.0;
  for (std::size_t index = 0; index < a.values.size(); ++index) {
    const Real scale =
        std::max(1.0, std::max(std::fabs(a.values[index]),
                               std::fabs(b.values[index])));
    error = std::max(error, std::fabs(a.values[index] - b.values[index]) / scale);
  }
  return error;
}

Matrix multiply_cpu_naive(const Matrix& a, const Matrix& b) {
  validate_shapes(a, b);
  Matrix c(a.rows, b.cols, 0.0);
  for (std::size_t row = 0; row < a.rows; ++row) {
    for (std::size_t col = 0; col < b.cols; ++col) {
      Real total = 0.0;
      for (std::size_t inner = 0; inner < a.cols; ++inner) {
        total += a.values[row * a.cols + inner] *
                 b.values[inner * b.cols + col];
      }
      c.values[row * b.cols + col] = total;
    }
  }
  return c;
}

}  // namespace finance::lab05
