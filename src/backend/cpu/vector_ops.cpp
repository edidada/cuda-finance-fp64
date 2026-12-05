#include "finance/math.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace finance::cpu {
namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::invalid_argument(message);
  }
}

}  // namespace

void vector_add(const Real* a, const Real* b, Real* out, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = a[i] + b[i];
  }
}

void vector_scale(Real alpha, const Real* x, Real* out, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = alpha * x[i];
  }
}

void axpy(Real alpha, const Real* x, Real* y, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    y[i] += alpha * x[i];
  }
}

Real dot(const Real* a, const Real* b, std::size_t n) {
  Real result = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    result += a[i] * b[i];
  }
  return result;
}

Real sum(const Real* values, std::size_t n) {
  Real result = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    result += values[i];
  }
  return result;
}

Real compensated_sum(const Real* values, std::size_t n) {
  // Neumaier variant of Kahan summation.
  Real total = 0.0;
  Real compensation = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const Real value = values[i];
    const Real updated = total + value;
    if (std::fabs(total) >= std::fabs(value)) {
      compensation += (total - updated) + value;
    } else {
      compensation += (value - updated) + total;
    }
    total = updated;
  }
  return total + compensation;
}

Real max_abs_difference(const Real* a, const Real* b, std::size_t n) {
  Real result = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    result = std::max(result, std::fabs(a[i] - b[i]));
  }
  return result;
}

void matrix_multiply(const Real* a, const Real* b, Real* c,
                     std::size_t m, std::size_t n, std::size_t k) {
  std::fill(c, c + m * n, 0.0);
  for (std::size_t row = 0; row < m; ++row) {
    const Real* a_row = a + row * k;
    Real* c_row = c + row * n;
    for (std::size_t inner = 0; inner < k; ++inner) {
      const Real scale = a_row[inner];
      const Real* b_row = b + inner * n;
      for (std::size_t col = 0; col < n; ++col) {
        c_row[col] += scale * b_row[col];
      }
    }
  }
}

std::vector<Real> matrix_multiply(const std::vector<Real>& a,
                                  const std::vector<Real>& b,
                                  std::size_t m, std::size_t n, std::size_t k) {
  require(a.size() == m * k, "matrix a has inconsistent dimensions");
  require(b.size() == k * n, "matrix b has inconsistent dimensions");
  std::vector<Real> c(m * n, 0.0);
  matrix_multiply(a.data(), b.data(), c.data(), m, n, k);
  return c;
}

void transpose(const Real* a, Real* out, std::size_t rows, std::size_t cols) {
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t col = 0; col < cols; ++col) {
      out[col * rows + row] = a[row * cols + col];
    }
  }
}

}  // namespace finance::cpu
