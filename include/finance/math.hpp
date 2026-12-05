#pragma once

#include <cstddef>
#include <vector>

#include "finance/types.hpp"

namespace finance::cpu {

// ---------------------------------------------------------------------------
// Vector primitives (CPU reference implementation)
// ---------------------------------------------------------------------------

void vector_add(const Real* a, const Real* b, Real* out, std::size_t n);
void vector_scale(Real alpha, const Real* x, Real* out, std::size_t n);
void axpy(Real alpha, const Real* x, Real* y, std::size_t n);

Real dot(const Real* a, const Real* b, std::size_t n);
Real sum(const Real* values, std::size_t n);

/// Neumaier compensated summation. Robust against cancellation when summing
/// large portfolios of small signed cash flows.
Real compensated_sum(const Real* values, std::size_t n);

Real max_abs_difference(const Real* a, const Real* b, std::size_t n);

// ---------------------------------------------------------------------------
// Dense matrix primitives, row-major layout
// ---------------------------------------------------------------------------

/// c = a * b, with a (m x k), b (k x n) and c (m x n), all row-major.
void matrix_multiply(const Real* a, const Real* b, Real* c,
                     std::size_t m, std::size_t n, std::size_t k);

/// c = a * b with a (m x k), b (k x n), c (m x n).
std::vector<Real> matrix_multiply(const std::vector<Real>& a,
                                  const std::vector<Real>& b,
                                  std::size_t m, std::size_t n, std::size_t k);

void transpose(const Real* a, Real* out, std::size_t rows, std::size_t cols);

}  // namespace finance::cpu
