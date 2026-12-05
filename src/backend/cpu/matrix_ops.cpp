#include "finance/math.hpp"

#include <algorithm>

namespace finance::cpu {

// The heavy lifting lives in vector_ops.cpp so that the CPU reference code
// shares a single implementation between the library and the labs.
//
// This translation unit exists to keep the backend layout described in
// README.md. It currently exposes the matrix entry point and will host the
// blocked / OpenMP variants of the reference implementation.

void matrix_multiply_reference(const Real* a, const Real* b, Real* c,
                               std::size_t m, std::size_t n, std::size_t k) {
  matrix_multiply(a, b, c, m, n, k);
}

}  // namespace finance::cpu
