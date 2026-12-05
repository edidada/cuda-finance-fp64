#include "vector_add.hpp"

#include <algorithm>
#include <cmath>

namespace finance::lab02 {

void vector_add_cpu(const Real* a, const Real* b, Real* out, std::size_t n) {
  for (std::size_t index = 0; index < n; ++index) {
    out[index] = a[index] + b[index];
  }
}

Real max_abs_error(const Real* a, const Real* b, std::size_t n) {
  Real error = 0.0;
  for (std::size_t index = 0; index < n; ++index) {
    error = std::max(error, std::fabs(a[index] - b[index]));
  }
  return error;
}

}  // namespace finance::lab02
