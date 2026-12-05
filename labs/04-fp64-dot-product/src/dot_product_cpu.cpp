#include "dot_product.hpp"

namespace finance::lab04 {

Real dot_cpu(const Real* a, const Real* b, std::size_t n) {
  Real total = 0.0;
  for (std::size_t index = 0; index < n; ++index) {
    total += a[index] * b[index];
  }
  return total;
}

}  // namespace finance::lab04
