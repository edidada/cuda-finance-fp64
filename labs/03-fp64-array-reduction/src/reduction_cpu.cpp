#include "reduction.hpp"

namespace finance::lab03 {

Real sum_cpu(const Real* values, std::size_t n) {
  Real total = 0.0;
  for (std::size_t index = 0; index < n; ++index) {
    total += values[index];
  }
  return total;
}

}  // namespace finance::lab03
