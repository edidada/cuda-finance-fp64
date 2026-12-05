#include <cmath>
#include <cstddef>
#include <vector>

#include "finance_test.hpp"
#include "reduction.hpp"

namespace {

std::vector<finance::Real> make_values(std::size_t n) {
  std::vector<finance::Real> values(n);
  for (std::size_t index = 0; index < n; ++index) {
    values[index] = std::sin(0.001 * static_cast<finance::Real>(index)) +
                    0.25 * static_cast<finance::Real>(index % 17);
  }
  return values;
}

}  // namespace

int main() {
  using finance::Real;

  {
    const std::vector<Real> simpler = {1.0, 2.0, 3.0, 4.0};
    FT_CHECK_NEAR(10.0,
                  finance::lab03::sum_cpu(simpler.data(), simpler.size()),
                  1e-15);
  }

  {
    const auto values = make_values(1000);
    Real reference = 0.0;
    for (const Real value : values) {
      reference += value;
    }
    FT_CHECK_NEAR(reference,
                  finance::lab03::sum_cpu(values.data(), values.size()),
                  1e-15);
  }

  if (!finance::lab03::cuda_available()) {
    std::cout << "GPU checks skipped: no CUDA device\n";
    return finance_test::summary("lab03_reduction_test");
  }

  for (const std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{31},
                              std::size_t{32}, std::size_t{1000},
                              std::size_t{100003}, std::size_t{1} << 20}) {
    const auto values = make_values(n);
    const Real reference = finance::lab03::sum_cpu(values.data(), n);
    FT_CHECK_NEAR(reference, finance::lab03::sum_gpu_atomic(values.data(), n),
                  1e-13);
    FT_CHECK_NEAR(reference, finance::lab03::sum_gpu_warp(values.data(), n),
                  1e-13);
    FT_CHECK_NEAR(reference, finance::lab03::sum_cub(values.data(), n), 1e-13);
  }

  return finance_test::summary("lab03_reduction_test");
}
