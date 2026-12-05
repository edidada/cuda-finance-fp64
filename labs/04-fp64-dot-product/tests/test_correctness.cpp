#include <cstddef>
#include <vector>

#include "dot_product.hpp"
#include "finance_test.hpp"

int main() {
  using finance::Real;

  {
    const std::vector<Real> a = {1.0, 2.0, 3.0};
    const std::vector<Real> b = {4.0, 5.0, 6.0};
    FT_CHECK_NEAR(32.0, finance::lab04::dot_cpu(a.data(), b.data(), a.size()),
                  1e-15);
  }

  if (!finance::lab04::cuda_available()) {
    std::cout << "GPU checks skipped: no CUDA device\n";
    return finance_test::summary("lab04_dot_product_test");
  }

  for (const std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{31},
                              std::size_t{32}, std::size_t{999},
                              std::size_t{100003}, std::size_t{1} << 20}) {
    std::vector<Real> a(n);
    std::vector<Real> b(n);
    for (std::size_t index = 0; index < n; ++index) {
      a[index] = 0.5 + 1.0e-3 * static_cast<Real>(index % 97);
      b[index] = -0.25 + 1.0e-3 * static_cast<Real>(index % 53);
    }

    const Real reference = finance::lab04::dot_cpu(a.data(), b.data(), n);
    FT_CHECK_NEAR(reference,
                  finance::lab04::dot_gpu_warp(a.data(), b.data(), n), 1e-13);
    FT_CHECK_NEAR(reference,
                  finance::lab04::dot_cublas(a.data(), b.data(), n), 1e-13);
  }

  return finance_test::summary("lab04_dot_product_test");
}
