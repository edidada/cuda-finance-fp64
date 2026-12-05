#include "finance/math.hpp"

#include <cmath>
#include <vector>

#include "finance_test.hpp"

int main() {
  using finance::Real;
  using namespace finance::cpu;

  {
    const std::vector<Real> a = {1.0, 2.0, 3.0, 4.0, 5.0};
    const std::vector<Real> b = {0.5, -1.0, 2.0, 0.0, 1.5};
    std::vector<Real> out(a.size(), 0.0);
    vector_add(a.data(), b.data(), out.data(), a.size());
    FT_CHECK_NEAR(1.5, out[0], 1e-15);
    FT_CHECK_NEAR(1.0, out[1], 1e-15);
    FT_CHECK_NEAR(5.0, out[2], 1e-15);
    FT_CHECK_NEAR(4.0, out[3], 1e-15);
    FT_CHECK_NEAR(6.5, out[4], 1e-15);
  }

  {
    const std::vector<Real> x = {1.0, -2.0, 3.5};
    std::vector<Real> y = {10.0, 10.0, 10.0};
    axpy(2.0, x.data(), y.data(), x.size());
    FT_CHECK_NEAR(12.0, y[0], 1e-15);
    FT_CHECK_NEAR(6.0, y[1], 1e-15);
    FT_CHECK_NEAR(17.0, y[2], 1e-15);

    std::vector<Real> scaled(x.size(), 0.0);
    vector_scale(-1.0, x.data(), scaled.data(), x.size());
    FT_CHECK_NEAR(-1.0, scaled[0], 1e-15);
    FT_CHECK_NEAR(2.0, scaled[1], 1e-15);
    FT_CHECK_NEAR(-3.5, scaled[2], 1e-15);
  }

  {
    const std::vector<Real> a = {1.0, 2.0, 3.0};
    const std::vector<Real> b = {4.0, 5.0, 6.0};
    FT_CHECK_NEAR(32.0, dot(a.data(), b.data(), a.size()), 1e-15);
    FT_CHECK_NEAR(6.0, sum(a.data(), a.size()), 1e-15);
  }

  {
    // Catastrophic cancellation: the naive sum loses the 1.0, the
    // compensated sum keeps it.
    const std::vector<Real> values = {1.0e16, 1.0, -1.0e16};
    FT_CHECK_NEAR(0.0, sum(values.data(), values.size()), 1e-15);
    FT_CHECK_NEAR(1.0, compensated_sum(values.data(), values.size()), 1e-15);
  }

  {
    const std::vector<Real> a = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};  // 2 x 3
    const std::vector<Real> b = {7.0, 8.0, 9.0, 10.0, 11.0, 12.0};  // 3 x 2
    const auto c = matrix_multiply(a, b, 2, 2, 3);
    FT_CHECK_NEAR(58.0, c[0], 1e-14);
    FT_CHECK_NEAR(64.0, c[1], 1e-14);
    FT_CHECK_NEAR(139.0, c[2], 1e-14);
    FT_CHECK_NEAR(154.0, c[3], 1e-14);
  }

  {
    const std::vector<Real> a = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};  // 2 x 3
    std::vector<Real> transposed(6, 0.0);
    transpose(a.data(), transposed.data(), 2, 3);
    const std::vector<Real> expected = {1.0, 4.0, 2.0, 5.0, 3.0, 6.0};
    for (std::size_t index = 0; index < expected.size(); ++index) {
      FT_CHECK_NEAR(expected[index], transposed[index], 1e-15);
    }
  }

  {
    const std::vector<Real> a = {1.0, 2.0};
    const std::vector<Real> b = {1.0, 2.5};
    FT_CHECK_NEAR(0.5, max_abs_difference(a.data(), b.data(), 2), 1e-15);
  }

  return finance_test::summary("test_vector_ops");
}
