#include "finance/math.hpp"

#include <cstddef>
#include <vector>

#include "finance_test.hpp"

int main() {
  using finance::Real;
  using namespace finance::cpu;

  {
    // Identity times a matrix returns the matrix.
    const std::size_t n = 4;
    std::vector<Real> identity(n * n, 0.0);
    for (std::size_t index = 0; index < n; ++index) {
      identity[index * n + index] = 1.0;
    }
    std::vector<Real> a(n * n);
    for (std::size_t index = 0; index < a.size(); ++index) {
      a[index] = static_cast<Real>(index) - 3.5;
    }
    const auto result = matrix_multiply(identity, a, n, n, n);
    for (std::size_t index = 0; index < a.size(); ++index) {
      FT_CHECK_NEAR(a[index], result[index], 1e-14);
    }
  }

  {
    // Non-square dimensions: (3 x 4) * (4 x 2).
    const std::size_t m = 3;
    const std::size_t k = 4;
    const std::size_t n = 2;
    std::vector<Real> a(m * k);
    std::vector<Real> b(k * n);
    for (std::size_t index = 0; index < a.size(); ++index) {
      a[index] = static_cast<Real>(index + 1);
    }
    for (std::size_t index = 0; index < b.size(); ++index) {
      b[index] = static_cast<Real>(index) * 0.5;
    }
    const auto c = matrix_multiply(a, b, m, n, k);

    // Reference computed by the textbook triple loop.
    std::vector<Real> expected(m * n, 0.0);
    for (std::size_t row = 0; row < m; ++row) {
      for (std::size_t col = 0; col < n; ++col) {
        for (std::size_t inner = 0; inner < k; ++inner) {
          expected[row * n + col] += a[row * k + inner] * b[inner * n + col];
        }
      }
    }
    for (std::size_t index = 0; index < expected.size(); ++index) {
      FT_CHECK_NEAR(expected[index], c[index], 1e-14);
    }
  }

  {
    std::vector<Real> bad(3, 0.0);
    FT_CHECK_THROWS(matrix_multiply(bad, bad, 2, 2, 2));
  }

  return finance_test::summary("test_matrix_ops");
}
