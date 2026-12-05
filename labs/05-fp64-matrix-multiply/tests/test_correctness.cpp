#include "matrix_multiply.hpp"

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "finance_test.hpp"

int main() {
  using finance::lab05::Matrix;
  using finance::lab05::Real;
  using namespace finance::lab05;

  {
    // 2 x 3 times 3 x 2 with hand computed values.
    Matrix a(2, 3);
    Matrix b(3, 2);
    for (std::size_t index = 0; index < a.values.size(); ++index) {
      a.values[index] = static_cast<Real>(index + 1);
    }
    for (std::size_t index = 0; index < b.values.size(); ++index) {
      b.values[index] = static_cast<Real>(index + 7);
    }

    const Matrix c = multiply_cpu_naive(a, b);
    FT_CHECK_NEAR(58.0, c(0, 0), 1e-14);
    FT_CHECK_NEAR(64.0, c(0, 1), 1e-14);
    FT_CHECK_NEAR(139.0, c(1, 0), 1e-14);
    FT_CHECK_NEAR(154.0, c(1, 1), 1e-14);
  }

  {
    FT_CHECK_THROWS(multiply_cpu_naive(Matrix(2, 3), Matrix(2, 3)));
  }

  for (const std::size_t n : {std::size_t{1}, std::size_t{7}, std::size_t{32},
                              std::size_t{65}}) {
    const Matrix a = random_matrix(n, n, n);
    const Matrix b = random_matrix(n, n, n + 1);
    const Matrix reference = multiply_cpu_naive(a, b);

    const Matrix openmp = multiply_cpu_openmp(a, b);
    FT_CHECK(max_relative_error(reference, openmp) <= 1e-13);

    if (!cuda_available()) {
      continue;
    }
    FT_CHECK(max_relative_error(reference, multiply_gpu_naive(a, b)) <= 1e-12);
    FT_CHECK(max_relative_error(reference, multiply_gpu_tiled(a, b)) <= 1e-12);
    FT_CHECK(max_relative_error(reference, multiply_gpu_register(a, b)) <= 1e-12);
    FT_CHECK(max_relative_error(reference, multiply_gpu_cublas(a, b)) <= 1e-12);
  }

  if (!cuda_available()) {
    std::cout << "GPU checks skipped: no CUDA device\n";
  }

  return finance_test::summary("lab05_matrix_multiply_test");
}
