#include "matrix_multiply.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

#include "finance_test.hpp"

int main() {
  using finance::lab05::Matrix;
  using finance::lab05::Real;
  using namespace finance::lab05;

  if (!cuda_available()) {
    std::cout << "GPU precision checks skipped: no CUDA device\n";
    return finance_test::summary("lab05_matrix_multiply_precision_test");
  }

  struct Case {
    std::size_t m;
    std::size_t k;
    std::size_t n;
  };

  for (const Case test : {Case{1, 1, 1}, Case{17, 23, 9},
                          Case{128, 128, 128}, Case{129, 257, 193},
                          Case{256, 64, 300}}) {
    const Matrix a = random_matrix(test.m, test.k, 1234 + test.m);
    const Matrix b = random_matrix(test.k, test.n, 5678 + test.n);

    // Accumulate the reference in long double to have an independent, higher
    // precision target for the error analysis.
    Matrix reference(test.m, test.n, 0.0);
    for (std::size_t row = 0; row < test.m; ++row) {
      for (std::size_t col = 0; col < test.n; ++col) {
        long double total = 0.0L;
        for (std::size_t inner = 0; inner < test.k; ++inner) {
          total += static_cast<long double>(a(row, inner)) *
                   static_cast<long double>(b(inner, col));
        }
        reference(row, col) = static_cast<Real>(total);
      }
    }

    const Matrix cublas = multiply_gpu_cublas(a, b);
    const Matrix register_result = multiply_gpu_register(a, b);
    const Matrix tiled = multiply_gpu_tiled(a, b);

    const Real cublas_error = max_relative_error(reference, cublas);
    const Real register_error = max_relative_error(reference, register_result);
    const Real tiled_error = max_relative_error(reference, tiled);

    FT_CHECK(cublas_error <= 1e-12);
    FT_CHECK(register_error <= 1e-12);
    FT_CHECK(tiled_error <= 1e-12);
  }

  return finance_test::summary("lab05_matrix_multiply_precision_test");
}
