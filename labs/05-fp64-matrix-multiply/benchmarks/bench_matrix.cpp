#include "matrix_multiply.hpp"

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

template <typename Callable>
double time_seconds(Callable&& callable) {
  const auto start = std::chrono::steady_clock::now();
  callable();
  const auto end = std::chrono::steady_clock::now();
  return std::chrono::duration<double>(end - start).count();
}

}  // namespace

int main() {
  using finance::lab05::Matrix;
  using finance::lab05::Real;

  std::cout << "variant,size,seconds,gflops,max_abs_error\n";
  std::cout << std::fixed << std::setprecision(6);

  for (const std::size_t n : {std::size_t{256}, std::size_t{512},
                              std::size_t{1024}}) {
    const Matrix a = finance::lab05::random_matrix(n, n, 11);
    const Matrix b = finance::lab05::random_matrix(n, n, 22);

    Matrix reference(n, n, 0.0);
    const double naive_seconds = time_seconds(
        [&] { reference = finance::lab05::multiply_cpu_naive(a, b); });
    std::cout << "cpu_naive," << n << ',' << naive_seconds << ','
              << 2.0 * static_cast<double>(n) * n * n / naive_seconds / 1.0e9
              << ",0\n";

    Matrix openmp(n, n, 0.0);
    const double openmp_seconds = time_seconds(
        [&] { openmp = finance::lab05::multiply_cpu_openmp(a, b); });
    std::cout << "cpu_openmp," << n << ',' << openmp_seconds << ','
              << 2.0 * static_cast<double>(n) * n * n / openmp_seconds / 1.0e9
              << ',' << finance::lab05::max_abs_error(reference, openmp) << '\n';

    if (!finance::lab05::cuda_available()) {
      continue;
    }

    struct Variant {
      const char* name;
      Matrix (*function)(const Matrix&, const Matrix&);
    };
    const Variant variants[] = {
        {"gpu_naive", &finance::lab05::multiply_gpu_naive},
        {"gpu_tiled", &finance::lab05::multiply_gpu_tiled},
        {"gpu_register", &finance::lab05::multiply_gpu_register},
        {"gpu_cublas", &finance::lab05::multiply_gpu_cublas},
    };

    for (const auto& variant : variants) {
      Matrix result(n, n, 0.0);
      const double seconds = time_seconds([&] { result = variant.function(a, b); });
      std::cout << variant.name << ',' << n << ',' << seconds << ','
                << 2.0 * static_cast<double>(n) * n * n / seconds / 1.0e9 << ','
                << finance::lab05::max_abs_error(reference, result) << '\n';
    }
  }

  return EXIT_SUCCESS;
}
