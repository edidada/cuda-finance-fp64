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

void report(const std::string& name, double seconds, std::size_t n,
            finance::lab05::Real error,
            finance::lab05::Real reference_error) {
  const double flops = 2.0 * static_cast<double>(n) * n * n;
  std::cout << std::fixed << std::setprecision(6);
  std::cout << name << ",seconds=" << seconds << ",gflops="
            << flops / seconds / 1.0e9 << ",max_abs_error=" << error
            << ",error_vs_reference=" << reference_error << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  using finance::lab05::Matrix;
  using finance::lab05::Real;

  std::size_t n = 512;
  if (argc > 1) {
    n = static_cast<std::size_t>(std::stoull(argv[1]));
  }

  const Matrix a = finance::lab05::random_matrix(n, n, 20260101);
  const Matrix b = finance::lab05::random_matrix(n, n, 20260202);

  Matrix reference(n, n, 0.0);
  const double naive_seconds =
      time_seconds([&] { reference = finance::lab05::multiply_cpu_naive(a, b); });
  report("cpu_naive", naive_seconds, n, 0.0, 0.0);

  Matrix openmp_result(n, n, 0.0);
  const double openmp_seconds = time_seconds(
      [&] { openmp_result = finance::lab05::multiply_cpu_openmp(a, b); });
  report("cpu_openmp", openmp_seconds, n,
         finance::lab05::max_abs_error(reference, openmp_result),
         finance::lab05::max_relative_error(reference, openmp_result));

  if (!finance::lab05::cuda_available()) {
    std::cerr << "GPU variants skipped: no CUDA device\n";
    return EXIT_SUCCESS;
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
    const double seconds =
        time_seconds([&] { result = variant.function(a, b); });
    report(variant.name, seconds, n,
           finance::lab05::max_abs_error(reference, result),
           finance::lab05::max_relative_error(reference, result));
  }

  return EXIT_SUCCESS;
}
