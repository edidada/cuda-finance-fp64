#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

#include "vector_add.hpp"

int main() {
  using finance::Real;

  if (!finance::lab02::cuda_available()) {
    std::cerr << "no CUDA device detected\n";
    return EXIT_SUCCESS;
  }

  const std::size_t n = std::size_t{1} << 26;
  std::vector<Real> a(n, 1.0);
  std::vector<Real> b(n, 2.0);
  std::vector<Real> out(n, 0.0);

  const auto cpu_start = std::chrono::steady_clock::now();
  finance::lab02::vector_add_cpu(a.data(), b.data(), out.data(), n);
  const auto cpu_end = std::chrono::steady_clock::now();

  finance::lab02::vector_add_gpu(a.data(), b.data(), out.data(), n);

  const auto gpu_start = std::chrono::steady_clock::now();
  finance::lab02::vector_add_gpu(a.data(), b.data(), out.data(), n);
  const auto gpu_end = std::chrono::steady_clock::now();

  const double cpu_seconds =
      std::chrono::duration<double>(cpu_end - cpu_start).count();
  const double gpu_seconds =
      std::chrono::duration<double>(gpu_end - gpu_start).count();
  const double bytes = 3.0 * static_cast<double>(n) * sizeof(Real);

  std::cout << std::fixed << std::setprecision(4);
  std::cout << "implementation,elements,seconds,gb_per_second,speedup\n";
  std::cout << "cpu," << n << ',' << cpu_seconds << ','
            << bytes / cpu_seconds / 1.0e9 << ",1.0\n";
  std::cout << "gpu," << n << ',' << gpu_seconds << ','
            << bytes / gpu_seconds / 1.0e9 << ',' << cpu_seconds / gpu_seconds
            << '\n';
  return EXIT_SUCCESS;
}
