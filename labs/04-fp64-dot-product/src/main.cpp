#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

#include "dot_product.hpp"

int main() {
  using finance::Real;

  const std::size_t n = std::size_t{1} << 24;
  std::vector<Real> a(n);
  std::vector<Real> b(n);
  for (std::size_t index = 0; index < n; ++index) {
    a[index] = 0.5 + 1.0e-6 * static_cast<Real>(index % 1000);
    b[index] = 1.5 - 1.0e-6 * static_cast<Real>(index % 500);
  }

  const Real reference = finance::lab04::dot_cpu(a.data(), b.data(), n);
  std::cout << std::fixed << std::setprecision(6);
  std::cout << "elements," << n << '\n';
  std::cout << "cpu," << reference << '\n';

  if (!finance::lab04::cuda_available()) {
    std::cerr << "no CUDA device detected\n";
    return EXIT_SUCCESS;
  }

  std::cout << "gpu_warp,"
            << finance::lab04::dot_gpu_warp(a.data(), b.data(), n) << '\n';
  std::cout << "cublas," << finance::lab04::dot_cublas(a.data(), b.data(), n)
            << '\n';
  return EXIT_SUCCESS;
}
