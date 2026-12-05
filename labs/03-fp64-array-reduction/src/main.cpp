#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

#include "reduction.hpp"

int main() {
  using finance::Real;

  const std::size_t n = std::size_t{1} << 24;
  std::vector<Real> values(n);
  for (std::size_t index = 0; index < n; ++index) {
    values[index] = 0.5 + 1.0e-6 * static_cast<Real>(index % 1000);
  }

  const Real reference = finance::lab03::sum_cpu(values.data(), n);
  std::cout << std::fixed << std::setprecision(6);
  std::cout << "elements," << n << '\n';
  std::cout << "cpu," << reference << '\n';

  if (!finance::lab03::cuda_available()) {
    std::cerr << "no CUDA device detected\n";
    return EXIT_SUCCESS;
  }

  std::cout << "gpu_atomic," << finance::lab03::sum_gpu_atomic(values.data(), n)
            << '\n';
  std::cout << "gpu_warp," << finance::lab03::sum_gpu_warp(values.data(), n)
            << '\n';
  std::cout << "cub," << finance::lab03::sum_cub(values.data(), n) << '\n';
  return EXIT_SUCCESS;
}
