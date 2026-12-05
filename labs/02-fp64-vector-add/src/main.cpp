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

  const std::size_t n = std::size_t{1} << 24;
  std::vector<Real> a(n, 1.0);
  std::vector<Real> b(n, 2.0);
  std::vector<Real> cpu(n, 0.0);
  std::vector<Real> gpu(n, 0.0);

  finance::lab02::vector_add_cpu(a.data(), b.data(), cpu.data(), n);
  finance::lab02::vector_add_gpu(a.data(), b.data(), gpu.data(), n);

  const Real error = finance::lab02::max_abs_error(cpu.data(), gpu.data(), n);

  std::cout << std::fixed << std::setprecision(10);
  std::cout << "elements," << n << '\n';
  std::cout << "max_abs_error," << error << '\n';
  std::cout << "l2_difference,"
            << finance::lab02::max_abs_error(cpu.data(), gpu.data(), n) << '\n';
  return EXIT_SUCCESS;
}
