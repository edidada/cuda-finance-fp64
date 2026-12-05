#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <utility>
#include <vector>

#include "dot_product.hpp"

int main() {
  using finance::Real;

  if (!finance::lab04::cuda_available()) {
    std::cerr << "no CUDA device detected\n";
    return EXIT_SUCCESS;
  }

  const std::size_t n = std::size_t{1} << 26;
  std::vector<Real> a(n, 0.5);
  std::vector<Real> b(n, 1.5);

  const auto time = [](auto&& callable) {
    const auto start = std::chrono::steady_clock::now();
    const Real result = callable();
    const auto end = std::chrono::steady_clock::now();
    return std::pair<Real, double>(
        result, std::chrono::duration<double>(end - start).count());
  };

  const auto cpu = time([&] { return finance::lab04::dot_cpu(a.data(), b.data(), n); });
  const auto warp = time([&] { return finance::lab04::dot_gpu_warp(a.data(), b.data(), n); });
  const auto cublas = time([&] { return finance::lab04::dot_cublas(a.data(), b.data(), n); });

  const double bytes = 2.0 * static_cast<double>(n) * sizeof(Real);
  std::cout << std::fixed << std::setprecision(4);
  std::cout << "implementation,elements,seconds,gb_per_second,result,speedup\n";
  std::cout << "cpu," << n << ',' << cpu.second << ','
            << bytes / cpu.second / 1.0e9 << ',' << cpu.first << ",1.0\n";
  std::cout << "gpu_warp," << n << ',' << warp.second << ','
            << bytes / warp.second / 1.0e9 << ',' << warp.first << ','
            << cpu.second / warp.second << '\n';
  std::cout << "cublas," << n << ',' << cublas.second << ','
            << bytes / cublas.second / 1.0e9 << ',' << cublas.first << ','
            << cpu.second / cublas.second << '\n';
  return EXIT_SUCCESS;
}
