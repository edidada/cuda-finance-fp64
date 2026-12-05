#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <utility>
#include <vector>

#include "reduction.hpp"

int main() {
  using finance::Real;

  if (!finance::lab03::cuda_available()) {
    std::cerr << "no CUDA device detected\n";
    return EXIT_SUCCESS;
  }

  const std::size_t n = std::size_t{1} << 26;
  std::vector<Real> values(n, 1.0);

  const auto time = [](auto&& callable) {
    const auto start = std::chrono::steady_clock::now();
    const Real result = callable();
    const auto end = std::chrono::steady_clock::now();
    return std::pair<Real, double>(
        result, std::chrono::duration<double>(end - start).count());
  };

  const auto cpu = time([&] { return finance::lab03::sum_cpu(values.data(), n); });
  const auto atomic = time([&] { return finance::lab03::sum_gpu_atomic(values.data(), n); });
  const auto warp = time([&] { return finance::lab03::sum_gpu_warp(values.data(), n); });
  const auto cub = time([&] { return finance::lab03::sum_cub(values.data(), n); });

  const double bytes = static_cast<double>(n) * sizeof(Real);
  std::cout << std::fixed << std::setprecision(4);
  std::cout << "implementation,elements,seconds,gb_per_second,result\n";
  std::cout << "cpu," << n << ',' << cpu.second << ','
            << bytes / cpu.second / 1.0e9 << ',' << cpu.first << '\n';
  std::cout << "gpu_atomic," << n << ',' << atomic.second << ','
            << bytes / atomic.second / 1.0e9 << ',' << atomic.first << '\n';
  std::cout << "gpu_warp," << n << ',' << warp.second << ','
            << bytes / warp.second / 1.0e9 << ',' << warp.first << '\n';
  std::cout << "cub," << n << ',' << cub.second << ','
            << bytes / cub.second / 1.0e9 << ',' << cub.first << '\n';
  return EXIT_SUCCESS;
}
