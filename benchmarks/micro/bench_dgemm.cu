#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

#include "finance/cuda.hpp"

int main() {
  if (!finance::cuda::available()) {
    std::cerr << "no CUDA device detected\n";
    return EXIT_SUCCESS;
  }

  constexpr std::size_t n = 2048;
  std::vector<finance::Real> a(n * n, 1.0);
  std::vector<finance::Real> b(n * n, 2.0);
  std::vector<finance::Real> c(n * n, 0.0);

  finance::cuda::gemm(a.data(), b.data(), c.data(), n, n, n);

  constexpr int kRuns = 5;
  const auto start = std::chrono::steady_clock::now();
  for (int run = 0; run < kRuns; ++run) {
    finance::cuda::gemm(a.data(), b.data(), c.data(), n, n, n);
  }
  const auto end = std::chrono::steady_clock::now();

  const double seconds = std::chrono::duration<double>(end - start).count() / kRuns;
  const double flops = 2.0 * static_cast<double>(n) * n * n;
  const double gflops = flops / seconds / 1.0e9;

  std::cout << std::fixed << std::setprecision(3);
  std::cout << "benchmark,size,seconds,gflops,checksum\n";
  std::cout << "cublas_dgemm," << n << ',' << seconds << ',' << gflops << ','
            << c[0] << '\n';
  return EXIT_SUCCESS;
}
