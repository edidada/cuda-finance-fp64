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

  constexpr std::size_t kElements = std::size_t{1} << 26;  // 64M doubles
  std::vector<finance::Real> a(kElements, 1.0);
  std::vector<finance::Real> b(kElements, 2.0);
  std::vector<finance::Real> out(kElements, 0.0);

  finance::cuda::vector_add(a.data(), b.data(), out.data(), kElements);

  constexpr int kRuns = 5;
  const auto start = std::chrono::steady_clock::now();
  for (int run = 0; run < kRuns; ++run) {
    finance::cuda::vector_add(a.data(), b.data(), out.data(), kElements);
  }
  const auto end = std::chrono::steady_clock::now();

  const double seconds = std::chrono::duration<double>(end - start).count() / kRuns;
  const double bytes = 3.0 * static_cast<double>(kElements) * sizeof(finance::Real);
  const double gigabytes_per_second = bytes / seconds / 1.0e9;

  std::cout << std::fixed << std::setprecision(3);
  std::cout << "benchmark,elements,seconds,gb_per_second,checksum\n";
  std::cout << "vector_add_fp64," << kElements << ',' << seconds << ','
            << gigabytes_per_second << ',' << out[0] << '\n';
  return EXIT_SUCCESS;
}
