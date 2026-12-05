#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>

#include "finance/pricing.hpp"

int main() {
  finance::EuropeanOption option;
  option.spot = 100.0;
  option.strike = 100.0;
  option.rate = 0.05;
  option.volatility = 0.2;
  option.maturity = 1.0;

  constexpr int kIterations = 2'000'000;
  finance::Real sink = 0.0;

  const auto start = std::chrono::steady_clock::now();
  for (int index = 0; index < kIterations; ++index) {
    option.spot = 80.0 + static_cast<finance::Real>(index % 40);
    sink += finance::cpu::black_scholes_price(option);
  }
  const auto end = std::chrono::steady_clock::now();

  const double seconds =
      std::chrono::duration<double>(end - start).count();
  const double options_per_second = kIterations / seconds;

  std::cout << std::fixed << std::setprecision(3);
  std::cout << "benchmark,iterations,seconds,options_per_second,checksum\n";
  std::cout << "black_scholes_cpu," << kIterations << ',' << seconds << ','
            << options_per_second << ',' << sink << '\n';
  return EXIT_SUCCESS;
}
