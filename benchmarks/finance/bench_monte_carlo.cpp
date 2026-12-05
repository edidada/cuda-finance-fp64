#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

#include "finance/monte_carlo.hpp"
#include "finance/pricing.hpp"

int main() {
  finance::EuropeanOption option;
  option.spot = 100.0;
  option.strike = 100.0;
  option.rate = 0.05;
  option.volatility = 0.2;
  option.maturity = 1.0;

  finance::monte_carlo::SimulationConfig config;
  config.paths = 1'000'000;
  config.steps = 32;
  config.seed = 20260101;
  config.antithetic = false;

  const auto start = std::chrono::steady_clock::now();
  const auto result = finance::monte_carlo::price_european(option, config);
  const auto end = std::chrono::steady_clock::now();

  const double seconds = std::chrono::duration<double>(end - start).count();
  const double paths_per_second = static_cast<double>(result.paths) / seconds;
  const double analytic = finance::cpu::black_scholes_price(option);

  std::cout << std::fixed << std::setprecision(6);
  std::cout << "benchmark,paths,steps,seconds,paths_per_second,price,"
               "std_error,analytic,abs_error\n";
  std::cout << "monte_carlo_cpu," << result.paths << ',' << config.steps << ','
            << seconds << ',' << paths_per_second << ',' << result.price << ','
            << result.standard_error << ',' << analytic << ','
            << std::fabs(result.price - analytic) << '\n';
  return EXIT_SUCCESS;
}
