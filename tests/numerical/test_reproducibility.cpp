#include "finance/monte_carlo.hpp"
#include "finance/pricing.hpp"

#include "finance_test.hpp"

int main() {
  using finance::EuropeanOption;

  EuropeanOption option;
  option.spot = 100.0;
  option.strike = 95.0;
  option.rate = 0.02;
  option.volatility = 0.3;
  option.maturity = 0.75;

  finance::monte_carlo::SimulationConfig config;
  config.paths = 50'000;
  config.steps = 64;
  config.seed = 987654321;
  config.antithetic = true;

  {
    const auto first = finance::monte_carlo::price_european(option, config);
    const auto second = finance::monte_carlo::price_european(option, config);
    FT_CHECK(first.price == second.price);
    FT_CHECK(first.standard_error == second.standard_error);
    FT_CHECK(first.variance == second.variance);
  }

  {
    // Different seeds must not produce bit-identical estimates.
    auto other = config;
    other.seed = config.seed + 1;
    const auto first = finance::monte_carlo::price_european(option, config);
    const auto second = finance::monte_carlo::price_european(option, other);
    FT_CHECK(first.price != second.price);
  }

  {
    // Analytic functions are pure and repeatable.
    const double a = finance::cpu::black_scholes_price(option);
    const double b = finance::cpu::black_scholes_price(option);
    FT_CHECK(a == b);

    const auto greeks_a = finance::cpu::black_scholes_greeks(option);
    const auto greeks_b = finance::cpu::black_scholes_greeks(option);
    FT_CHECK(greeks_a.delta == greeks_b.delta);
    FT_CHECK(greeks_a.gamma == greeks_b.gamma);
    FT_CHECK(greeks_a.vega == greeks_b.vega);
  }

  return finance_test::summary("test_reproducibility");
}
