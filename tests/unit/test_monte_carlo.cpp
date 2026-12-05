#include "finance/monte_carlo.hpp"

#include <cmath>

#include "finance/pricing.hpp"
#include "finance_test.hpp"

int main() {
  using finance::EuropeanOption;
  using finance::OptionType;

  EuropeanOption option;
  option.spot = 100.0;
  option.strike = 100.0;
  option.rate = 0.05;
  option.volatility = 0.2;
  option.maturity = 1.0;
  option.type = OptionType::call;

  finance::monte_carlo::SimulationConfig config;
  config.paths = 200'000;
  config.steps = 32;
  config.seed = 12345;
  config.antithetic = true;

  const auto result = finance::monte_carlo::price_european(option, config);
  const double analytic = finance::cpu::black_scholes_price(option);

  {
    FT_CHECK(result.paths == 200'000);
    FT_CHECK(result.variance > 0.0);
    FT_CHECK(result.standard_error > 0.0);

    const double z_score = std::fabs(result.price - analytic) /
                           result.standard_error;
    FT_CHECK(z_score < 4.0);
    FT_CHECK_NEAR(analytic, result.price, 0.05);
  }

  {
    const auto again = finance::monte_carlo::price_european(option, config);
    FT_CHECK(result.price == again.price);
    FT_CHECK(result.standard_error == again.standard_error);

    auto different = config;
    different.seed += 1;
    const auto other = finance::monte_carlo::price_european(option, different);
    FT_CHECK(result.price != other.price);
  }

  {
    // Put-call symmetry through the same engine.
    auto put = option;
    put.type = OptionType::put;
    const auto put_result = finance::monte_carlo::price_european(put, config);
    const double put_analytic = finance::cpu::black_scholes_price(put);
    FT_CHECK_NEAR(put_analytic, put_result.price, 0.05);
  }

  {
    auto invalid = config;
    invalid.paths = 1;
    FT_CHECK_THROWS(finance::monte_carlo::price_european(option, invalid));

    auto zero_steps = config;
    zero_steps.steps = 0;
    FT_CHECK_THROWS(finance::monte_carlo::price_european(option, zero_steps));
  }

  return finance_test::summary("test_monte_carlo");
}
