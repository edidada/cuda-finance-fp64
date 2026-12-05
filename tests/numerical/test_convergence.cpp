#include "finance/monte_carlo.hpp"
#include "finance/pricing.hpp"

#include <cmath>

#include "finance_test.hpp"

int main() {
  using finance::EuropeanOption;
  using finance::OptionType;
  using namespace finance::monte_carlo;

  EuropeanOption option;
  option.spot = 100.0;
  option.strike = 105.0;
  option.rate = 0.03;
  option.volatility = 0.25;
  option.maturity = 1.5;
  option.type = OptionType::call;

  {
    // Implied volatility recovers the input for a range of volatilities.
    for (const double volatility : {0.05, 0.1, 0.2, 0.4, 0.8, 1.5}) {
      EuropeanOption probe = option;
      probe.volatility = volatility;
      const double price = finance::cpu::black_scholes_price(probe);
      const double recovered =
          finance::cpu::implied_volatility(probe, price, 1.0e-12, 200);
      FT_CHECK_NEAR(volatility, recovered, 1e-8);
    }
  }

  {
    // Monte Carlo standard error scales roughly with 1 / sqrt(paths).
    SimulationConfig small_config;
    small_config.paths = 25'000;
    small_config.steps = 16;
    small_config.seed = 777;

    SimulationConfig large_config = small_config;
    large_config.paths = 100'000;

    const auto small_result = price_european(option, small_config);
    const auto large_result = price_european(option, large_config);

    FT_CHECK(large_result.standard_error < small_result.standard_error);
    const double ratio = large_result.standard_error / small_result.standard_error;
    FT_CHECK(ratio > 0.35 && ratio < 0.75);

    const double analytic = finance::cpu::black_scholes_price(option);
    FT_CHECK(std::fabs(large_result.price - analytic) <
             4.0 * large_result.standard_error + 0.01);
  }

  {
    // More simulation steps for a GBM should not introduce a systematic bias:
    // the terminal distribution is exact under the log-Euler scheme.
    SimulationConfig one_step;
    one_step.paths = 80'000;
    one_step.steps = 1;
    one_step.seed = 11;

    SimulationConfig many_steps = one_step;
    many_steps.steps = 256;
    many_steps.seed = 11;

    const auto short_run = price_european(option, one_step);
    const auto long_run = price_european(option, many_steps);

    const double analytic = finance::cpu::black_scholes_price(option);
    FT_CHECK(std::fabs(short_run.price - analytic) <
             3.0 * short_run.standard_error + 0.02);
    FT_CHECK(std::fabs(long_run.price - analytic) <
             3.0 * long_run.standard_error + 0.02);
  }

  return finance_test::summary("test_convergence");
}
