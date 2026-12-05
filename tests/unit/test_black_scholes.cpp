#include "finance/pricing.hpp"

#include <algorithm>
#include <cmath>

#include "finance_test.hpp"

int main() {
  using finance::EuropeanOption;
  using finance::OptionType;
  using namespace finance::cpu;

  EuropeanOption call;
  call.spot = 100.0;
  call.strike = 100.0;
  call.rate = 0.05;
  call.volatility = 0.2;
  call.maturity = 1.0;
  call.dividend_yield = 0.0;
  call.type = OptionType::call;

  EuropeanOption put = call;
  put.type = OptionType::put;

  {
    const double expected_call = 10.450583572185565;
    const double expected_put = 5.573526022256971;
    FT_CHECK_NEAR(expected_call, black_scholes_price(call), 1e-10);
    FT_CHECK_NEAR(expected_put, black_scholes_price(put), 1e-10);
  }

  {
    const auto greeks = black_scholes_greeks(call);
    FT_CHECK_NEAR(0.6368306511756191, greeks.delta, 1e-10);
    FT_CHECK_NEAR(0.0187620173458469, greeks.gamma, 1e-10);
    FT_CHECK_NEAR(37.52403469169379, greeks.vega, 1e-9);
    FT_CHECK_NEAR(-6.4140275464382, greeks.theta, 1e-9);
    FT_CHECK_NEAR(53.2325, greeks.rho, 1e-4);

    const auto put_greeks = black_scholes_greeks(put);
    FT_CHECK_NEAR(greeks.gamma, put_greeks.gamma, 1e-12);
    FT_CHECK_NEAR(greeks.vega, put_greeks.vega, 1e-12);
    FT_CHECK_NEAR(greeks.delta - 1.0, put_greeks.delta, 1e-10);
  }

  {
    // Put-call parity: C - P = S e^{-qT} - K e^{-rT}.
    const double lhs = black_scholes_price(call) - black_scholes_price(put);
    const double rhs = call.spot * std::exp(-call.dividend_yield * call.maturity) -
                       call.strike * std::exp(-call.rate * call.maturity);
    FT_CHECK_NEAR(rhs, lhs, 1e-11);
  }

  {
    const double price = black_scholes_price(call);
    const double recovered = implied_volatility(call, price);
    FT_CHECK_NEAR(call.volatility, recovered, 1e-8);
  }

  {
    EuropeanOption zero_vol = call;
    zero_vol.volatility = 0.0;
    const double expected =
        std::max(zero_vol.spot * std::exp(-zero_vol.dividend_yield * zero_vol.maturity) -
                     zero_vol.strike * std::exp(-zero_vol.rate * zero_vol.maturity),
                 0.0);
    FT_CHECK_NEAR(expected, black_scholes_price(zero_vol), 1e-12);
  }

  {
    EuropeanOption invalid = call;
    invalid.strike = -1.0;
    FT_CHECK_THROWS(black_scholes_price(invalid));
    FT_CHECK_THROWS(implied_volatility(call, -5.0));
    FT_CHECK_THROWS(implied_volatility(call, 1000.0));
  }

  return finance_test::summary("test_black_scholes");
}
