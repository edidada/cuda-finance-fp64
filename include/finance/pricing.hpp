#pragma once

#include <cstddef>
#include <string>

#include "finance/types.hpp"

namespace finance {

enum class OptionType { call, put };

const char* to_string(OptionType type) noexcept;
OptionType option_type_from_string(const std::string& value);

/// European option under the Black-Scholes / Black-Scholes-Merton model.
/// Rates and volatility are annualised decimals. Maturity is in years.
struct EuropeanOption {
  Real spot = 100.0;
  Real strike = 100.0;
  Real rate = 0.0;
  Real volatility = 0.2;
  Real maturity = 1.0;
  Real dividend_yield = 0.0;
  OptionType type = OptionType::call;
};

struct Greeks {
  Real delta = 0.0;
  Real gamma = 0.0;
  /// Per 1.0 change of volatility (not per 1%).
  Real vega = 0.0;
  /// Per year (not per calendar day).
  Real theta = 0.0;
  /// Per 1.0 change of the risk free rate.
  Real rho = 0.0;
};

namespace cpu {

Real black_scholes_price(const EuropeanOption& option);
Greeks black_scholes_greeks(const EuropeanOption& option);

/// Recovers the implied volatility from a market price using Newton's method
/// with a bisection safeguard. Throws when no volatility in [1e-6, 5.0]
/// reproduces the price.
Real implied_volatility(const EuropeanOption& option, Real market_price,
                        Real tolerance = 1.0e-10, int max_iterations = 100);

}  // namespace cpu
}  // namespace finance
