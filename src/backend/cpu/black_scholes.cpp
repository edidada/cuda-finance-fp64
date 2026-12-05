#include "finance/pricing.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "finance/error.hpp"
#include "internal/numeric.hpp"

namespace finance {
namespace {

void validate_option(const EuropeanOption& option) {
  if (!(option.spot > 0.0)) {
    raise(ErrorCode::invalid_argument, "spot must be positive");
  }
  if (!(option.strike > 0.0)) {
    raise(ErrorCode::invalid_argument, "strike must be positive");
  }
  if (!(option.volatility >= 0.0)) {
    raise(ErrorCode::invalid_argument, "volatility must be non-negative");
  }
  if (!(option.maturity >= 0.0)) {
    raise(ErrorCode::invalid_argument, "maturity must be non-negative");
  }
}

Real intrinsic_value(const EuropeanOption& option) {
  const Real discounted_spot = option.spot * std::exp(-option.dividend_yield * option.maturity);
  const Real discounted_strike = option.strike * std::exp(-option.rate * option.maturity);
  if (option.type == OptionType::call) {
    return std::max(discounted_spot - discounted_strike, 0.0);
  }
  return std::max(discounted_strike - discounted_spot, 0.0);
}

}  // namespace

const char* to_string(OptionType type) noexcept {
  return type == OptionType::call ? "call" : "put";
}

OptionType option_type_from_string(const std::string& value) {
  if (value == "call" || value == "CALL" || value == "c") {
    return OptionType::call;
  }
  if (value == "put" || value == "PUT" || value == "p") {
    return OptionType::put;
  }
  raise(ErrorCode::invalid_argument,
        "unknown option type '" + value + "' (expected call or put)");
}

namespace cpu {

Real black_scholes_price(const EuropeanOption& option) {
  validate_option(option);

  const Real sqrt_t = std::sqrt(option.maturity);
  if (option.maturity == 0.0 || option.volatility == 0.0) {
    return intrinsic_value(option);
  }

  const Real sigma_sqrt_t = option.volatility * sqrt_t;
  const Real d1 = (std::log(option.spot / option.strike) +
                   (option.rate - option.dividend_yield +
                    0.5 * option.volatility * option.volatility) *
                       option.maturity) /
                  sigma_sqrt_t;
  const Real d2 = d1 - sigma_sqrt_t;

  const Real spot_term = option.spot * std::exp(-option.dividend_yield * option.maturity);
  const Real strike_term = option.strike * std::exp(-option.rate * option.maturity);

  if (option.type == OptionType::call) {
    return spot_term * detail::normal_cdf(d1) -
           strike_term * detail::normal_cdf(d2);
  }
  return strike_term * detail::normal_cdf(-d2) -
         spot_term * detail::normal_cdf(-d1);
}

Greeks black_scholes_greeks(const EuropeanOption& option) {
  validate_option(option);

  Greeks greeks;
  const Real sqrt_t = std::sqrt(option.maturity);
  if (option.maturity == 0.0 || option.volatility == 0.0) {
    const bool in_the_money =
        option.type == OptionType::call
            ? option.spot * std::exp(-option.dividend_yield * option.maturity) >
                  option.strike * std::exp(-option.rate * option.maturity)
            : option.spot * std::exp(-option.dividend_yield * option.maturity) <
                  option.strike * std::exp(-option.rate * option.maturity);
    greeks.delta = in_the_money ? (option.type == OptionType::call ? 1.0 : -1.0) : 0.0;
    return greeks;
  }

  const Real sigma_sqrt_t = option.volatility * sqrt_t;
  const Real d1 = (std::log(option.spot / option.strike) +
                   (option.rate - option.dividend_yield +
                    0.5 * option.volatility * option.volatility) *
                       option.maturity) /
                  sigma_sqrt_t;
  const Real d2 = d1 - sigma_sqrt_t;
  const Real pdf_d1 = detail::normal_pdf(d1);
  const Real spot_term = option.spot * std::exp(-option.dividend_yield * option.maturity);
  const Real strike_term = option.strike * std::exp(-option.rate * option.maturity);

  greeks.gamma = std::exp(-option.dividend_yield * option.maturity) * pdf_d1 /
                 (option.spot * sigma_sqrt_t);
  greeks.vega = spot_term * pdf_d1 * sqrt_t;

  if (option.type == OptionType::call) {
    greeks.delta = std::exp(-option.dividend_yield * option.maturity) *
                   detail::normal_cdf(d1);
    greeks.theta = -spot_term * pdf_d1 * option.volatility / (2.0 * sqrt_t) +
                   option.dividend_yield * spot_term * detail::normal_cdf(d1) -
                   option.rate * strike_term * detail::normal_cdf(d2);
    greeks.rho = option.strike * option.maturity *
                 std::exp(-option.rate * option.maturity) *
                 detail::normal_cdf(d2);
  } else {
    greeks.delta = -std::exp(-option.dividend_yield * option.maturity) *
                   detail::normal_cdf(-d1);
    greeks.theta = -spot_term * pdf_d1 * option.volatility / (2.0 * sqrt_t) -
                   option.dividend_yield * spot_term * detail::normal_cdf(-d1) +
                   option.rate * strike_term * detail::normal_cdf(-d2);
    greeks.rho = -option.strike * option.maturity *
                 std::exp(-option.rate * option.maturity) *
                 detail::normal_cdf(-d2);
  }
  return greeks;
}

Real implied_volatility(const EuropeanOption& option, Real market_price,
                        Real tolerance, int max_iterations) {
  validate_option(option);
  if (!(market_price > 0.0)) {
    raise(ErrorCode::invalid_argument, "market price must be positive");
  }
  if (!(tolerance > 0.0)) {
    raise(ErrorCode::invalid_argument, "tolerance must be positive");
  }
  if (max_iterations < 1) {
    raise(ErrorCode::invalid_argument, "max_iterations must be positive");
  }
  if (option.maturity == 0.0) {
    raise(ErrorCode::numerical_failure,
          "implied volatility is undefined for zero maturity");
  }

  EuropeanOption probe = option;
  const Real lower = 1.0e-8;
  const Real upper = 5.0;

  probe.volatility = lower;
  const Real price_lower = black_scholes_price(probe);
  probe.volatility = upper;
  const Real price_upper = black_scholes_price(probe);

  if (market_price < price_lower - tolerance ||
      market_price > price_upper + tolerance) {
    raise(ErrorCode::numerical_failure,
          "market price is outside the no-arbitrage volatility bounds");
  }

  Real low = lower;
  Real high = upper;
  Real volatility = 0.2;

  for (int iteration = 0; iteration < max_iterations; ++iteration) {
    probe.volatility = volatility;
    const Real model_price = black_scholes_price(probe);
    const Real difference = model_price - market_price;

    if (std::fabs(difference) <= tolerance) {
      return volatility;
    }

    if (difference > 0.0) {
      high = volatility;
    } else {
      low = volatility;
    }

    const Real vega = black_scholes_greeks(probe).vega;
    Real next = (vega > 1.0e-12) ? volatility - difference / vega
                                 : 0.5 * (low + high);

    // Keep Newton inside the bracket so the method cannot diverge.
    if (!(next > low && next < high)) {
      next = 0.5 * (low + high);
    }
    if (std::fabs(next - volatility) <= std::numeric_limits<Real>::epsilon()) {
      return next;
    }
    volatility = next;
  }

  raise(ErrorCode::numerical_failure,
        "implied volatility did not converge within " +
            std::to_string(max_iterations) + " iterations");
}

}  // namespace cpu
}  // namespace finance
