#include "finance/monte_carlo.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "finance/error.hpp"

namespace finance::monte_carlo {
namespace {

constexpr Real kTwoPow53Inverse = 1.0 / 9007199254740992.0;

Real uniform_open_half(std::mt19937_64& engine) {
  // 53 random bits mapped to (0, 1].
  Real value = static_cast<Real>(engine() >> 11U) * kTwoPow53Inverse;
  if (value <= 0.0) {
    value = kTwoPow53Inverse;
  }
  return value;
}

Real standard_normal(std::mt19937_64& engine) {
  // Box-Muller, deterministic across standard library implementations.
  const Real u1 = uniform_open_half(engine);
  const Real u2 = uniform_open_half(engine);
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(two_pi() * u2);
}

Real payoff(const EuropeanOption& option, Real terminal_spot) {
  if (option.type == OptionType::call) {
    return std::max(terminal_spot - option.strike, 0.0);
  }
  return std::max(option.strike - terminal_spot, 0.0);
}

void validate(const EuropeanOption& option, const SimulationConfig& config) {
  if (!(option.spot > 0.0) || !(option.strike > 0.0)) {
    raise(ErrorCode::invalid_argument, "spot and strike must be positive");
  }
  if (!(option.volatility >= 0.0)) {
    raise(ErrorCode::invalid_argument, "volatility must be non-negative");
  }
  if (!(option.maturity > 0.0)) {
    raise(ErrorCode::invalid_argument, "maturity must be positive");
  }
  if (config.paths < 2) {
    raise(ErrorCode::invalid_argument, "at least two paths are required");
  }
  if (config.steps < 1) {
    raise(ErrorCode::invalid_argument, "steps must be at least one");
  }
}

}  // namespace

SimulationResult price_european(const EuropeanOption& option,
                                const SimulationConfig& config) {
  validate(option, config);

  const Real dt = option.maturity / static_cast<Real>(config.steps);
  const Real drift = (option.rate - option.dividend_yield -
                      0.5 * option.volatility * option.volatility) *
                     dt;
  const Real diffusion = option.volatility * std::sqrt(dt);
  const Real discount = std::exp(-option.rate * option.maturity);

  std::mt19937_64 engine(config.seed);
  const std::size_t path_count = config.antithetic
                                     ? ((config.paths + 1) / 2) * 2
                                     : config.paths;

  Real mean = 0.0;
  Real m2 = 0.0;
  std::size_t sample_count = 0;

  const auto accumulate = [&](Real discounted_payoff) {
    ++sample_count;
    const Real delta = discounted_payoff - mean;
    mean += delta / static_cast<Real>(sample_count);
    m2 += delta * (discounted_payoff - mean);
  };

  for (std::size_t path = 0; path < path_count;
       path += config.antithetic ? 2 : 1) {
    Real positive_spot = option.spot;
    Real negative_spot = option.spot;

    for (std::size_t step = 0; step < config.steps; ++step) {
      const Real z = standard_normal(engine);
      positive_spot *= std::exp(drift + diffusion * z);
      if (config.antithetic) {
        negative_spot *= std::exp(drift - diffusion * z);
      }
    }

    accumulate(discount * payoff(option, positive_spot));
    if (config.antithetic) {
      accumulate(discount * payoff(option, negative_spot));
    }
  }

  SimulationResult result;
  result.paths = sample_count;
  result.mean_payoff = mean;
  result.price = mean;
  result.variance = sample_count > 1
                        ? m2 / static_cast<Real>(sample_count - 1)
                        : 0.0;
  result.standard_error =
      std::sqrt(result.variance / static_cast<Real>(sample_count));
  return result;
}

}  // namespace finance::monte_carlo
