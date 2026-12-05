#pragma once

#include <cstddef>
#include <cstdint>

#include "finance/pricing.hpp"
#include "finance/types.hpp"

namespace finance::monte_carlo {

struct SimulationConfig {
  std::size_t paths = 100'000;
  std::size_t steps = 64;
  std::uint64_t seed = 42;
  /// Pair each path with an antithetic path using -Z.
  bool antithetic = false;
};

struct SimulationResult {
  Real price = 0.0;
  Real standard_error = 0.0;
  Real mean_payoff = 0.0;
  Real variance = 0.0;
  std::size_t paths = 0;
};

/// Prices a European option by simulating GBM paths with a log-Euler scheme.
/// The sampler is a deterministic Box-Muller transform on top of
/// std::mt19937_64, so results are reproducible across platforms.
SimulationResult price_european(const EuropeanOption& option,
                                const SimulationConfig& config = {});

}  // namespace finance::monte_carlo
