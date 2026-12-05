#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace finance {

/// All financial quantities are computed in IEEE-754 binary64 (FP64).
using Real = double;

/// Signed index type used for matrix / vector extents.
using Index = std::int64_t;

inline constexpr Real kMachineEpsilon = std::numeric_limits<Real>::epsilon();
inline constexpr Real kDefaultTolerance = 1.0e-10;

constexpr Real pi() noexcept {
  return 3.141592653589793238462643383279502884;
}

constexpr Real two_pi() noexcept {
  return 6.283185307179586476925286766559005768;
}

inline bool nearly_equal(Real a, Real b, Real tolerance = kDefaultTolerance) noexcept {
  const Real diff = std::fabs(a - b);
  const Real scale = std::fmax(1.0, std::fmax(std::fabs(a), std::fabs(b)));
  return diff <= tolerance * scale;
}

inline bool is_finite(Real value) noexcept {
  return std::isfinite(value);
}

}  // namespace finance
