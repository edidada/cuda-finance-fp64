#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "finance/types.hpp"

namespace finance::detail {

inline Real normal_pdf(Real x) noexcept {
  return std::exp(-0.5 * x * x) / std::sqrt(two_pi());
}

/// Standard normal CDF based on erfc, accurate to near machine precision.
inline Real normal_cdf(Real x) noexcept {
  return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

/// Inverse standard normal CDF (Acklam's rational approximation), refined
/// with a single Halley step.
inline Real normal_quantile(Real p) {
  if (!(p > 0.0 && p < 1.0)) {
    throw std::invalid_argument("normal_quantile requires 0 < p < 1");
  }

  // Coefficients for the rational approximation.
  constexpr Real a1 = -3.969683028665376e+01;
  constexpr Real a2 = 2.209460984245205e+02;
  constexpr Real a3 = -2.759285104469687e+02;
  constexpr Real a4 = 1.383577518672690e+02;
  constexpr Real a5 = -3.066479806614716e+01;
  constexpr Real a6 = 2.506628277459239e+00;

  constexpr Real b1 = -5.447609879822406e+01;
  constexpr Real b2 = 1.615858368580409e+02;
  constexpr Real b3 = -1.556989798598866e+02;
  constexpr Real b4 = 6.680131188771972e+01;
  constexpr Real b5 = -1.328068155288572e+01;

  constexpr Real c1 = -7.784894002430293e-03;
  constexpr Real c2 = -3.223964580411365e-01;
  constexpr Real c3 = -2.400758277161838e+00;
  constexpr Real c4 = -2.549732539343734e+00;
  constexpr Real c5 = 4.374664141464968e+00;
  constexpr Real c6 = 2.938163982698783e+00;

  constexpr Real d1 = 7.784695709041462e-03;
  constexpr Real d2 = 3.224671290700398e-01;
  constexpr Real d3 = 2.445134137142996e+00;
  constexpr Real d4 = 3.754408661907416e+00;

  constexpr Real p_low = 0.02425;
  constexpr Real p_high = 1.0 - p_low;

  Real q = 0.0;
  Real x = 0.0;
  if (p < p_low) {
    q = std::sqrt(-2.0 * std::log(p));
    x = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
        ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
  } else if (p <= p_high) {
    q = p - 0.5;
    const Real r = q * q;
    x = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
        (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
  } else {
    q = std::sqrt(-2.0 * std::log(1.0 - p));
    x = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
        ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
  }

  // One Halley refinement step.
  const Real e = normal_cdf(x) - p;
  const Real u = e * std::sqrt(two_pi()) * std::exp(0.5 * x * x);
  return x - u / (1.0 + 0.5 * x * u);
}

inline Real clamp(Real value, Real low, Real high) noexcept {
  return std::max(low, std::min(high, value));
}

}  // namespace finance::detail
