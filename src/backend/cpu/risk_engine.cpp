#include "finance/risk.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "finance/error.hpp"
#include "internal/numeric.hpp"

namespace finance::cpu {
namespace {

void validate_inputs(const std::vector<Real>& returns, Real confidence) {
  if (returns.empty()) {
    raise(ErrorCode::invalid_argument, "returns must not be empty");
  }
  if (!(confidence > 0.0 && confidence < 1.0)) {
    raise(ErrorCode::invalid_argument, "confidence must be in (0, 1)");
  }
}

Real quantile(std::vector<Real> sorted, Real probability) {
  if (sorted.size() == 1) {
    return sorted.front();
  }
  std::sort(sorted.begin(), sorted.end());
  const Real position = probability * static_cast<Real>(sorted.size() - 1);
  const auto lower = static_cast<std::size_t>(std::floor(position));
  const auto upper = std::min(lower + 1, sorted.size() - 1);
  const Real fraction = position - static_cast<Real>(lower);
  return sorted[lower] * (1.0 - fraction) + sorted[upper] * fraction;
}

}  // namespace

Real historical_var(const std::vector<Real>& returns, Real confidence) {
  validate_inputs(returns, confidence);
  const Real cutoff = quantile(returns, 1.0 - confidence);
  return -cutoff;
}

Real historical_expected_shortfall(const std::vector<Real>& returns,
                                   Real confidence) {
  validate_inputs(returns, confidence);
  const Real cutoff = quantile(returns, 1.0 - confidence);

  Real total = 0.0;
  std::size_t count = 0;
  for (const Real value : returns) {
    if (value <= cutoff) {
      total += value;
      ++count;
    }
  }
  if (count == 0) {
    return -cutoff;
  }
  return -(total / static_cast<Real>(count));
}

Real parametric_var(Real mean, Real standard_deviation, Real confidence) {
  if (!(confidence > 0.0 && confidence < 1.0)) {
    raise(ErrorCode::invalid_argument, "confidence must be in (0, 1)");
  }
  if (!(standard_deviation >= 0.0)) {
    raise(ErrorCode::invalid_argument, "standard deviation must be non-negative");
  }
  const Real z = detail::normal_quantile(1.0 - confidence);
  return -(mean + standard_deviation * z);
}

Real parametric_expected_shortfall(Real mean, Real standard_deviation,
                                   Real confidence) {
  if (!(confidence > 0.0 && confidence < 1.0)) {
    raise(ErrorCode::invalid_argument, "confidence must be in (0, 1)");
  }
  if (!(standard_deviation >= 0.0)) {
    raise(ErrorCode::invalid_argument, "standard deviation must be non-negative");
  }
  const Real alpha = 1.0 - confidence;
  const Real z = detail::normal_quantile(alpha);
  return -mean + standard_deviation * detail::normal_pdf(z) / alpha;
}

}  // namespace finance::cpu
