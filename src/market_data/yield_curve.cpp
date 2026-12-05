#include "finance/market_data.hpp"

#include <algorithm>
#include <cmath>

#include "finance/error.hpp"

namespace finance {

YieldCurve::YieldCurve(std::vector<YieldCurvePoint> points)
    : points_(std::move(points)) {
  if (points_.empty()) {
    raise(ErrorCode::invalid_argument, "yield curve must contain at least one point");
  }
  for (const auto& point : points_) {
    if (!(point.maturity >= 0.0) || !std::isfinite(point.maturity)) {
      raise(ErrorCode::invalid_argument, "yield curve maturities must be finite and non-negative");
    }
    if (!std::isfinite(point.rate)) {
      raise(ErrorCode::invalid_argument, "yield curve rates must be finite");
    }
  }
  std::sort(points_.begin(), points_.end(),
            [](const YieldCurvePoint& lhs, const YieldCurvePoint& rhs) {
              return lhs.maturity < rhs.maturity;
            });
  for (std::size_t index = 1; index < points_.size(); ++index) {
    if (points_[index].maturity == points_[index - 1].maturity) {
      raise(ErrorCode::invalid_argument,
            "yield curve contains duplicate maturities");
    }
  }
}

Real YieldCurve::zero_rate(Real maturity) const {
  if (points_.empty()) {
    raise(ErrorCode::configuration_error, "yield curve is empty");
  }
  if (!(maturity >= 0.0)) {
    raise(ErrorCode::invalid_argument, "maturity must be non-negative");
  }
  if (maturity <= points_.front().maturity) {
    return points_.front().rate;
  }
  if (maturity >= points_.back().maturity) {
    return points_.back().rate;
  }

  const auto upper = std::upper_bound(
      points_.begin(), points_.end(), maturity,
      [](Real value, const YieldCurvePoint& point) {
        return value < point.maturity;
      });
  const auto lower = upper - 1;
  const Real weight =
      (maturity - lower->maturity) / (upper->maturity - lower->maturity);
  return lower->rate + weight * (upper->rate - lower->rate);
}

Real YieldCurve::discount_factor(Real maturity) const {
  return std::exp(-zero_rate(maturity) * maturity);
}

Real YieldCurve::forward_rate(Real start, Real end) const {
  if (!(end > start) || start < 0.0) {
    raise(ErrorCode::invalid_argument,
          "forward_rate requires 0 <= start < end");
  }
  const Real start_discount = discount_factor(start);
  const Real end_discount = discount_factor(end);
  return std::log(start_discount / end_discount) / (end - start);
}

}  // namespace finance
