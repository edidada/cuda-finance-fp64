#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "finance/types.hpp"

namespace finance {

/// Zero rate curve point. Maturity is expressed in years.
struct YieldCurvePoint {
  Real maturity = 0.0;
  Real rate = 0.0;
};

/// Piecewise linear zero curve with flat extrapolation.
class YieldCurve {
 public:
  YieldCurve() = default;
  explicit YieldCurve(std::vector<YieldCurvePoint> points);

  Real zero_rate(Real maturity) const;
  Real discount_factor(Real maturity) const;
  Real forward_rate(Real start, Real end) const;

  const std::vector<YieldCurvePoint>& points() const noexcept { return points_; }
  bool empty() const noexcept { return points_.empty(); }

 private:
  std::vector<YieldCurvePoint> points_;
};

struct MarketSnapshot {
  std::string as_of;
  std::vector<std::string> symbols;
  std::vector<Real> spots;

  std::size_t size() const noexcept { return symbols.size(); }
  Real spot(const std::string& symbol) const;
  bool contains(const std::string& symbol) const;
  void validate() const;
};

/// Reads a numeric column from a CSV file. The first row is treated as a
/// header when `has_header` is true. Throws FinanceError on parse failures.
std::vector<Real> read_csv_column(const std::string& path,
                                  const std::string& column,
                                  bool has_header = true);

}  // namespace finance
