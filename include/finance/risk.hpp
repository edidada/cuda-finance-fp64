#pragma once

#include <cstddef>
#include <vector>

#include "finance/types.hpp"

namespace finance::cpu {

/// Historical Value-at-Risk as a positive loss fraction (e.g. 0.032 == 3.2%).
/// `confidence` must be in (0, 1); 0.95 means the 95% quantile of losses.
Real historical_var(const std::vector<Real>& returns, Real confidence);

/// Historical Expected Shortfall (mean loss beyond the VaR quantile).
Real historical_expected_shortfall(const std::vector<Real>& returns,
                                   Real confidence);

/// Parametric (variance-covariance) VaR for normally distributed returns.
Real parametric_var(Real mean, Real standard_deviation, Real confidence);

/// Parametric Expected Shortfall for normally distributed returns.
Real parametric_expected_shortfall(Real mean, Real standard_deviation,
                                   Real confidence);

}  // namespace finance::cpu
