#pragma once

#include <cstddef>
#include <vector>

#include "finance/types.hpp"

namespace finance::cpu {

/// Weighted portfolio return series from per-asset return series.
/// `asset_returns[asset][observation]`.
std::vector<Real> portfolio_returns(
    const std::vector<std::vector<Real>>& asset_returns,
    const std::vector<Real>& weights);

/// Sample covariance matrix of the asset return series.
/// `asset_returns[asset][observation]`, result is (assets x assets).
std::vector<std::vector<Real>> sample_covariance(
    const std::vector<std::vector<Real>>& asset_returns,
    bool annualize = false, Real periods_per_year = 252.0);

/// w^T * covariance * w.
Real portfolio_variance(const std::vector<Real>& weights,
                        const std::vector<std::vector<Real>>& covariance);

Real portfolio_volatility(const std::vector<Real>& weights,
                          const std::vector<std::vector<Real>>& covariance);

}  // namespace finance::cpu
