#include "finance/portfolio.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

#include "finance/error.hpp"

namespace finance::cpu {
namespace {

void validate_returns(const std::vector<std::vector<Real>>& asset_returns) {
  if (asset_returns.empty()) {
    raise(ErrorCode::invalid_argument, "asset_returns must not be empty");
  }
  const std::size_t observations = asset_returns.front().size();
  if (observations == 0) {
    raise(ErrorCode::invalid_argument, "return series must not be empty");
  }
  for (const auto& series : asset_returns) {
    if (series.size() != observations) {
      raise(ErrorCode::invalid_argument,
            "all asset return series must have the same length");
    }
  }
}

void validate_weights(const std::vector<Real>& weights, std::size_t assets) {
  if (weights.size() != assets) {
    raise(ErrorCode::invalid_argument,
          "weights size does not match the number of assets");
  }
  for (const Real weight : weights) {
    if (!std::isfinite(weight)) {
      raise(ErrorCode::invalid_argument, "weights must be finite");
    }
  }
}

}  // namespace

std::vector<Real> portfolio_returns(
    const std::vector<std::vector<Real>>& asset_returns,
    const std::vector<Real>& weights) {
  validate_returns(asset_returns);
  validate_weights(weights, asset_returns.size());

  const std::size_t observations = asset_returns.front().size();
  std::vector<Real> result(observations, 0.0);
  for (std::size_t asset = 0; asset < asset_returns.size(); ++asset) {
    for (std::size_t t = 0; t < observations; ++t) {
      result[t] += weights[asset] * asset_returns[asset][t];
    }
  }
  return result;
}

std::vector<std::vector<Real>> sample_covariance(
    const std::vector<std::vector<Real>>& asset_returns, bool annualize,
    Real periods_per_year) {
  validate_returns(asset_returns);
  const std::size_t assets = asset_returns.size();
  const std::size_t observations = asset_returns.front().size();
  if (observations < 2) {
    raise(ErrorCode::invalid_argument,
          "at least two observations are required for a sample covariance");
  }
  if (annualize && !(periods_per_year > 0.0)) {
    raise(ErrorCode::invalid_argument, "periods_per_year must be positive");
  }

  std::vector<Real> means(assets, 0.0);
  for (std::size_t asset = 0; asset < assets; ++asset) {
    Real total = 0.0;
    for (const Real value : asset_returns[asset]) {
      total += value;
    }
    means[asset] = total / static_cast<Real>(observations);
  }

  std::vector<std::vector<Real>> covariance(assets,
                                            std::vector<Real>(assets, 0.0));
  const Real scale = annualize ? periods_per_year : 1.0;
  const Real denominator = static_cast<Real>(observations - 1);

  for (std::size_t i = 0; i < assets; ++i) {
    for (std::size_t j = i; j < assets; ++j) {
      Real total = 0.0;
      for (std::size_t t = 0; t < observations; ++t) {
        total += (asset_returns[i][t] - means[i]) *
                 (asset_returns[j][t] - means[j]);
      }
      const Real value = scale * total / denominator;
      covariance[i][j] = value;
      covariance[j][i] = value;
    }
  }
  return covariance;
}

Real portfolio_variance(const std::vector<Real>& weights,
                        const std::vector<std::vector<Real>>& covariance) {
  if (covariance.empty()) {
    raise(ErrorCode::invalid_argument, "covariance must not be empty");
  }
  if (covariance.size() != covariance.front().size()) {
    raise(ErrorCode::invalid_argument, "covariance must be square");
  }
  validate_weights(weights, covariance.size());

  Real variance = 0.0;
  for (std::size_t i = 0; i < weights.size(); ++i) {
    for (std::size_t j = 0; j < weights.size(); ++j) {
      variance += weights[i] * covariance[i][j] * weights[j];
    }
  }
  return variance;
}

Real portfolio_volatility(const std::vector<Real>& weights,
                          const std::vector<std::vector<Real>>& covariance) {
  const Real variance = portfolio_variance(weights, covariance);
  if (variance < 0.0) {
    raise(ErrorCode::numerical_failure,
          "covariance produced a negative portfolio variance");
  }
  return std::sqrt(variance);
}

}  // namespace finance::cpu
