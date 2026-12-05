#include "finance/portfolio.hpp"

#include <cmath>
#include <vector>

#include "finance_test.hpp"

int main() {
  using finance::Real;
  using namespace finance::cpu;

  const std::vector<std::vector<Real>> returns = {
      {0.01, -0.02, 0.03, 0.00, 0.01},
      {-0.01, 0.02, -0.01, 0.03, 0.00},
      {0.02, 0.01, -0.02, 0.01, 0.02},
  };

  {
    const std::vector<Real> weights = {0.5, 0.3, 0.2};
    const auto series = portfolio_returns(returns, weights);
    FT_CHECK(series.size() == 5);
    for (std::size_t t = 0; t < series.size(); ++t) {
      const Real expected = weights[0] * returns[0][t] +
                            weights[1] * returns[1][t] +
                            weights[2] * returns[2][t];
      FT_CHECK_NEAR(expected, series[t], 1e-15);
    }
  }

  {
    const auto covariance = sample_covariance(returns);
    FT_CHECK(covariance.size() == 3);
    for (std::size_t i = 0; i < 3; ++i) {
      FT_CHECK(covariance[i].size() == 3);
      for (std::size_t j = 0; j < 3; ++j) {
        FT_CHECK_NEAR(covariance[i][j], covariance[j][i], 1e-15);
      }
      FT_CHECK(covariance[i][i] > 0.0);
    }

    const std::vector<Real> weights = {0.5, 0.3, 0.2};
    const Real variance = portfolio_variance(weights, covariance);
    const Real volatility = portfolio_volatility(weights, covariance);
    FT_CHECK(variance > 0.0);
    FT_CHECK_NEAR(std::sqrt(variance), volatility, 1e-15);
  }

  {
    const auto annualized = sample_covariance(returns, true, 252.0);
    const auto daily = sample_covariance(returns, false);
    FT_CHECK_NEAR(252.0 * daily[0][0], annualized[0][0], 1e-12);
  }

  {
    FT_CHECK_THROWS(portfolio_returns(returns, {0.5, 0.5}));
    FT_CHECK_THROWS(sample_covariance({{0.01}}));
    FT_CHECK_THROWS(portfolio_variance({1.0}, {{1.0, 2.0}, {3.0, 4.0}}));
  }

  return finance_test::summary("test_portfolio");
}
