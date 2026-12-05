#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "finance/error.hpp"
#include "finance/portfolio.hpp"

namespace {

constexpr std::size_t kAssets = 3;
constexpr std::size_t kObservations = 1000;

std::vector<std::vector<finance::Real>> synthetic_returns() {
  std::mt19937_64 engine(20260202);
  std::uniform_real_distribution<double> uniform(1.0e-12, 1.0);
  std::vector<std::vector<finance::Real>> returns(
      kAssets, std::vector<finance::Real>(kObservations, 0.0));
  const finance::Real loadings[kAssets][kAssets] = {
      {0.012, 0.000, 0.000},
      {0.008, 0.009, 0.000},
      {0.005, 0.004, 0.011},
  };

  for (std::size_t t = 0; t < kObservations; ++t) {
    finance::Real factors[kAssets];
    for (auto& factor : factors) {
      const double u1 = uniform(engine);
      const double u2 = uniform(engine);
      factor = std::sqrt(-2.0 * std::log(u1)) *
               std::cos(finance::two_pi() * u2);
    }
    for (std::size_t asset = 0; asset < kAssets; ++asset) {
      finance::Real value = 0.0003;
      for (std::size_t factor = 0; factor < kAssets; ++factor) {
        value += loadings[asset][factor] * factors[factor];
      }
      returns[asset][t] = value;
    }
  }
  return returns;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::vector<finance::Real> weights = {0.5, 0.3, 0.2};

    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      if (argument == "--weights" && index + 1 < argc) {
        weights.clear();
        const std::string list = argv[++index];
        std::size_t start = 0;
        while (start <= list.size()) {
          const std::size_t comma = list.find(',', start);
          const std::string token =
              list.substr(start, comma == std::string::npos
                                      ? std::string::npos
                                      : comma - start);
          weights.push_back(std::stod(token));
          if (comma == std::string::npos) {
            break;
          }
          start = comma + 1;
        }
      } else {
        throw std::invalid_argument(
            "usage: portfolio_cli [--weights w1,w2,w3]");
      }
    }

    if (weights.size() != kAssets) {
      throw std::invalid_argument("expected three portfolio weights");
    }

    const auto returns = synthetic_returns();
    const auto covariance = finance::cpu::sample_covariance(returns, true, 252.0);
    const auto series = finance::cpu::portfolio_returns(returns, weights);
    const auto variance =
        finance::cpu::portfolio_variance(weights, covariance);
    const auto volatility = finance::cpu::portfolio_volatility(weights, covariance);

    finance::Real mean = 0.0;
    for (const auto value : series) {
      mean += value;
    }
    mean /= static_cast<finance::Real>(series.size());

    std::cout << std::fixed << std::setprecision(8);
    std::cout << "annualized_covariance\n";
    for (const auto& row : covariance) {
      for (std::size_t column = 0; column < row.size(); ++column) {
        std::cout << row[column];
        if (column + 1 < row.size()) {
          std::cout << ',';
        }
      }
      std::cout << '\n';
    }
    std::cout << "weights";
    for (const auto weight : weights) {
      std::cout << ',' << weight;
    }
    std::cout << '\n';
    std::cout << "daily_mean_return," << mean << '\n';
    std::cout << "annualized_variance," << variance << '\n';
    std::cout << "annualized_volatility," << volatility << '\n';
    return EXIT_SUCCESS;
  } catch (const finance::FinanceError& error) {
    std::cerr << "error [" << finance::to_string(error.code()) << "]: "
              << error.what() << '\n';
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
  }
  return EXIT_FAILURE;
}
