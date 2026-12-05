#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "finance/error.hpp"
#include "finance/market_data.hpp"
#include "finance/risk.hpp"

namespace {

std::vector<finance::Real> synthetic_returns() {
  std::mt19937_64 engine(20260101);
  std::uniform_real_distribution<double> uniform(1.0e-12, 1.0);
  std::vector<finance::Real> returns;
  returns.reserve(5000);
  for (int index = 0; index < 5000; ++index) {
    const double u1 = uniform(engine);
    const double u2 = uniform(engine);
    const double z =
        std::sqrt(-2.0 * std::log(u1)) * std::cos(finance::two_pi() * u2);
    returns.push_back(0.0004 + 0.011 * z);
  }
  return returns;
}

void report(const std::vector<finance::Real>& returns,
            const std::string& label) {
  std::cout << std::fixed << std::setprecision(8);
  std::cout << "dataset," << label << ",observations," << returns.size()
            << '\n';
  for (const finance::Real confidence : {0.95, 0.99}) {
    std::cout << "confidence," << confidence
              << ",historical_var," << finance::cpu::historical_var(returns, confidence)
              << ",historical_es,"
              << finance::cpu::historical_expected_shortfall(returns, confidence)
              << '\n';
  }

  finance::Real mean = 0.0;
  for (const auto value : returns) {
    mean += value;
  }
  mean /= static_cast<finance::Real>(returns.size());

  finance::Real variance = 0.0;
  for (const auto value : returns) {
    variance += (value - mean) * (value - mean);
  }
  variance /= static_cast<finance::Real>(returns.size() - 1);
  const finance::Real deviation = std::sqrt(variance);

  for (const finance::Real confidence : {0.95, 0.99}) {
    std::cout << "confidence," << confidence
              << ",parametric_var,"
              << finance::cpu::parametric_var(mean, deviation, confidence)
              << ",parametric_es,"
              << finance::cpu::parametric_expected_shortfall(mean, deviation,
                                                             confidence)
              << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string csv_path;
    std::string column = "return";
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      if (argument == "--csv" && index + 1 < argc) {
        csv_path = argv[++index];
      } else if (argument == "--column" && index + 1 < argc) {
        column = argv[++index];
      } else {
        throw std::invalid_argument("usage: risk_cli [--csv file] [--column name]");
      }
    }

    if (csv_path.empty()) {
      report(synthetic_returns(), "synthetic");
    } else {
      report(finance::read_csv_column(csv_path, column), csv_path);
    }
    return EXIT_SUCCESS;
  } catch (const finance::FinanceError& error) {
    std::cerr << "error [" << finance::to_string(error.code()) << "]: "
              << error.what() << '\n';
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
  }
  return EXIT_FAILURE;
}
