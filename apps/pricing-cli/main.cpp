#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>

#include "finance/error.hpp"
#include "finance/monte_carlo.hpp"
#include "finance/pricing.hpp"

namespace {

std::map<std::string, std::string> parse_arguments(int argc, char** argv) {
  std::map<std::string, std::string> arguments;
  for (int index = 1; index < argc; ++index) {
    const std::string key = argv[index];
    if (key.rfind("--", 0) != 0) {
      throw std::invalid_argument("unexpected argument '" + key + "'");
    }
    if (index + 1 >= argc) {
      throw std::invalid_argument("missing value for " + key);
    }
    arguments[key.substr(2)] = argv[++index];
  }
  return arguments;
}

finance::Real number(const std::map<std::string, std::string>& arguments,
                     const std::string& key, finance::Real fallback) {
  const auto iterator = arguments.find(key);
  if (iterator == arguments.end()) {
    return fallback;
  }
  return std::stod(iterator->second);
}

std::string text(const std::map<std::string, std::string>& arguments,
                 const std::string& key, const std::string& fallback) {
  const auto iterator = arguments.find(key);
  return iterator == arguments.end() ? fallback : iterator->second;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const auto arguments = parse_arguments(argc, argv);

    finance::EuropeanOption option;
    option.spot = number(arguments, "spot", 100.0);
    option.strike = number(arguments, "strike", 100.0);
    option.rate = number(arguments, "rate", 0.05);
    option.volatility = number(arguments, "vol", 0.2);
    option.maturity = number(arguments, "maturity", 1.0);
    option.dividend_yield = number(arguments, "dividend", 0.0);
    option.type = finance::option_type_from_string(text(arguments, "type", "call"));

    const finance::Real price = finance::cpu::black_scholes_price(option);
    const finance::Greeks greeks = finance::cpu::black_scholes_greeks(option);

    std::cout << std::fixed << std::setprecision(10);
    std::cout << "model,type,spot,strike,rate,volatility,maturity,price,"
                 "delta,gamma,vega,theta,rho\n";
    std::cout << "black_scholes," << finance::to_string(option.type) << ','
              << option.spot << ',' << option.strike << ',' << option.rate
              << ',' << option.volatility << ',' << option.maturity << ','
              << price << ',' << greeks.delta << ',' << greeks.gamma << ','
              << greeks.vega << ',' << greeks.theta << ',' << greeks.rho
              << '\n';

    const auto implied = arguments.find("implied");
    if (implied != arguments.end()) {
      const finance::Real market_price = std::stod(implied->second);
      const finance::Real recovered =
          finance::cpu::implied_volatility(option, market_price);
      std::cout << "implied_volatility," << recovered << '\n';
    }

    if (arguments.count("mc-paths") != 0) {
      finance::monte_carlo::SimulationConfig config;
      config.paths = static_cast<std::size_t>(
          std::stoull(arguments.at("mc-paths")));
      config.steps = static_cast<std::size_t>(
          std::stoull(text(arguments, "mc-steps", "64")));
      config.seed = std::stoull(text(arguments, "seed", "42"));
      config.antithetic = arguments.count("antithetic") != 0;

      const auto result = finance::monte_carlo::price_european(option, config);
      std::cout << "monte_carlo,price=" << result.price
                << ",std_error=" << result.standard_error
                << ",paths=" << result.paths << '\n';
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
