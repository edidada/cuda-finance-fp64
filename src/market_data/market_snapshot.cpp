#include "finance/market_data.hpp"

#include <cmath>

#include "finance/error.hpp"

namespace finance {

Real MarketSnapshot::spot(const std::string& symbol) const {
  for (std::size_t index = 0; index < symbols.size(); ++index) {
    if (symbols[index] == symbol) {
      return spots[index];
    }
  }
  raise(ErrorCode::invalid_argument, "unknown symbol '" + symbol + "'");
}

bool MarketSnapshot::contains(const std::string& symbol) const {
  for (const auto& candidate : symbols) {
    if (candidate == symbol) {
      return true;
    }
  }
  return false;
}

void MarketSnapshot::validate() const {
  if (symbols.size() != spots.size()) {
    raise(ErrorCode::invalid_argument,
          "market snapshot symbols and spots must have the same size");
  }
  for (const Real value : spots) {
    if (!std::isfinite(value) || value <= 0.0) {
      raise(ErrorCode::invalid_argument,
            "market snapshot spots must be finite and positive");
    }
  }
}

}  // namespace finance
