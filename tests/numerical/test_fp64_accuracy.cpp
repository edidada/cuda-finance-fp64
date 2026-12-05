#include "finance/math.hpp"
#include "finance/pricing.hpp"

#include <cmath>
#include <vector>

#include "finance_test.hpp"

int main() {
  using finance::Real;

  {
    // Compensated summation must be exact on this classic cancellation case.
    const std::vector<Real> values = {1.0e16, 1.0, -1.0e16, 2.0, -2.0};
    FT_CHECK_NEAR(1.0, finance::cpu::compensated_sum(values.data(), values.size()),
                  1e-15);
  }

  {
    // Summing many small values: compensated error stays tiny, naive error is
    // bounded by the FP64 epsilon times the partial sums.
    std::vector<Real> values(100000, 0.0);
    for (std::size_t index = 0; index < values.size(); ++index) {
      values[index] = 1.0e-5 + static_cast<Real>(index) * 1.0e-12;
    }
    const Real naive = finance::cpu::sum(values.data(), values.size());
    const Real compensated =
        finance::cpu::compensated_sum(values.data(), values.size());

    // Closed form reference.
    const Real count = static_cast<Real>(values.size());
    const Real reference =
        count * 1.0e-5 + 1.0e-12 * count * (count - 1.0) / 2.0;

    FT_CHECK(std::fabs(compensated - reference) <=
             std::fabs(naive - reference));
    FT_CHECK_NEAR(reference, compensated, 1e-12);
  }

  {
    // Black-Scholes against a high precision reference value.
    finance::EuropeanOption option;
    option.spot = 100.0;
    option.strike = 100.0;
    option.rate = 0.05;
    option.volatility = 0.2;
    option.maturity = 1.0;
    const Real price = finance::cpu::black_scholes_price(option);
    FT_CHECK_NEAR(10.450583572185565, price, 1e-12);
  }

  {
    // Dot product on ordinary FX-sized magnitudes.
    const std::vector<Real> a = {1.0, 2.0, 3.0, 4.0};
    const std::vector<Real> b = {0.5, -1.0, 2.0, 0.25};
    FT_CHECK_NEAR(10.0, finance::cpu::dot(a.data(), b.data(), a.size()), 1e-15);
  }

  return finance_test::summary("test_fp64_accuracy");
}
