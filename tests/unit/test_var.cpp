#include "finance/risk.hpp"

#include <vector>

#include "finance_test.hpp"

int main() {
  using finance::Real;

  std::vector<Real> returns;
  returns.reserve(100);
  for (int index = 0; index < 100; ++index) {
    returns.push_back((static_cast<Real>(index) - 50.0) / 1000.0);
  }

  {
    const Real var95 = finance::cpu::historical_var(returns, 0.95);
    const Real es95 = finance::cpu::historical_expected_shortfall(returns, 0.95);
    FT_CHECK_NEAR(0.04505, var95, 1e-12);
    FT_CHECK_NEAR(0.048, es95, 1e-12);
    FT_CHECK(es95 >= var95);
  }

  {
    const Real var = finance::cpu::parametric_var(0.0, 1.0, 0.95);
    FT_CHECK_NEAR(1.64485362695147, var, 1e-10);

    const Real es = finance::cpu::parametric_expected_shortfall(0.0, 1.0, 0.95);
    FT_CHECK_NEAR(2.06271280741097, es, 1e-8);
    FT_CHECK(es >= var);
  }

  {
    FT_CHECK_THROWS(finance::cpu::historical_var(returns, 0.0));
    FT_CHECK_THROWS(finance::cpu::historical_var(returns, 1.0));
    FT_CHECK_THROWS(finance::cpu::historical_var({}, 0.95));
    FT_CHECK_THROWS(finance::cpu::parametric_var(0.0, -1.0, 0.95));
  }

  return finance_test::summary("test_var");
}
