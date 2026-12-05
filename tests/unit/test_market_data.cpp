#include "finance/market_data.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>

#include "finance_test.hpp"

int main() {
  using finance::MarketSnapshot;
  using finance::YieldCurve;
  using finance::YieldCurvePoint;

  {
    YieldCurve curve({YieldCurvePoint{0.0, 0.01},
                      YieldCurvePoint{1.0, 0.02},
                      YieldCurvePoint{2.0, 0.025},
                      YieldCurvePoint{5.0, 0.03}});

    FT_CHECK_NEAR(0.01, curve.zero_rate(0.0), 1e-15);
    FT_CHECK_NEAR(0.015, curve.zero_rate(0.5), 1e-15);
    FT_CHECK_NEAR(0.02, curve.zero_rate(1.0), 1e-15);
    FT_CHECK_NEAR(0.03, curve.zero_rate(10.0), 1e-15);

    FT_CHECK_NEAR(std::exp(-0.02), curve.discount_factor(1.0), 1e-15);

    const double forward = curve.forward_rate(1.0, 2.0);
    const double expected =
        (0.025 * 2.0 - 0.02 * 1.0) / (2.0 - 1.0);
    FT_CHECK_NEAR(expected, forward, 1e-14);

    FT_CHECK_THROWS(curve.forward_rate(2.0, 1.0));
  }

  {
    YieldCurve unsorted({YieldCurvePoint{2.0, 0.02}, YieldCurvePoint{1.0, 0.01}});
    FT_CHECK_NEAR(0.01, unsorted.zero_rate(1.0), 1e-15);
    FT_CHECK_NEAR(0.02, unsorted.zero_rate(2.0), 1e-15);
  }

  {
    MarketSnapshot snapshot;
    snapshot.symbols = {"AAPL", "MSFT"};
    snapshot.spots = {190.0, 410.0};
    snapshot.validate();
    FT_CHECK_NEAR(190.0, snapshot.spot("AAPL"), 1e-15);
    FT_CHECK(snapshot.contains("MSFT"));
    FT_CHECK(!snapshot.contains("TSLA"));
    FT_CHECK_THROWS(snapshot.spot("TSLA"));

    MarketSnapshot invalid = snapshot;
    invalid.spots.pop_back();
    FT_CHECK_THROWS(invalid.validate());
  }

  {
    const std::string path = "finance_test_market.csv";
    {
      std::ofstream output(path);
      output << "date,return,volume\n";
      output << "2026-01-01,0.01,100\n";
      output << "2026-01-02,-0.02,120\n";
      output << "2026-01-03,0.005,90\n";
    }

    const auto values = finance::read_csv_column(path, "return");
    FT_CHECK(values.size() == 3);
    FT_CHECK_NEAR(0.01, values[0], 1e-15);
    FT_CHECK_NEAR(-0.02, values[1], 1e-15);
    FT_CHECK_NEAR(0.005, values[2], 1e-15);

    FT_CHECK_THROWS(finance::read_csv_column(path, "missing"));
    std::remove(path.c_str());
  }

  return finance_test::summary("test_market_data");
}
