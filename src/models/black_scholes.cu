#include <cmath>
#include <cstddef>

#include "finance/cuda.hpp"
#include "finance/error.hpp"
#include "internal/cuda_check.hpp"
#include "internal/device_buffer.hpp"

namespace finance::cuda {
namespace {

__device__ Real standard_normal_cdf(Real x) {
  return 0.5 * erfc(-x * 0.70710678118654752440);
}

__global__ void european_option_kernel(const Real* spots, Real* prices,
                                       int count, Real strike, Real rate,
                                       Real volatility, Real maturity,
                                       int is_call) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) {
    return;
  }

  const Real spot = spots[index];
  const Real sigma_sqrt_t = volatility * sqrt(maturity);
  const Real d1 = (log(spot / strike) +
                   (rate + 0.5 * volatility * volatility) * maturity) /
                  sigma_sqrt_t;
  const Real d2 = d1 - sigma_sqrt_t;
  const Real strike_term = strike * exp(-rate * maturity);

  if (is_call != 0) {
    prices[index] =
        spot * standard_normal_cdf(d1) - strike_term * standard_normal_cdf(d2);
  } else {
    prices[index] =
        strike_term * standard_normal_cdf(-d2) - spot * standard_normal_cdf(-d1);
  }
}

}  // namespace

std::vector<Real> european_option_prices(const std::vector<Real>& spots,
                                         Real strike, Real rate,
                                         Real volatility, Real maturity,
                                         OptionType type) {
  if (spots.empty()) {
    return {};
  }
  if (!(strike > 0.0) || !(volatility > 0.0) || !(maturity > 0.0)) {
    raise(ErrorCode::invalid_argument,
          "strike, volatility and maturity must be positive");
  }

  detail::DeviceBuffer<Real> device_spots(spots.size());
  detail::DeviceBuffer<Real> device_prices(spots.size());
  device_spots.copy_from_host(spots.data(), spots.size());

  constexpr int kBlockSize = 256;
  const int blocks =
      static_cast<int>((spots.size() + kBlockSize - 1) / kBlockSize);
  european_option_kernel<<<blocks, kBlockSize>>>(
      device_spots.data(), device_prices.data(),
      static_cast<int>(spots.size()), strike, rate, volatility, maturity,
      type == OptionType::call ? 1 : 0);
  FINANCE_CUDA_CHECK(cudaGetLastError());
  FINANCE_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<Real> prices(spots.size());
  device_prices.copy_to_host(prices.data(), prices.size());
  FINANCE_CUDA_CHECK(cudaDeviceSynchronize());
  return prices;
}

}  // namespace finance::cuda
