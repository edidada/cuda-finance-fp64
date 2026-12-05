#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "finance/pricing.hpp"
#include "finance/types.hpp"

namespace finance::cuda {

struct DeviceInfo {
  int id = 0;
  std::string name;
  int compute_capability_major = 0;
  int compute_capability_minor = 0;
  int multiprocessors = 0;
  int clock_rate_khz = 0;
  int memory_clock_rate_khz = 0;
  int memory_bus_width = 0;
  std::size_t total_memory_bytes = 0;
};

bool available();
int device_count();
std::vector<DeviceInfo> devices();

void vector_add(const Real* a, const Real* b, Real* out, std::size_t n);
Real reduce_sum(const Real* values, std::size_t n);
Real reduce_sum_warp(const Real* values, std::size_t n);
Real dot(const Real* a, const Real* b, std::size_t n);
Real dot_naive(const Real* a, const Real* b, std::size_t n);

/// Row-major C = A * B using cuBLAS.
void gemm(const Real* a, const Real* b, Real* c,
          std::size_t m, std::size_t n, std::size_t k);

/// Batched Black-Scholes pricing for European options.
std::vector<Real> european_option_prices(const std::vector<Real>& spots,
                                         Real strike, Real rate,
                                         Real volatility, Real maturity,
                                         OptionType type);

}  // namespace finance::cuda
