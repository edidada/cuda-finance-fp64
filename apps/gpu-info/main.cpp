#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

#include "finance/cuda.hpp"
#include "finance/engine.hpp"

int main() {
  const auto devices = finance::cuda::devices();
  if (devices.empty()) {
    std::cerr << "no CUDA device detected\n";
    return EXIT_FAILURE;
  }

  std::cout << std::fixed << std::setprecision(2);
  for (const auto& device : devices) {
    const double memory_clock_ghz =
        static_cast<double>(device.memory_clock_rate_khz) / 1.0e6;
    const double theoretical_bandwidth =
        2.0 * memory_clock_ghz * static_cast<double>(device.memory_bus_width) /
        8.0;

    std::cout << "device           : " << device.id << '\n';
    std::cout << "name             : " << device.name << '\n';
    std::cout << "compute capability: sm_"
              << device.compute_capability_major
              << device.compute_capability_minor << '\n';
    std::cout << "multiprocessors  : " << device.multiprocessors << '\n';
    std::cout << "clock            : "
              << static_cast<double>(device.clock_rate_khz) / 1.0e6 << " GHz\n";
    std::cout << "memory           : "
              << static_cast<double>(device.total_memory_bytes) /
                     (1024.0 * 1024.0 * 1024.0)
              << " GiB\n";
    std::cout << "memory bus       : " << device.memory_bus_width << " bit\n";
    std::cout << "peak bandwidth   : " << theoretical_bandwidth << " GB/s\n";
    std::cout << "FP64 tensor core : "
              << (device.compute_capability_major >= 8 ? "architecture capable"
                                                       : "not available")
              << " (verify SKU with the CUDA occupancy API)\n\n";
  }

  const auto &engine = finance::Engine::instance();
  std::cout << engine.summary();
  return EXIT_SUCCESS;
}
