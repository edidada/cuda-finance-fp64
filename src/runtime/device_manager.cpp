#include <algorithm>
#include <cmath>
#include <utility>

#include "finance/cuda.hpp"
#include "internal/cuda_check.hpp"

namespace finance::cuda {

bool available() {
  int count = 0;
  const cudaError_t status = cudaGetDeviceCount(&count);
  if (status != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return count > 0;
}

int device_count() {
  int count = 0;
  const cudaError_t status = cudaGetDeviceCount(&count);
  if (status != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return count;
}

std::vector<DeviceInfo> devices() {
  std::vector<DeviceInfo> result;
  const int count = device_count();
  result.reserve(static_cast<std::size_t>(count));

  for (int index = 0; index < count; ++index) {
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, index) != cudaSuccess) {
      cudaGetLastError();
      continue;
    }
    DeviceInfo info;
    info.id = index;
    info.name = properties.name;
    info.compute_capability_major = properties.major;
    info.compute_capability_minor = properties.minor;
    info.multiprocessors = properties.multiProcessorCount;
    info.clock_rate_khz = properties.clockRate;
    info.memory_clock_rate_khz = properties.memoryClockRate;
    info.memory_bus_width = properties.memoryBusWidth;
    info.total_memory_bytes = static_cast<std::size_t>(properties.totalGlobalMem);
    result.push_back(std::move(info));
  }
  return result;
}

}  // namespace finance::cuda
