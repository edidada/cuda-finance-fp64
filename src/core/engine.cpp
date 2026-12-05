#include "finance/engine.hpp"

#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "finance/error.hpp"
#include "internal/logger.hpp"

#if FINANCE_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace finance {

#if FINANCE_HAS_CUDA
namespace {

std::string device_name_from_properties(const cudaDeviceProp& properties) {
  return std::string(properties.name);
}

}  // namespace
#endif

Engine::Engine(EngineConfig config) : config_(std::move(config)) {}

Engine::~Engine() = default;

Engine& Engine::instance() {
  static Engine engine(EngineConfig::from_environment());
  engine.initialize();
  return engine;
}

void Engine::initialize() {
  if (initialized_) {
    return;
  }

  config_.validate();

#if FINANCE_HAS_CUDA
  if (config_.enable_cuda) {
    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (status == cudaSuccess && count > 0) {
      cuda_available_ = true;
      device_count_ = count;
      active_device_ = config_.device_id;
      if (active_device_ >= device_count_) {
        raise(ErrorCode::configuration_error,
              "configured device_id " + std::to_string(active_device_) +
                  " is out of range (device_count=" +
                  std::to_string(device_count_) + ')');
      }
      const cudaError_t select_status = cudaSetDevice(active_device_);
      if (select_status != cudaSuccess) {
        raise(ErrorCode::cuda_error,
              std::string("cudaSetDevice failed: ") +
                  cudaGetErrorString(select_status));
      }
      FINANCE_LOG_INFO("CUDA enabled, ", device_count_, " device(s) visible, active=",
                       active_device_);
    } else {
      // No device or no driver: fall back to the CPU reference implementation.
      cudaGetLastError();
      FINANCE_LOG_WARN("CUDA requested but no usable device was found; "
                       "falling back to CPU reference mode");
    }
  }
#else
  if (config_.enable_cuda) {
    FINANCE_LOG_WARN("engine built without CUDA support; using CPU reference mode");
  }
#endif

  if (active_device_ < 0) {
    active_device_ = -1;
  }
  initialized_ = true;
}

std::vector<DeviceSummary> Engine::devices() const {
  std::vector<DeviceSummary> result;

#if FINANCE_HAS_CUDA
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    cudaGetLastError();
    return result;
  }
  result.reserve(static_cast<std::size_t>(count));
  for (int index = 0; index < count; ++index) {
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, index) != cudaSuccess) {
      cudaGetLastError();
      continue;
    }
    DeviceSummary summary;
    summary.id = index;
    summary.name = device_name_from_properties(properties);
    summary.compute_capability_major = properties.major;
    summary.compute_capability_minor = properties.minor;
    summary.multiprocessors = properties.multiProcessorCount;
    summary.total_memory_bytes = static_cast<std::size_t>(properties.totalGlobalMem);
    result.push_back(std::move(summary));
  }
#endif

  return result;
}

std::string Engine::summary() const {
  std::ostringstream out;
  out << "cuda-finance-fp64 engine\n";
  out << "  config        : " << config_.describe() << '\n';
  out << "  cuda available: " << (cuda_available_ ? "yes" : "no") << '\n';
  out << "  device count  : " << device_count_ << '\n';
  out << "  active device : " << active_device_ << '\n';

  for (const auto& device : devices()) {
    out << "  device[" << device.id << "] " << device.name << " sm_"
        << device.compute_capability_major << device.compute_capability_minor
        << ", " << device.multiprocessors << " SMs, "
        << (device.total_memory_bytes >> 20) << " MiB\n";
  }
  return out.str();
}

}  // namespace finance
