#pragma once

#include <string>
#include <vector>

#include "finance/config.hpp"

namespace finance {

struct DeviceSummary {
  int id = 0;
  std::string name;
  int compute_capability_major = 0;
  int compute_capability_minor = 0;
  int multiprocessors = 0;
  std::size_t total_memory_bytes = 0;
};

/// Small facade around the runtime configuration and the selected device.
class Engine {
 public:
  explicit Engine(EngineConfig config = EngineConfig{});
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;
  ~Engine();

  /// Process wide engine instance, initialised lazily.
  static Engine& instance();

  /// Detects devices and applies the configured device. Idempotent.
  void initialize();
  bool initialized() const noexcept { return initialized_; }

  const EngineConfig& config() const noexcept { return config_; }

  bool cuda_available() const noexcept { return cuda_available_; }
  int device_count() const noexcept { return device_count_; }
  int active_device() const noexcept { return active_device_; }

  std::vector<DeviceSummary> devices() const;
  std::string summary() const;

 private:
  EngineConfig config_;
  bool cuda_available_ = false;
  bool initialized_ = false;
  int device_count_ = 0;
  int active_device_ = -1;
};

}  // namespace finance
