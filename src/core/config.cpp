#include "finance/config.hpp"

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>

#include "finance/error.hpp"
#include "internal/logger.hpp"

namespace finance {
namespace {

bool parse_bool(const std::string& text, bool fallback) {
  if (text == "1" || text == "true" || text == "TRUE" || text == "on" ||
      text == "yes") {
    return true;
  }
  if (text == "0" || text == "false" || text == "FALSE" || text == "off" ||
      text == "no") {
    return false;
  }
  return fallback;
}

int parse_int(const char* name, int fallback) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || *raw == '\0') {
    return fallback;
  }
  try {
    std::size_t consumed = 0;
    const int value = std::stoi(raw, &consumed);
    if (consumed != std::string(raw).size()) {
      throw std::invalid_argument("trailing characters");
    }
    return value;
  } catch (const std::exception&) {
    throw FinanceError(ErrorCode::configuration_error,
                       std::string("invalid integer in environment variable ") +
                           name + "='" + raw + "'");
  }
}

std::uint64_t parse_u64(const char* name, std::uint64_t fallback) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || *raw == '\0') {
    return fallback;
  }
  try {
    std::size_t consumed = 0;
    const unsigned long long value = std::stoull(raw, &consumed);
    if (consumed != std::string(raw).size()) {
      throw std::invalid_argument("trailing characters");
    }
    return static_cast<std::uint64_t>(value);
  } catch (const std::exception&) {
    throw FinanceError(ErrorCode::configuration_error,
                       std::string("invalid integer in environment variable ") +
                           name + "='" + raw + "'");
  }
}

}  // namespace

EngineConfig EngineConfig::from_environment() {
  EngineConfig config;

  config.device_id = parse_int("FINANCE_DEVICE_ID", config.device_id);

  if (const char* raw = std::getenv("FINANCE_ENABLE_CUDA"); raw != nullptr) {
    config.enable_cuda = parse_bool(raw, config.enable_cuda);
  }

  if (const char* raw = std::getenv("FINANCE_MEMORY_POOL_MB"); raw != nullptr) {
    const int megabytes = parse_int("FINANCE_MEMORY_POOL_MB",
                                    static_cast<int>(config.memory_pool_bytes >> 20));
    if (megabytes <= 0) {
      throw FinanceError(ErrorCode::configuration_error,
                         "FINANCE_MEMORY_POOL_MB must be positive");
    }
    config.memory_pool_bytes = static_cast<std::size_t>(megabytes) << 20;
  }

  config.stream_count = parse_int("FINANCE_STREAM_COUNT", config.stream_count);
  config.threads_per_block =
      parse_int("FINANCE_THREADS_PER_BLOCK", config.threads_per_block);
  config.random_seed = parse_u64("FINANCE_RANDOM_SEED", config.random_seed);

  if (const char* raw = std::getenv("FINANCE_STRICT_FP64"); raw != nullptr) {
    config.strict_fp64 = parse_bool(raw, config.strict_fp64);
  }

  config.validate();
  return config;
}

void EngineConfig::validate() const {
  if (device_id < 0) {
    raise(ErrorCode::configuration_error, "device_id must be non-negative");
  }
  if (memory_pool_bytes < (std::size_t{1} << 20)) {
    raise(ErrorCode::configuration_error,
          "memory_pool_bytes must be at least 1 MiB");
  }
  if (stream_count < 1 || stream_count > 64) {
    raise(ErrorCode::configuration_error,
          "stream_count must be in [1, 64]");
  }
  if (threads_per_block < 32 || threads_per_block > 1024 ||
      threads_per_block % 32 != 0) {
    raise(ErrorCode::configuration_error,
          "threads_per_block must be a multiple of 32 in [32, 1024]");
  }
}

std::string EngineConfig::describe() const {
  std::ostringstream out;
  out << "EngineConfig{device_id=" << device_id
      << ", enable_cuda=" << (enable_cuda ? "true" : "false")
      << ", memory_pool_mb=" << (memory_pool_bytes >> 20)
      << ", streams=" << stream_count
      << ", threads_per_block=" << threads_per_block
      << ", strict_fp64=" << (strict_fp64 ? "true" : "false")
      << ", seed=" << random_seed << '}';
  return out.str();
}

}  // namespace finance
