#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace finance {

struct EngineConfig {
  /// CUDA device ordinal used by the engine.
  int device_id = 0;

  /// When false the engine only exposes CPU reference functionality.
  bool enable_cuda = true;

  /// Upper bound for the device memory pooled by the runtime.
  std::size_t memory_pool_bytes = std::size_t{1} << 30;  // 1 GiB

  /// Number of streams created by the stream pool.
  int stream_count = 4;

  /// Threads per block used by generic FP64 kernels.
  int threads_per_block = 256;

  /// Reject non-finite market data / intermediate results early.
  bool strict_fp64 = true;

  /// Default random seed used by simulation code.
  std::uint64_t random_seed = 20260101;

  /// Reads FINANCE_DEVICE_ID, FINANCE_ENABLE_CUDA, FINANCE_MEMORY_POOL_MB,
  /// FINANCE_STREAM_COUNT and FINANCE_THREADS_PER_BLOCK when present.
  static EngineConfig from_environment();

  /// Throws FinanceError when the configuration is inconsistent.
  void validate() const;

  std::string describe() const;
};

}  // namespace finance
