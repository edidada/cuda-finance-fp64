#include "internal/logger.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

namespace finance::log {
namespace {

Level g_level = Level::info;

const char* level_name(Level level) noexcept {
  switch (level) {
    case Level::trace:
      return "TRACE";
    case Level::debug:
      return "DEBUG";
    case Level::info:
      return "INFO";
    case Level::warning:
      return "WARN";
    case Level::error:
      return "ERROR";
    case Level::off:
      return "OFF";
  }
  return "?";
}

Level level_from_environment() {
  const char* raw = std::getenv("FINANCE_LOG_LEVEL");
  if (raw == nullptr) {
    return Level::info;
  }
  const std::string value(raw);
  if (value == "trace") return Level::trace;
  if (value == "debug") return Level::debug;
  if (value == "info") return Level::info;
  if (value == "warn" || value == "warning") return Level::warning;
  if (value == "error") return Level::error;
  if (value == "off") return Level::off;
  return Level::info;
}

}  // namespace

void set_level(Level level) noexcept { g_level = level; }

Level level() noexcept { return g_level; }

bool enabled(Level level) noexcept {
  return level != Level::off &&
         static_cast<int>(level) >= static_cast<int>(g_level);
}

void write(Level level, const std::string& message) {
  std::cerr << "[cuda-finance][" << level_name(level) << "] " << message << '\n';
}

namespace {
struct LogLevelInitializer {
  LogLevelInitializer() { g_level = level_from_environment(); }
};
const LogLevelInitializer g_initializer;
}  // namespace

}  // namespace finance::log
