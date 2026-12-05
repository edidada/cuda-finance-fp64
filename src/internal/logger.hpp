#pragma once

#include <sstream>
#include <string>
#include <utility>

namespace finance::log {
enum class Level { trace = 0, debug, info, warning, error, off };

void set_level(Level level) noexcept;
Level level() noexcept;
bool enabled(Level level) noexcept;
void write(Level level, const std::string& message);

namespace detail {
template <typename... Args>
std::string concat(Args&&... args) {
  std::ostringstream stream;
  (stream << ... << std::forward<Args>(args));
  return stream.str();
}
}  // namespace detail

}  // namespace finance::log

#define FINANCE_LOG(level, ...)                                          \
  do {                                                                   \
    if (::finance::log::enabled(level)) {                                \
      ::finance::log::write(level, ::finance::log::detail::concat(__VA_ARGS__)); \
    }                                                                    \
  } while (false)

#define FINANCE_LOG_INFO(...) FINANCE_LOG(::finance::log::Level::info, __VA_ARGS__)
#define FINANCE_LOG_WARN(...) FINANCE_LOG(::finance::log::Level::warning, __VA_ARGS__)
#define FINANCE_LOG_ERROR(...) FINANCE_LOG(::finance::log::Level::error, __VA_ARGS__)
