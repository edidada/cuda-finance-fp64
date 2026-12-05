#pragma once

#include <stdexcept>
#include <string>

namespace finance {

enum class ErrorCode {
  ok = 0,
  invalid_argument,
  configuration_error,
  cuda_unavailable,
  cuda_error,
  numerical_failure,
  io_error,
  not_implemented,
};

const char* to_string(ErrorCode code) noexcept;

class FinanceError : public std::runtime_error {
 public:
  FinanceError(ErrorCode code, const std::string& message)
      : std::runtime_error(message), code_(code) {}

  ErrorCode code() const noexcept { return code_; }

 private:
  ErrorCode code_;
};

[[noreturn]] void raise(ErrorCode code, const std::string& message);

}  // namespace finance
