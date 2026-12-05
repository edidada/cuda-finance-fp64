#include "finance/error.hpp"

namespace finance {

const char* to_string(ErrorCode code) noexcept {
  switch (code) {
    case ErrorCode::ok:
      return "ok";
    case ErrorCode::invalid_argument:
      return "invalid_argument";
    case ErrorCode::configuration_error:
      return "configuration_error";
    case ErrorCode::cuda_unavailable:
      return "cuda_unavailable";
    case ErrorCode::cuda_error:
      return "cuda_error";
    case ErrorCode::numerical_failure:
      return "numerical_failure";
    case ErrorCode::io_error:
      return "io_error";
    case ErrorCode::not_implemented:
      return "not_implemented";
  }
  return "unknown";
}

void raise(ErrorCode code, const std::string& message) {
  throw FinanceError(code, message);
}

}  // namespace finance
