#pragma once

#include <cublas_v2.h>

#include <sstream>
#include <string>

#include "finance/error.hpp"

namespace finance::detail {

inline void check_cublas(cublasStatus_t status, const char* expression,
                         const char* file, int line) {
  if (status == CUBLAS_STATUS_SUCCESS) {
    return;
  }
  std::ostringstream message;
  message << "cuBLAS call failed: " << expression << " (status "
          << static_cast<int>(status) << ") (" << file << ':' << line << ')';
  throw FinanceError(ErrorCode::cuda_error, message.str());
}

}  // namespace finance::detail

#define FINANCE_CUBLAS_CHECK(expression)                                  \
  ::finance::detail::check_cublas((expression), #expression, __FILE__, __LINE__)
