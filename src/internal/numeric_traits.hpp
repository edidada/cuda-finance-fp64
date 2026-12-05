#pragma once

#include <limits>
#include <type_traits>

namespace finance::detail {

template <typename T>
struct NumericTraits {
  using value_type = T;
  static constexpr bool is_fp64 = std::is_same_v<T, double>;
  static constexpr T epsilon() noexcept { return std::numeric_limits<T>::epsilon(); }
  static constexpr T maximum() noexcept { return std::numeric_limits<T>::max(); }
  static constexpr int digits() noexcept { return std::numeric_limits<T>::digits; }
};

using Fp64 = NumericTraits<double>;

}  // namespace finance::detail
