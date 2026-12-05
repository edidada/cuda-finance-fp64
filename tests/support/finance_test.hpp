#pragma once

#include <cmath>
#include <functional>
#include <iostream>
#include <string>

namespace finance_test {

inline int& failures() {
  static int count = 0;
  return count;
}

inline void record_failure(const char* file, int line, const std::string& message) {
  ++failures();
  std::cerr << "FAIL " << file << ':' << line << " -> " << message << '\n';
}

inline void check(bool condition, const char* expression, const char* file,
                  int line) {
  if (!condition) {
    record_failure(file, line, std::string("expected ") + expression);
  }
}

inline void check_near(double expected, double actual, double tolerance,
                       const char* file, int line) {
  const double scale = std::fmax(1.0, std::fmax(std::fabs(expected), std::fabs(actual)));
  if (!(std::fabs(expected - actual) <= tolerance * scale)) {
    record_failure(file, line,
                   "expected " + std::to_string(expected) + ", got " +
                       std::to_string(actual) + " (tolerance " +
                       std::to_string(tolerance) + ')');
  }
}

inline void check_throws(const std::function<void()>& callable,
                         const std::string& what, const char* file, int line) {
  try {
    callable();
  } catch (const std::exception&) {
    return;
  }
  record_failure(file, line, "expected an exception: " + what);
}

inline int summary(const char* suite) {
  if (failures() == 0) {
    std::cout << "PASS " << suite << '\n';
    return 0;
  }
  std::cout << "FAILED " << suite << " (" << failures() << " failure(s))\n";
  return 1;
}

}  // namespace finance_test

#define FT_CHECK(expression) \
  ::finance_test::check((expression), #expression, __FILE__, __LINE__)

#define FT_CHECK_NEAR(expected, actual, tolerance) \
  ::finance_test::check_near((expected), (actual), (tolerance), __FILE__, __LINE__)

#define FT_CHECK_THROWS(expression) \
  ::finance_test::check_throws([&]() { expression; }, #expression, __FILE__, __LINE__)
