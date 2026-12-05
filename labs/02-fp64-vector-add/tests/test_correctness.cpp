#include <cstddef>
#include <vector>

#include "finance_test.hpp"
#include "vector_add.hpp"

namespace {

void check_cpu(std::size_t n) {
  using finance::Real;
  std::vector<Real> a(n);
  std::vector<Real> b(n);
  for (std::size_t index = 0; index < n; ++index) {
    a[index] = 0.5 * static_cast<Real>(index) - 3.0;
    b[index] = 1.0e-3 * static_cast<Real>(index * index);
  }
  std::vector<Real> expected(n, 0.0);
  finance::lab02::vector_add_cpu(a.data(), b.data(), expected.data(), n);
  for (std::size_t index = 0; index < n; ++index) {
    FT_CHECK(expected[index] == a[index] + b[index]);
  }
}

void check_gpu(std::size_t n) {
  using finance::Real;
  std::vector<Real> a(n);
  std::vector<Real> b(n);
  for (std::size_t index = 0; index < n; ++index) {
    a[index] = 0.5 * static_cast<Real>(index) - 3.0;
    b[index] = 1.0e-3 * static_cast<Real>(index * index);
  }
  std::vector<Real> expected(n, 0.0);
  std::vector<Real> actual(n, 0.0);
  finance::lab02::vector_add_cpu(a.data(), b.data(), expected.data(), n);
  finance::lab02::vector_add_gpu(a.data(), b.data(), actual.data(), n);
  const Real error =
      finance::lab02::max_abs_error(expected.data(), actual.data(), n);
  FT_CHECK(error == 0.0);
}

}  // namespace

int main() {
  for (const std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{17},
                              std::size_t{1023}, std::size_t{1024},
                              std::size_t{1025}, std::size_t{1} << 16}) {
    check_cpu(n);
  }

  if (finance::lab02::cuda_available()) {
    for (const std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{33},
                                std::size_t{4097}, std::size_t{1} << 20}) {
      check_gpu(n);
    }
  } else {
    std::cout << "GPU checks skipped: no CUDA device\n";
  }

  return finance_test::summary("lab02_vector_add_test");
}
