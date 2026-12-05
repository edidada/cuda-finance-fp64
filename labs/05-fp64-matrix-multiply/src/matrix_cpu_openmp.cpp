#include "matrix_multiply.hpp"

#include <cstddef>

namespace finance::lab05 {

void validate_shapes(const Matrix& a, const Matrix& b);

Matrix multiply_cpu_openmp(const Matrix& a, const Matrix& b) {
  validate_shapes(a, b);
  Matrix c(a.rows, b.cols, 0.0);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (std::ptrdiff_t row = 0; row < static_cast<std::ptrdiff_t>(a.rows);
       ++row) {
    const auto row_index = static_cast<std::size_t>(row);
    for (std::size_t inner = 0; inner < a.cols; ++inner) {
      const Real scale = a.values[row_index * a.cols + inner];
      const Real* b_row = b.values.data() + inner * b.cols;
      Real* c_row = c.values.data() + row_index * b.cols;
      for (std::size_t col = 0; col < b.cols; ++col) {
        c_row[col] += scale * b_row[col];
      }
    }
  }
  return c;
}

}  // namespace finance::lab05
