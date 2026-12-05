# Numerical error

FP64 addition is not associative. Even though every variant computes the same
mathematical sum, the order of accumulation changes the result.

- The error bound for a dot product of length `k` is approximately
  `k * u * sum(|a_i * b_i|)`, where `u = 2^-53 ~ 1.11e-16`.
- The CPU naive kernel accumulates in the natural `k` order; cuBLAS and the
  tiled kernels use different blocking orders.
- `tests/test_precision.cpp` compares every GPU variant against a `long double`
  reference and requires a maximum relative error of `1e-12` on random
  matrices. This is far looser than the worst-case bound and tight enough to
  catch indexing or tile-boundary bugs.
- For ill-conditioned covariance matrices or long Monte Carlo sums, use
  compensated summation (`finance::cpu::compensated_sum`) or pairwise
  reductions (CUB).
