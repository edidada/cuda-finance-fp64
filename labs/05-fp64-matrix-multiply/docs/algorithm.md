# Algorithm

The lab implements dense FP64 `C = A * B` with `A` (m x k), `B` (k x n) and `C`
(m x n), all stored row-major.

## Naive GPU kernel

One thread computes one output element:

```text
C[row][col] = sum_k A[row][k] * B[k][col]
```

Every thread re-reads a full row of `A` and a full column of `B`, so global
memory traffic is `O(m*n*k)` and the kernel is memory bound.

## Shared memory tiling

A block owns a 16x16 output tile. Each K step loads a 16x16 tile of `A` and a
16x16 tile of `B` into shared memory, then accumulates 16 products per thread.
Global traffic drops by a factor of 16.

## Register tiling

A block owns a 32x32 output tile with 16x16 threads. Every thread keeps a 2x2
accumulator in registers, so each shared-memory value is reused twice in each
dimension. This raises the FLOP / shared-load ratio and is a standard step
towards 4x4 and 8x8 thread tiles.

## cuBLAS

`cublasDgemm` is called in column-major form on the transposed problem:
`C^T = B^T * A^T`. The operands keep their row-major layout and no explicit
transposition is required.
