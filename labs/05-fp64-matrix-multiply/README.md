# Lab 05 - FP64 matrix multiplication

Reference implementations and CUDA optimization stages for `C = A * B` in
double precision.

| Variant | Idea | Expected behaviour |
|---|---|---|
| `cpu_naive` | textbook triple loop | correctness reference |
| `cpu_openmp` | row parallel `ikj` loop order | scales with cores |
| `gpu_naive` | one thread per output element | memory bound, poor reuse |
| `gpu_tiled` | 16x16 shared-memory tiles | fewer global loads |
| `gpu_register` | 32x32 block tile, 2x2 per thread | higher arithmetic intensity |
| `gpu_cublas` | `cublasDgemm` | vendor tuned baseline |

FP64 tensor cores are not used here: on Ampere and newer data-center GPUs the
DMMA path needs architecture specific PTX and is intentionally left to a
follow-up lab. Consumer Ada/Blackwell parts have strongly reduced FP64
throughput, so cublas numbers are not comparable across SKUs.

## Build and run

```bash
cmake --build build --target lab05_matrix_multiply lab05_matrix_multiply_test
./build/labs/05-fp64-matrix-multiply/lab05_matrix_multiply 512
ctest --test-dir build -R lab05 --output-on-failure
```

`tests/test_precision.cpp` compares the CUDA variants against a `long double`
reference accumulated on the CPU.
