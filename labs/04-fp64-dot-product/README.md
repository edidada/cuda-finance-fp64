# Lab 04 - FP64 dot product

Computes `sum(a[i] * b[i])` with:

1. scalar CPU reference,
2. GPU warp-shuffle reduction (one atomic per block),
3. cuBLAS `cublasDdot`.

The cuBLAS variant is the baseline used by production pricing and risk code
when the reduction is not latency critical.

## Build and run

```bash
cmake --build build --target lab04_dot_product lab04_dot_product_test
./build/labs/04-fp64-dot-product/lab04_dot_product
ctest --test-dir build -R lab04 --output-on-failure
```
