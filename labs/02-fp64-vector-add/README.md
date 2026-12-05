# Lab 02 - FP64 vector add

The "hello world" of FP64 GPU computing: `out[i] = a[i] + b[i]`.

Implemented variants:

1. `vector_add_cpu` - scalar C++ reference.
2. `vector_add_gpu` - one thread per element, coalesced FP64 loads/stores.

The benchmark reports effective bandwidth (3 x 8 bytes per element) and compares
against the CPU reference.

## Build and run

```bash
cmake --build build --target lab02_vector_add lab02_vector_add_test
./build/labs/02-fp64-vector-add/lab02_vector_add
ctest --test-dir build -R lab02 --output-on-failure
```

GPU execution is skipped automatically when no device is visible.
