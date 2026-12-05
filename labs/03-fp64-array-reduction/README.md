# Lab 03 - FP64 array reduction

Sums an FP64 array with four implementations:

1. scalar CPU reference,
2. GPU grid-stride loop with a shared-memory tree and one `atomicAdd` per
   block,
3. warp shuffle reduction plus one atomic per block,
4. `cub::DeviceReduce::Sum`.

FP64 addition is non-associative, so the variants do not produce bit-identical
results. The tests compare against the CPU reference with a relative tolerance
of `1e-13`; production code should choose the reduction order that matches its
numerical requirements.

## Build and run

```bash
cmake --build build --target lab03_reduction lab03_reduction_test
./build/labs/03-fp64-array-reduction/lab03_reduction
ctest --test-dir build -R lab03 --output-on-failure
```
