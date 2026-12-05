# Lab 01 - Device query

Enumerates every visible CUDA device and prints the properties that matter for
FP64 financial workloads:

- compute capability (FP64 throughput differs by an order of magnitude
  between consumer and data-center parts),
- multiprocessor count and clocks,
- memory size / bus width and the theoretical bandwidth,
- whether the architecture can expose FP64 tensor cores (Ampere and newer
  data-center parts; verify the SKU, capability alone is not sufficient).

## Build and run

```bash
cmake --build build --target lab01_device_query
./build/labs/01-device-query/lab01_device_query
```

The executable returns `EXIT_FAILURE` when no device is visible, which makes it
safe to run on CPU-only build agents.
