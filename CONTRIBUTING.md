# Contributing

## Toolchain

- CMake >= 3.22
- C++17 compiler (MSVC 2022, GCC 11+, Clang 14+)
- CUDA Toolkit >= 12.0 for the GPU backend and labs
- Ninja or Visual Studio generators

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

CPU-only:

```bash
cmake -S . -B build-cpu -DFINANCE_ENABLE_CUDA=OFF -DFINANCE_BUILD_LABS=OFF
```

## Numerical rules

- All financial quantities use `finance::Real` (IEEE-754 binary64).
- Never enable fast-math for pricing and risk code.
- New algorithms need a CPU reference and a numerical test with an analytic,
  high precision or vendor-library reference value.
- Monte Carlo code must be reproducible from a seed; record the seed in any
  reported result.
- GPU tests must skip gracefully when no device is visible so that CPU-only CI
  stays green.

## Style

- `clang-format` with the repository `.clang-format`.
- Warnings are treated as errors in CI (`FINANCE_WARNINGS_AS_ERRORS=ON`).
- Keep CUDA kernels in `.cu` files and host glue in `.cpp` files where possible.
