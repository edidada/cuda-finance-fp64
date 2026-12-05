# Benchmark results

This directory stores machine readable results and the short reports generated
from them.

Layout (see the root `README.md`):

```text
results/
├── cpu/
│   ├── scalar/
│   ├── avx2/
│   ├── avx512/
│   └── openmp/
├── volta/
├── ampere/
├── hopper/
├── ada/
├── blackwell/
└── comparison/
    ├── fp64-throughput.csv
    ├── pricing-throughput.csv
    ├── monte-carlo-throughput.csv
    ├── numerical-accuracy.csv
    └── performance-report.md
```

Every record must include: GPU model, driver, CUDA version, compile flags,
problem size, random seed and precision mode. Results produced on a CPU-only
GitHub runner are not representative and must not be mixed with GPU results.
