# Roadmap

## Current status

| Version | Scope | Status |
|---|---|---|
| V0.1 | CUDA basics, FP64 vector add, device query | implemented |
| V0.2 | Matrix multiply, parallel reduction, dot product | implemented |
| V0.3 | CUDA math library wrappers (cuBLAS, CUB) | partially implemented |
| V0.4 | Black-Scholes and Greeks | CPU + CUDA batch pricing implemented |
| V0.5 | Monte Carlo pricing | CPU implemented, CUDA follow-up |
| V0.6 | PDE / finite differences | planned |
| V0.7 | VaR, ES, stress testing | CPU VaR/ES implemented |
| V0.8 | Portfolio optimization, calibration | CPU covariance implemented |
| V0.9 | Multi-GPU, performance tuning | planned |
| V1.0 | Stable API, full docs, packaging | planned |

## Next milestones

1. **Monte Carlo on the GPU** - Philox counter based RNG, antithetic and
   control variates, path generator shared by pricing and risk.
2. **cuSOLVER integration** - Cholesky (`cusolverDnDpotrf`) and LU
   (`cusolverDnDgetrf`) for covariance factorisation.
3. **cuRAND / Sobol** - reproducible quasi-random scenarios and convergence
   tests against the CPU Box-Muller sampler.
4. **PDE module** - Crank-Nicolson with a tridiagonal solver and American
   exercise support.
5. **Risk batch engine** - historical, parametric and Monte Carlo VaR on GPU
   with scenario streaming.
6. **Portfolio optimisation** - Markowitz and risk parity, validated against
   closed-form two-asset solutions.
7. **Streams, graphs and multi-GPU** - CUDA graphs for launch-bound workloads
   and NCCL for multi-GPU reductions.
8. **FP64 tensor core study** - CUTLASS/PTX DMMA on A100/H100 class hardware
   only; explicit precision and throughput comparison.
