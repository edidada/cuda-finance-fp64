# cuda-finance-fp64

[![build-linux](https://github.com/edidada/cuda-finance-fp64/actions/workflows/build-linux.yml/badge.svg)](https://github.com/edidada/cuda-finance-fp64/actions/workflows/build-linux.yml)
[![cpu-tests](https://github.com/edidada/cuda-finance-fp64/actions/workflows/cpu-tests.yml/badge.svg)](https://github.com/edidada/cuda-finance-fp64/actions/workflows/cpu-tests.yml)
[![build-windows](https://github.com/edidada/cuda-finance-fp64/actions/workflows/build-windows.yml/badge.svg)](https://github.com/edidada/cuda-finance-fp64/actions/workflows/build-windows.yml)

## 1. 项目定位

NVIDIA GPU + CUDA + FP64 金融双精度科学计算引擎。

GitHub Description: A high-performance financial computing engine and research laboratory using NVIDIA CUDA, FP64 numerical algorithms, Monte Carlo simulations, derivatives pricing, portfolio optimization, and risk analytics.

技术栈：C++17/20、CUDA C++、CMake、cuBLAS、cuSOLVER、cuRAND、cuFFT、CUB、NCCL。CPU 参考实现与 GPU 优化实现并行维护，支持 Windows/Linux。

## 2. 总体架构

金融业务层 → 金融数值算法层 → 高性能计算层 → CUDA 运行时与数学库 → NVIDIA GPU。

## 3. 工程目录

```text
cuda-finance-fp64/
├── README.md
├── LICENSE
├── CHANGELOG.md
├── ROADMAP.md
├── CONTRIBUTING.md
├── CMakeLists.txt
├── CMakePresets.json
├── .gitignore
├── .clang-format
├── .clang-tidy
├── .github/workflows/
│   ├── build-linux.yml
│   ├── build-windows.yml
│   ├── cpu-tests.yml
│   └── gpu-tests.yml
├── cmake/
│   ├── CUDAConfig.cmake
│   ├── GPUArchitecture.cmake
│   ├── CompilerOptions.cmake
│   ├── Dependencies.cmake
│   └── Testing.cmake
├── include/finance/
│   ├── engine.hpp
│   ├── types.hpp
│   ├── config.hpp
│   ├── error.hpp
│   ├── pricing.hpp
│   ├── risk.hpp
│   ├── portfolio.hpp
│   └── market_data.hpp
├── src/
│   ├── CMakeLists.txt
│   ├── core/
│   │   ├── engine.cpp
│   │   ├── config.cpp
│   │   ├── error.cpp
│   │   └── logger.cpp
│   ├── internal/
│   │   ├── cuda_check.hpp
│   │   ├── cuda_context.hpp
│   │   ├── device_buffer.hpp
│   │   ├── pinned_buffer.hpp
│   │   ├── stream_pool.hpp
│   │   ├── event_timer.hpp
│   │   └── numeric_traits.hpp
│   ├── runtime/
│   │   ├── device_manager.cpp
│   │   ├── cuda_context.cpp
│   │   ├── memory_pool.cu
│   │   ├── stream_pool.cpp
│   │   ├── event_timer.cpp
│   │   ├── cuda_graph.cpp
│   │   └── task_scheduler.cpp
│   ├── math/
│   │   ├── vector_ops.cu
│   │   ├── matrix_ops.cu
│   │   ├── reduction.cu
│   │   ├── scan.cu
│   │   ├── sorting.cu
│   │   ├── interpolation.cu
│   │   ├── integration.cu
│   │   ├── root_finding.cu
│   │   ├── statistics.cu
│   │   ├── covariance.cu
│   │   └── compensated_sum.cu
│   ├── linalg/
│   │   ├── dgemm.cu
│   │   ├── dgemv.cu
│   │   ├── cholesky.cu
│   │   ├── lu_decomposition.cu
│   │   ├── qr_decomposition.cu
│   │   ├── eigenvalue.cu
│   │   └── linear_solver.cu
│   ├── random/
│   │   ├── philox.cu
│   │   ├── sobol.cu
│   │   ├── normal_distribution.cu
│   │   └── correlated_random.cu
│   ├── models/
│   │   ├── black_scholes.cu
│   │   ├── geometric_brownian.cu
│   │   ├── heston.cu
│   │   ├── vasicek.cu
│   │   ├── hull_white.cu
│   │   └── cir.cu
│   ├── pricing/
│   │   ├── european_option.cu
│   │   ├── american_option.cu
│   │   ├── asian_option.cu
│   │   ├── barrier_option.cu
│   │   ├── bond_pricing.cu
│   │   ├── interest_rate_swap.cu
│   │   ├── implied_volatility.cu
│   │   └── greeks.cu
│   ├── monte_carlo/
│   │   ├── path_generator.cu
│   │   ├── payoff.cu
│   │   ├── simulation_engine.cu
│   │   ├── antithetic_variates.cu
│   │   ├── control_variates.cu
│   │   └── confidence_interval.cu
│   ├── pde/
│   │   ├── finite_difference.cu
│   │   ├── crank_nicolson.cu
│   │   ├── tridiagonal_solver.cu
│   │   └── boundary_conditions.cu
│   ├── risk/
│   │   ├── historical_var.cu
│   │   ├── parametric_var.cu
│   │   ├── monte_carlo_var.cu
│   │   ├── expected_shortfall.cu
│   │   ├── stress_testing.cu
│   │   ├── scenario_analysis.cu
│   │   ├── credit_risk.cu
│   │   └── exposure_profile.cu
│   ├── portfolio/
│   │   ├── portfolio_return.cu
│   │   ├── portfolio_variance.cu
│   │   ├── markowitz.cu
│   │   ├── efficient_frontier.cu
│   │   ├── risk_parity.cu
│   │   └── factor_model.cu
│   ├── optimization/
│   │   ├── gradient_descent.cu
│   │   ├── newton_method.cu
│   │   ├── conjugate_gradient.cu
│   │   └── model_calibration.cu
│   ├── backend/
│   │   ├── cpu/
│   │   │   ├── vector_ops.cpp
│   │   │   ├── matrix_ops.cpp
│   │   │   ├── black_scholes.cpp
│   │   │   ├── monte_carlo.cpp
│   │   │   └── risk_engine.cpp
│   │   └── nvidia/
│   │       ├── cublas_backend.cu
│   │       ├── cusolver_backend.cu
│   │       ├── curand_backend.cu
│   │       ├── cufft_backend.cu
│   │       ├── cusparse_backend.cu
│   │       └── nccl_backend.cu
│   └── market_data/
│       ├── csv_reader.cpp
│       ├── parquet_reader.cpp
│       ├── yield_curve.cpp
│       ├── volatility_surface.cpp
│       └── market_snapshot.cpp
├── labs/
│   ├── 01-device-query/
│   ├── 02-fp64-vector-add/
│   ├── 03-fp64-array-reduction/
│   ├── 04-fp64-dot-product/
│   ├── 05-fp64-matrix-multiply/
│   ├── 06-shared-memory/
│   ├── 07-warp-reduction/
│   ├── 08-memory-coalescing/
│   ├── 09-cuda-streams/
│   ├── 10-cublas-dgemm/
│   ├── 11-cusolver-cholesky/
│   ├── 12-curand-monte-carlo/
│   ├── 13-black-scholes/
│   ├── 14-option-greeks/
│   ├── 15-implied-volatility/
│   ├── 16-monte-carlo-pricing/
│   ├── 17-pde-option-pricing/
│   ├── 18-portfolio-covariance/
│   ├── 19-value-at-risk/
│   ├── 20-expected-shortfall/
│   ├── 21-portfolio-optimization/
│   ├── 22-fp64-tensor-core/
│   ├── 23-multi-gpu/
│   ├── 24-cuda-graph/
│   └── 25-fp64-precision-analysis/
├── apps/
│   ├── pricing-cli/main.cpp
│   ├── risk-cli/main.cpp
│   ├── portfolio-cli/main.cpp
│   └── gpu-info/main.cpp
├── bindings/
│   ├── python/
│   │   ├── bindings.cpp
│   │   └── pyproject.toml
│   └── c/
│       ├── finance_c.h
│       └── finance_c.cpp
├── tests/
│   ├── unit/
│   │   ├── test_vector_ops.cpp
│   │   ├── test_matrix_ops.cpp
│   │   ├── test_black_scholes.cpp
│   │   ├── test_monte_carlo.cpp
│   │   └── test_var.cpp
│   ├── integration/
│   │   ├── test_pricing_engine.cpp
│   │   └── test_risk_engine.cpp
│   ├── numerical/
│   │   ├── test_fp64_accuracy.cpp
│   │   ├── test_rounding_error.cpp
│   │   ├── test_convergence.cpp
│   │   └── test_reproducibility.cpp
│   └── reference/
│       ├── quantlib_reference.cpp
│       └── mpmath_reference.py
├── benchmarks/
│   ├── micro/
│   │   ├── bench_fp64_flops.cu
│   │   ├── bench_memory_bandwidth.cu
│   │   ├── bench_dgemm.cu
│   │   └── bench_reduction.cu
│   ├── finance/
│   │   ├── bench_black_scholes.cpp
│   │   ├── bench_monte_carlo.cpp
│   │   ├── bench_var.cpp
│   │   └── bench_portfolio.cpp
│   ├── multi_gpu/bench_scalability.cu
│   └── results/README.md
├── datasets/
│   ├── README.md
│   ├── synthetic/
│   ├── market/
│   ├── portfolios/
│   ├── scenarios/
│   └── reference/
├── scripts/
│   ├── build-linux.sh
│   ├── build-windows.ps1
│   ├── detect-gpu.py
│   ├── generate-dataset.py
│   ├── download-market-data.py
│   ├── run-benchmarks.py
│   ├── profile-nsys.sh
│   ├── profile-ncu.sh
│   └── generate-report.py
├── docker/
│   ├── Dockerfile.cuda
│   └── Dockerfile.dev
├── configs/
│   ├── engine.yaml
│   ├── pricing.yaml
│   ├── risk.yaml
│   └── benchmark.yaml
└── docs/
    ├── architecture/
    │   ├── architecture.md
    │   ├── high-level-design.md
    │   ├── detailed-design.md
    │   └── module-dependencies.md
    ├── cuda/
    │   ├── gpu-architecture.md
    │   ├── fp64-hardware.md
    │   ├── memory-model.md
    │   ├── ptx-and-sass.md
    │   └── tensor-core-fp64.md
    ├── mathematics/
    │   ├── numerical-analysis.md
    │   ├── floating-point-error.md
    │   ├── linear-algebra.md
    │   └── stochastic-calculus.md
    ├── finance/
    │   ├── derivatives-pricing.md
    │   ├── monte-carlo.md
    │   ├── risk-management.md
    │   └── portfolio-theory.md
    ├── performance/
    │   ├── benchmark-methodology.md
    │   ├── roofline-model.md
    │   ├── gpu-comparison.md
    │   └── performance-report.md
    └── adr/
        ├── ADR-001-cuda-backend.md
        ├── ADR-002-fp64-first.md
        ├── ADR-003-cpu-reference.md
        └── ADR-004-multi-gpu.md
```

## 4. 金融计算模块

| 模块 | 业务场景 | 计算内容 |
|---|---|---|
| pricing | 衍生品定价 | Black-Scholes、Greeks、隐含波动率 |
| monte_carlo | 随机模拟 | 路径生成、方差缩减、置信区间 |
| risk | 市场风险 | VaR、ES、压力测试 |
| portfolio | 资产配置 | 协方差、Markowitz、风险平价 |
| pde | 复杂期权定价 | 有限差分、Crank-Nicolson |
| models | 金融建模 | GBM、Heston、Vasicek、Hull-White、CIR |
| optimization | 参数校准 | 梯度下降、牛顿法、共轭梯度 |
| linalg | 数学基础 | 矩阵分解、线性方程组 |
| random | 随机场景 | Philox、Sobol、相关随机数 |
| market_data | 市场数据 | 收益率曲线、波动率曲面 |

## 5. Lab 标准目录

```text
05-fp64-matrix-multiply/
├── README.md
├── CMakeLists.txt
├── include/matrix_multiply.hpp
├── internal/kernel_config.cuh
├── src/
│   ├── main.cpp
│   ├── matrix_cpu_naive.cpp
│   ├── matrix_cpu_openmp.cpp
│   ├── matrix_gpu_naive.cu
│   ├── matrix_gpu_tiled.cu
│   ├── matrix_gpu_register.cu
│   ├── matrix_gpu_warp.cu
│   ├── matrix_gpu_cublas.cu
│   └── matrix_gpu_tensor_core.cu
├── tests/
│   ├── test_correctness.cpp
│   └── test_precision.cpp
├── benchmarks/bench_matrix.cpp
├── results/
│   ├── benchmark.csv
│   └── performance.md
└── docs/
    ├── algorithm.md
    ├── optimization.md
    └── numerical_error.md
```

## 6. FP64 性能优化路线

1. CPU Scalar FP64：C++ double 基准实现。
2. CPU SIMD：AVX2、AVX-512、FMA。
3. CPU 多线程：OpenMP。
4. CUDA Naive Kernel：基础并行。
5. CUDA Memory Optimization：合并访存、Shared Memory、Tiling。
6. CUDA Warp Optimization：Warp Shuffle、寄存器优化。
7. CUDA Math Libraries：cuBLAS、cuSOLVER、cuRAND。
8. FP64 Tensor Core：仅在支持原生 FP64 Tensor Core 的硬件上使用。
9. CUDA Stream / Graph：异步执行、计算与传输重叠。
10. Multi-GPU：NCCL、任务分片、扩展效率。

## 7. GPU 硬件适配

| GPU | 架构 | Compute Capability | 用途 |
|---|---|---|---|
| V100 | Volta | 7.0 | 传统 FP64 HPC |
| A100/A800 | Ampere | 8.0 | FP64、FP64 Tensor Core |
| H100/H800/H200 | Hopper | 9.0 | FP64 科学计算 |
| B200 | Blackwell | 10.0 | 新架构及 FP64 模拟研究 |
| RTX 4090 | Ada | 8.9 | CUDA 功能验证 |
| RTX 5090 | Blackwell | 12.0 | CUDA 功能验证 |

原生 FP64、FP64 Tensor Core、模拟 FP64 必须分别测试。支持 FP64 不代表具备高 FP64 吞吐量。旧 GPU 需要匹配支持其架构的 CUDA Toolkit。具体硬件规格和工具链兼容性需在实施时核实。

## 8. NVIDIA SDK API

| 库 | API | 用途 |
|---|---|---|
| CUDA Runtime | cudaMalloc、cudaMemcpy | 内存管理 |
| CUDA Runtime | cudaStreamCreate、cudaEventElapsedTime | 异步与计时 |
| cuBLAS | cublasDgemm、cublasDgemv、cublasDdot | 线性代数 |
| cuSOLVER | cusolverDnDpotrf、cusolverDnDgetrf | 矩阵分解 |
| cuRAND | curandGenerateNormalDouble | 随机数 |
| cuFFT | cufftExecZ2Z | 双精度 FFT |
| cuSPARSE | cusparseSpMV | 稀疏矩阵 |
| NCCL | ncclAllReduce | 多 GPU 归约 |
| CUB | DeviceReduce、DeviceRadixSort | 归约与排序 |
| Thrust | thrust::transform | 并行数据处理 |

参考资料：

- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA Samples](https://github.com/NVIDIA/cuda-samples)
- [CUDA Library Samples](https://github.com/NVIDIA/CUDALibrarySamples)
- [cuBLAS](https://docs.nvidia.com/cuda/cublas/)
- [CUTLASS](https://github.com/NVIDIA/cutlass)
- [CCCL](https://github.com/NVIDIA/cccl)
- [QuantLib](https://github.com/lballabio/QuantLib)

## 9. 性能与精度指标

| 指标 | 单位 |
|---|---|
| FP64 Throughput | GFLOPS / TFLOPS |
| Memory Bandwidth | GB/s |
| Kernel Latency | us / ms |
| End-to-End Latency | ms |
| Options Throughput | options/s |
| Simulation Throughput | paths/s |
| Scenario Throughput | scenarios/s |
| Speedup | 倍数 |
| Absolute Error | 数值 |
| Relative Error | % |
| ULP Error | ULP |
| GPU Memory Usage | MB / GB |
| Power Efficiency | GFLOPS/W |
| Multi-GPU Efficiency | % |

记录 GPU 型号、驱动、CUDA 版本、编译参数、数据规模、随机种子、精度模式。按适用性选择指标，并使用高精度参考值、解析解或 QuantLib 验证结果。

```text
benchmarks/results/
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

FP64 适合定价、风险建模及科学计算；银行账务、余额、清结算等需要十进制精确计算的场景应采用定点数或 Decimal。

## 10. 开发里程碑

| 版本 | 内容 |
|---|---|
| V0.1 | CUDA 基础、FP64 向量计算 |
| V0.2 | 矩阵计算、并行归约 |
| V0.3 | CUDA 数学库封装 |
| V0.4 | Black-Scholes、Greeks |
| V0.5 | Monte Carlo |
| V0.6 | PDE、有限差分 |
| V0.7 | VaR、ES、压力测试 |
| V0.8 | 投资组合、模型校准 |
| V0.9 | 多 GPU、性能优化 |
| V1.0 | API、测试、文档、部署 |

## 11. 关联仓库

| Repo | 定位 |
|---|---|
| financial-core-platform | Java 金融核心业务系统 |
| financial-risk-engine | 风险业务与任务调度 |
| systems-hpc-lab | CPU、ASM、SIMD 高性能计算 |
| cuda-finance-fp64 | NVIDIA GPU 金融双精度计算 |

通过 JNI、C ABI 或 gRPC 接入 Java 金融系统。初期优先实现 labs/01 至 labs/05、CPU 参考实现、CUDA 基础封装与 FP64 性能测试。

## 12. 当前实现状态

首个可编译版本已实现以下子集，其余模块按 `ROADMAP.md` 迭代：

- 构建系统：CMake + CMakePresets，Windows/Linux，CUDA 可选。
- 公共 API：`finance::Engine`、配置、错误、定价、风险、组合、市场数据。
- CPU 参考实现：向量/矩阵运算、Black-Scholes 与 Greeks、隐含波动率、
  Monte Carlo 定价、历史/参数 VaR、ES、协方差与组合波动率。
- CUDA 基础封装：设备查询、FP64 向量加、CUB 归约、cuBLAS 点积与 DGEMM、
  批量 Black-Scholes 定价。
- Labs 01-05：设备查询、FP64 向量加、数组归约、点积、矩阵乘法
  （naive / shared-memory tiled / register tiled / cuBLAS）。
- 测试：单元、数值精度、收敛性与可复现性测试；无 GPU 时 GPU 用例自动跳过。
- CI：Linux CUDA 编译、CPU 测试、Windows MSVC + CUDA 编译；GPU 测试工作流
  使用 self-hosted runner 手动触发，无 self-hosted 时可使用 Modal serverless
  GPU（见 `docs/ci/gpu-testing.md`）。

本地不要求安装 CUDA：所有编译验证在 GitHub Actions 中完成。普通 CPU 构建：

```bash
cmake -S . -B build -DFINANCE_ENABLE_CUDA=OFF -DFINANCE_BUILD_LABS=OFF
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

