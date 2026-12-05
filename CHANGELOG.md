# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- CMake build for Windows/Linux with optional CUDA backend.
- FP64 CPU reference implementation: vector/matrix primitives, Black-Scholes
  pricing and Greeks, implied volatility, Monte Carlo pricing, VaR/ES and
  portfolio statistics.
- CUDA runtime wrappers: device discovery, FP64 vector add, CUB reduction,
  cuBLAS dot product and DGEMM, batched Black-Scholes pricing.
- Laboratory projects 01-05: device query, vector add, reduction, dot product
  and matrix multiplication (naive, shared-memory tiled, register tiled,
  cuBLAS).
- Unit, numerical and reproducibility tests registered with CTest. GPU checks
  skip gracefully when no device is present.
- GitHub Actions: Linux CUDA build, CPU-only tests, Windows MSVC + CUDA build
  and a manual self-hosted GPU workflow.

## [0.1.0] - 2026-12-06

Initial repository skeleton.
