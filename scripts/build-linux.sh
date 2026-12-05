#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root_dir}"

build_dir="${BUILD_DIR:-build}"
build_type="${BUILD_TYPE:-Release}"
generator="${CMAKE_GENERATOR:-Ninja}"

cmake -S . -B "${build_dir}" -G "${generator}" \
  -DCMAKE_BUILD_TYPE="${build_type}" \
  -DFINANCE_ENABLE_CUDA="${FINANCE_ENABLE_CUDA:-ON}" \
  -DFINANCE_WARNINGS_AS_ERRORS="${FINANCE_WARNINGS_AS_ERRORS:-ON}"

cmake --build "${build_dir}" --parallel

if [[ "${RUN_TESTS:-1}" == "1" ]]; then
  ctest --test-dir "${build_dir}" --output-on-failure
fi
