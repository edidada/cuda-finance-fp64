param(
  [string]$BuildDir = "build",
  [string]$BuildType = "Release",
  [string]$EnableCuda = "ON",
  [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Push-Location $RootDir
try {
  cmake -S . -B $BuildDir -G "Visual Studio 17 2022" -A x64 `
    -DFINANCE_ENABLE_CUDA=$EnableCuda `
    -DFINANCE_WARNINGS_AS_ERRORS=OFF
  if ($LASTEXITCODE -ne 0) { throw "cmake configure failed" }

  cmake --build $BuildDir --config $BuildType --parallel
  if ($LASTEXITCODE -ne 0) { throw "cmake build failed" }

  if (-not $SkipTests) {
    ctest --test-dir $BuildDir -C $BuildType --output-on-failure
    if ($LASTEXITCODE -ne 0) { throw "ctest failed" }
  }
}
finally {
  Pop-Location
}
