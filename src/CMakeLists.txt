add_library(finance_core STATIC
  core/engine.cpp
  core/config.cpp
  core/error.cpp
  core/logger.cpp
  backend/cpu/vector_ops.cpp
  backend/cpu/matrix_ops.cpp
  backend/cpu/black_scholes.cpp
  backend/cpu/monte_carlo.cpp
  backend/cpu/risk_engine.cpp
  backend/cpu/portfolio.cpp
  market_data/csv_reader.cpp
  market_data/yield_curve.cpp
  market_data/market_snapshot.cpp
)

add_library(finance::core ALIAS finance_core)

target_include_directories(finance_core
  PUBLIC "${PROJECT_SOURCE_DIR}/include"
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(finance_core PUBLIC finance_compile_options)

if(OpenMP_CXX_FOUND)
  target_link_libraries(finance_core PRIVATE OpenMP::OpenMP_CXX)
endif()

if(FINANCE_HAS_CUDA)
  target_link_libraries(finance_core PUBLIC CUDA::cudart)

  add_library(finance_cuda STATIC
    runtime/device_manager.cpp
    math/vector_ops.cu
    math/reduction.cu
    linalg/dgemm.cu
    models/black_scholes.cu
  )
  add_library(finance::cuda ALIAS finance_cuda)

  target_include_directories(finance_cuda
    PUBLIC "${PROJECT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(finance_cuda
    PUBLIC finance_core CUDA::cudart
    PRIVATE CUDA::cublas)
  set_target_properties(finance_cuda PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RUNTIME_LIBRARY Shared)
endif()
