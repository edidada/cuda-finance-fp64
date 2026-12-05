add_library(lab03_reduction_core STATIC
  src/reduction_cpu.cpp
  src/reduction_gpu.cu)

target_include_directories(lab03_reduction_core
  PUBLIC include "${PROJECT_SOURCE_DIR}/include"
  PRIVATE internal)
target_link_libraries(lab03_reduction_core
  PUBLIC finance_compile_options CUDA::cudart)
set_target_properties(lab03_reduction_core PROPERTIES
  CUDA_SEPARABLE_COMPILATION OFF
  CUDA_RUNTIME_LIBRARY Shared)

add_executable(lab03_reduction src/main.cpp)
target_link_libraries(lab03_reduction PRIVATE lab03_reduction_core)

add_executable(lab03_reduction_test tests/test_correctness.cpp)
target_link_libraries(lab03_reduction_test PRIVATE lab03_reduction_core)
target_include_directories(lab03_reduction_test PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/support")
finance_register_test(lab03_reduction_test)

add_executable(lab03_reduction_bench benchmarks/bench_reduction.cpp)
target_link_libraries(lab03_reduction_bench PRIVATE lab03_reduction_core)
