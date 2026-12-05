add_library(lab05_matrix_multiply_core STATIC
  src/matrix_cpu_naive.cpp
  src/matrix_cpu_openmp.cpp
  src/matrix_gpu_naive.cu
  src/matrix_gpu_tiled.cu
  src/matrix_gpu_register.cu
  src/matrix_gpu_cublas.cu)

target_include_directories(lab05_matrix_multiply_core
  PUBLIC include "${PROJECT_SOURCE_DIR}/include"
  PRIVATE internal)
target_link_libraries(lab05_matrix_multiply_core
  PUBLIC finance_compile_options CUDA::cudart
  PRIVATE CUDA::cublas)
if(OpenMP_CXX_FOUND)
  target_link_libraries(lab05_matrix_multiply_core PRIVATE OpenMP::OpenMP_CXX)
endif()
set_target_properties(lab05_matrix_multiply_core PROPERTIES
  CUDA_SEPARABLE_COMPILATION OFF
  CUDA_RUNTIME_LIBRARY Shared)

add_executable(lab05_matrix_multiply src/main.cpp)
target_link_libraries(lab05_matrix_multiply PRIVATE lab05_matrix_multiply_core)

add_executable(lab05_matrix_multiply_test tests/test_correctness.cpp)
target_link_libraries(lab05_matrix_multiply_test
  PRIVATE lab05_matrix_multiply_core)
target_include_directories(lab05_matrix_multiply_test PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/support")
finance_register_test(lab05_matrix_multiply_test)

add_executable(lab05_matrix_multiply_precision_test tests/test_precision.cpp)
target_link_libraries(lab05_matrix_multiply_precision_test
  PRIVATE lab05_matrix_multiply_core)
target_include_directories(lab05_matrix_multiply_precision_test PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/support")
finance_register_test(lab05_matrix_multiply_precision_test)

add_executable(lab05_matrix_multiply_bench benchmarks/bench_matrix.cpp)
target_link_libraries(lab05_matrix_multiply_bench
  PRIVATE lab05_matrix_multiply_core)
