add_library(lab04_dot_product_core STATIC
  src/dot_product_cpu.cpp
  src/dot_product_gpu.cu)

target_include_directories(lab04_dot_product_core
  PUBLIC include "${PROJECT_SOURCE_DIR}/include"
  PRIVATE internal)
target_link_libraries(lab04_dot_product_core
  PUBLIC finance_compile_options CUDA::cudart
  PRIVATE CUDA::cublas)
set_target_properties(lab04_dot_product_core PROPERTIES
  CUDA_SEPARABLE_COMPILATION OFF
  CUDA_RUNTIME_LIBRARY Shared)

add_executable(lab04_dot_product src/main.cpp)
target_link_libraries(lab04_dot_product PRIVATE lab04_dot_product_core)

add_executable(lab04_dot_product_test tests/test_correctness.cpp)
target_link_libraries(lab04_dot_product_test PRIVATE lab04_dot_product_core)
target_include_directories(lab04_dot_product_test PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/support")
finance_register_test(lab04_dot_product_test)

add_executable(lab04_dot_product_bench benchmarks/bench_dot_product.cpp)
target_link_libraries(lab04_dot_product_bench PRIVATE lab04_dot_product_core)
