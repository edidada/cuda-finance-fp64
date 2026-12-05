add_library(lab02_vector_add_core STATIC
  src/vector_add_cpu.cpp
  src/vector_add_gpu.cu)

target_include_directories(lab02_vector_add_core
  PUBLIC include "${PROJECT_SOURCE_DIR}/include"
  PRIVATE internal)
target_link_libraries(lab02_vector_add_core
  PUBLIC finance_compile_options CUDA::cudart)
set_target_properties(lab02_vector_add_core PROPERTIES
  CUDA_SEPARABLE_COMPILATION OFF
  CUDA_RUNTIME_LIBRARY Shared)

add_executable(lab02_vector_add src/main.cpp)
target_link_libraries(lab02_vector_add PRIVATE lab02_vector_add_core)

add_executable(lab02_vector_add_test tests/test_correctness.cpp)
target_link_libraries(lab02_vector_add_test PRIVATE lab02_vector_add_core)
target_include_directories(lab02_vector_add_test PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/support")
finance_register_test(lab02_vector_add_test)

add_executable(lab02_vector_add_bench benchmarks/bench_vector_add.cpp)
target_link_libraries(lab02_vector_add_bench PRIVATE lab02_vector_add_core)
