add_executable(bench_black_scholes finance/bench_black_scholes.cpp)
target_link_libraries(bench_black_scholes PRIVATE finance_core)

add_executable(bench_monte_carlo finance/bench_monte_carlo.cpp)
target_link_libraries(bench_monte_carlo PRIVATE finance_core)

if(FINANCE_HAS_CUDA)
  add_executable(bench_memory_bandwidth micro/bench_memory_bandwidth.cu)
  target_link_libraries(bench_memory_bandwidth PRIVATE finance_cuda)

  add_executable(bench_dgemm micro/bench_dgemm.cu)
  target_link_libraries(bench_dgemm PRIVATE finance_cuda)
endif()
