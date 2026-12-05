add_executable(pricing_cli pricing-cli/main.cpp)
target_link_libraries(pricing_cli PRIVATE finance_core)

add_executable(risk_cli risk-cli/main.cpp)
target_link_libraries(risk_cli PRIVATE finance_core)

add_executable(portfolio_cli portfolio-cli/main.cpp)
target_link_libraries(portfolio_cli PRIVATE finance_core)

if(FINANCE_HAS_CUDA)
  add_executable(gpu_info gpu-info/main.cpp)
  target_link_libraries(gpu_info PRIVATE finance_cuda)
endif()
