add_library(finance_test_support INTERFACE)
target_include_directories(finance_test_support INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}/support")

function(finance_add_test_executable name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE finance_core finance_test_support)
  finance_register_test(${name})
endfunction()

finance_add_test_executable(test_config unit/test_config.cpp)
finance_add_test_executable(test_vector_ops unit/test_vector_ops.cpp)
finance_add_test_executable(test_matrix_ops unit/test_matrix_ops.cpp)
finance_add_test_executable(test_black_scholes unit/test_black_scholes.cpp)
finance_add_test_executable(test_monte_carlo unit/test_monte_carlo.cpp)
finance_add_test_executable(test_var unit/test_var.cpp)
finance_add_test_executable(test_portfolio unit/test_portfolio.cpp)
finance_add_test_executable(test_market_data unit/test_market_data.cpp)

finance_add_test_executable(test_fp64_accuracy numerical/test_fp64_accuracy.cpp)
finance_add_test_executable(test_convergence numerical/test_convergence.cpp)
finance_add_test_executable(test_reproducibility numerical/test_reproducibility.cpp)
