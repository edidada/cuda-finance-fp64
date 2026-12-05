if(FINANCE_BUILD_TESTS)
  enable_testing()

  function(finance_register_test target)
    add_test(NAME ${target} COMMAND ${target})
    set_tests_properties(${target} PROPERTIES TIMEOUT 600)
  endfunction()
endif()
