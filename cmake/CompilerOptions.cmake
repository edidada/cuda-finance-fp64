add_library(finance_compile_options INTERFACE)
target_include_directories(finance_compile_options INTERFACE
  "${PROJECT_SOURCE_DIR}/include")

if(MSVC)
  target_compile_options(finance_compile_options INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:/W3;/permissive-;/utf-8;/Zc:__cplusplus>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W3>
  )
  target_compile_definitions(finance_compile_options INTERFACE
    _CRT_SECURE_NO_WARNINGS
    NOMINMAX
    _USE_MATH_DEFINES
  )
else()
  target_compile_options(finance_compile_options INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
  )
  target_compile_options(finance_compile_options INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math>)
endif()

if(FINANCE_WARNINGS_AS_ERRORS)
  if(MSVC)
    target_compile_options(finance_compile_options INTERFACE
      $<$<COMPILE_LANGUAGE:CXX>:/WX>)
  else()
    target_compile_options(finance_compile_options INTERFACE
      $<$<COMPILE_LANGUAGE:CXX>:-Werror>)
  endif()
endif()

if(FINANCE_HAS_CUDA)
  target_compile_options(finance_compile_options INTERFACE
    $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda;--expt-relaxed-constexpr>
  )
endif()
