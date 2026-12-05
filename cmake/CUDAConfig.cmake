# Central CUDA configuration shared by libraries, labs and benchmarks.
#
# Usage:
#   finance_enable_cuda(<target>)
#
# The helper is intentionally small: CUDA sources need the public include
# directory, the CUDA runtime and (for cuBLAS based code) cuBLAS.

function(finance_enable_cuda target)
  if(NOT FINANCE_HAS_CUDA)
    message(FATAL_ERROR "finance_enable_cuda(${target}) requires CUDA")
  endif()

  target_link_libraries(${target} PUBLIC
    finance_compile_options
    CUDA::cudart
  )
  target_link_libraries(${target} PRIVATE CUDA::cublas)
  set_target_properties(${target} PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RUNTIME_LIBRARY Shared
  )
endfunction()
