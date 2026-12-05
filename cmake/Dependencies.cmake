if(FINANCE_HAS_CUDA)
  find_package(CUDAToolkit REQUIRED)
  message(STATUS "CUDA toolkit: ${CUDAToolkit_VERSION} (${CUDAToolkit_BIN_DIR})")

  foreach(_component CUDAToolkit::cudart CUDAToolkit::cublas
                    CUDAToolkit::cusolver CUDAToolkit::curand
                    CUDAToolkit::cufft CUDAToolkit::cusparse)
    if(TARGET ${_component})
      message(STATUS "  found ${_component}")
    else()
      message(STATUS "  missing ${_component} (component not built)")
    endif()
  endforeach()
endif()
