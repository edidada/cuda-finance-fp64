if(FINANCE_HAS_CUDA)
  # 70 = Volta, 80 = Ampere (FP64 Tensor Core), 90 = Hopper.
  # Add 89/100/120 for Ada / Blackwell validation whenever the installed
  # toolkit supports those targets.
  set(FINANCE_CUDA_ARCHITECTURES "70;80;90" CACHE STRING
      "Semicolon separated list of CUDA architectures to compile for")

  set(CMAKE_CUDA_ARCHITECTURES "${FINANCE_CUDA_ARCHITECTURES}"
      CACHE STRING "CUDA architectures" FORCE)

  message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
endif()
