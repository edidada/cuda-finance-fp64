cmake_minimum_required(VERSION 3.22)

project(
  cuda_finance_fp64
  VERSION 0.1.0
  DESCRIPTION "CUDA FP64 financial computing engine and research laboratory"
  LANGUAGES CXX
)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

option(FINANCE_ENABLE_CUDA "Build the CUDA backend and CUDA labs" ON)
option(FINANCE_BUILD_APPS "Build command line applications" ON)
option(FINANCE_BUILD_TESTS "Build tests and register them with CTest" ON)
option(FINANCE_BUILD_BENCHMARKS "Build benchmark executables" ON)
option(FINANCE_BUILD_LABS "Build the CUDA laboratory projects" ON)
option(FINANCE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(FINANCE_ENABLE_OPENMP "Enable OpenMP for selected CPU reference code" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(CheckLanguage)
set(FINANCE_HAS_CUDA OFF)
if(FINANCE_ENABLE_CUDA)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(FINANCE_HAS_CUDA ON)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
  else()
    message(WARNING
      "FINANCE_ENABLE_CUDA=ON but no CUDA compiler was found. "
      "The CPU reference implementation will still be built.")
  endif()
endif()

include(CompilerOptions)
include(GPUArchitecture)
include(Dependencies)
include(Testing)

if(FINANCE_ENABLE_OPENMP)
  find_package(OpenMP QUIET)
endif()

if(FINANCE_HAS_CUDA)
  target_compile_definitions(finance_compile_options INTERFACE FINANCE_HAS_CUDA=1)
else()
  target_compile_definitions(finance_compile_options INTERFACE FINANCE_HAS_CUDA=0)
endif()

add_subdirectory(src)

if(FINANCE_BUILD_APPS)
  add_subdirectory(apps)
endif()

if(FINANCE_BUILD_TESTS)
  add_subdirectory(tests)
endif()

if(FINANCE_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()

if(FINANCE_BUILD_LABS AND FINANCE_HAS_CUDA)
  add_subdirectory(labs)
endif()

include(GNUInstallDirs)
install(TARGETS finance_core
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/finance DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

message(STATUS "cuda-finance-fp64 ${PROJECT_VERSION}")
message(STATUS "  CUDA backend : ${FINANCE_HAS_CUDA}")
message(STATUS "  CUDA archs   : ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "  OpenMP       : ${OpenMP_CXX_FOUND}")
message(STATUS "  tests        : ${FINANCE_BUILD_TESTS}")
