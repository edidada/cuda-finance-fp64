add_executable(lab01_device_query src/main.cpp)
target_link_libraries(lab01_device_query PRIVATE finance_compile_options CUDA::cudart)
