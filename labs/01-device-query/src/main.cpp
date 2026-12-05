#include <cuda_runtime.h>

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

const char* fp64_note(int major) {
  if (major >= 9) {
    return "Hopper/Blackwell class: strong native FP64 (verify SKU)";
  }
  if (major >= 8) {
    return "Ampere class: native FP64 on data-center SKUs";
  }
  if (major >= 7) {
    return "Volta/Turing class: native FP64 on GV100, limited on TU102";
  }
  return "legacy architecture";
}

}  // namespace

int main() {
  int count = 0;
  const cudaError_t status = cudaGetDeviceCount(&count);
  if (status != cudaSuccess || count == 0) {
    std::cerr << "no CUDA device available: " << cudaGetErrorString(status)
              << '\n';
    cudaGetLastError();
    return EXIT_FAILURE;
  }

  std::cout << "visible CUDA devices: " << count << "\n\n";
  for (int index = 0; index < count; ++index) {
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, index) != cudaSuccess) {
      cudaGetLastError();
      std::cerr << "device " << index << ": properties unavailable\n";
      continue;
    }

    const double memory_clock_ghz =
        static_cast<double>(properties.memoryClockRate) / 1.0e6;
    const double bandwidth =
        2.0 * memory_clock_ghz * static_cast<double>(properties.memoryBusWidth) /
        8.0;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "device             : " << index << '\n';
    std::cout << "name               : " << properties.name << '\n';
    std::cout << "compute capability : sm_" << properties.major
              << properties.minor << '\n';
    std::cout << "multiprocessors    : " << properties.multiProcessorCount
              << '\n';
    std::cout << "max clock          : "
              << static_cast<double>(properties.clockRate) / 1.0e6 << " GHz\n";
    std::cout << "global memory      : "
              << static_cast<double>(properties.totalGlobalMem) /
                     (1024.0 * 1024.0 * 1024.0)
              << " GiB\n";
    std::cout << "memory bus         : " << properties.memoryBusWidth
              << " bit\n";
    std::cout << "memory clock       : " << memory_clock_ghz << " GHz\n";
    std::cout << "peak bandwidth     : " << bandwidth << " GB/s\n";
    std::cout << "shared mem / block : " << properties.sharedMemPerBlock
              << " bytes\n";
    std::cout << "warp size          : " << properties.warpSize << '\n';
    std::cout << "FP64 note          : " << fp64_note(properties.major) << '\n';
    std::cout << "concurrent kernels : "
              << (properties.concurrentKernels != 0 ? "yes" : "no") << "\n\n";
  }
  return EXIT_SUCCESS;
}
