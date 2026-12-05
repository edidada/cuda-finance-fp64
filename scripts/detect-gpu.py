#!/usr/bin/env python3
"""Print the CUDA devices visible to the local toolkit.

The script only uses the CUDA driver API through ctypes so it works without
PyCUDA or a C++ build step.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import sys


def main() -> int:
    library_name = ctypes.util.find_library("cuda")
    if not library_name:
        print("CUDA driver library not found; install the NVIDIA driver.")
        return 1

    driver = ctypes.CDLL(library_name)
    count = ctypes.c_int(0)
    if driver.cuInit(0) != 0 or driver.cuDeviceGetCount(ctypes.byref(count)) != 0:
        print("CUDA driver initialisation failed.")
        return 1

    print(f"visible CUDA devices: {count.value}")
    for index in range(count.value):
        device = ctypes.c_int(0)
        driver.cuDeviceGet(ctypes.byref(device), index)
        name = ctypes.create_string_buffer(256)
        driver.cuDeviceGetName(name, len(name), device)
        major = ctypes.c_int(0)
        minor = ctypes.c_int(0)
        driver.cuDeviceComputeCapability(
            ctypes.byref(major), ctypes.byref(minor), device
        )
        memory = ctypes.c_size_t(0)
        driver.cuDeviceTotalMem_v2(ctypes.byref(memory), device)
        print(
            f"device {index}: {name.value.decode(errors='replace')}, "
            f"sm_{major.value}{minor.value}, "
            f"{memory.value / (1024 ** 3):.2f} GiB"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
