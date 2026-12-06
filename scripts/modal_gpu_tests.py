"""Run the CUDA test suite on a serverless GPU through Modal.

Why: GitHub-hosted runners do not expose GPUs, and not everyone wants to keep a
self-hosted runner online. Modal bills per second and includes a free monthly
credit, which is enough for the short correctness suite in this repository.

Setup (one time):

    pip install "modal>=0.73"
    modal token new          # or copy the token from the Modal dashboard

Run from the repository root:

    modal run scripts/modal_gpu_tests.py

Select another GPU through the environment:

    MODAL_GPU=A100 modal run scripts/modal_gpu_tests.py

The CUDA sources are compiled into the image at build time (CPU only), so the
GPU is only attached while the tests execute. Image layers are cached by Modal,
which keeps subsequent runs fast and cheap.
"""

from __future__ import annotations

import os
import subprocess

import modal

ARCH_BY_GPU = {
    "T4": "75",
    "L4": "89",
    "A10G": "86",
    "A100": "80",
    "H100": "90",
}

GPU_TYPE = os.environ.get("MODAL_GPU", "T4").upper()
CUDA_ARCH = ARCH_BY_GPU.get(GPU_TYPE, "75")

CUDA_IMAGE = "nvidia/cuda:12.4.1-devel-ubuntu22.04"
WORKSPACE = "/workspace"
BUILD_DIR = f"{WORKSPACE}/build"

image = (
    modal.Image.from_registry(CUDA_IMAGE)
    .apt_install(
        "ca-certificates",
        "ninja-build",
        "g++",
        "gcc",
        "make",
        "python3",
        "python3-pip",
    )
    # A current CMake knows every CUDA architecture, including Ada and Hopper.
    .run_commands(
        "python3 -m pip install --no-cache-dir 'cmake>=3.28,<4'",
        "cmake --version",
    )
    .add_local_dir(".", remote_path=WORKSPACE, copy=True)
    .run_commands(
        f"cmake -S {WORKSPACE} -B {BUILD_DIR} -G Ninja "
        "-DCMAKE_BUILD_TYPE=Release "
        "-DFINANCE_ENABLE_CUDA=ON "
        f"-DFINANCE_CUDA_ARCHITECTURES={CUDA_ARCH} "
        "-DFINANCE_WARNINGS_AS_ERRORS=ON",
        f"cmake --build {BUILD_DIR} --parallel",
    )
)

app = modal.App("cuda-finance-fp64-gpu-tests")


@app.function(image=image, gpu=GPU_TYPE, timeout=30 * 60)
def run_gpu_tests() -> None:
    """Run CTest plus a short smoke test of every lab on the GPU."""
    subprocess.run(["nvidia-smi"], check=False)
    subprocess.run(
        ["ctest", "--test-dir", BUILD_DIR, "--output-on-failure", "--timeout", "900"],
        check=True,
    )
    subprocess.run([f"{BUILD_DIR}/apps/gpu_info"], check=True)
    subprocess.run(
        [f"{BUILD_DIR}/labs/01-device-query/lab01_device_query"], check=True
    )
    subprocess.run(
        [f"{BUILD_DIR}/labs/05-fp64-matrix-multiply/lab05_matrix_multiply", "256"],
        check=True,
    )


@app.local_entrypoint()
def main() -> None:
    run_gpu_tests.remote()
