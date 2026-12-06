# GPU testing without a self-hosted runner

GitHub-hosted `ubuntu-*` / `windows-*` runners have **no NVIDIA GPU**. They can
compile CUDA with `nvcc`, and the Linux + Windows workflows already do that, but
they cannot execute kernels.

The repository therefore supports three ways to run the GPU suite.

## 1. Modal - serverless GPU (recommended)

No machine to maintain, billed per second, free monthly credit is enough for
this correctness suite.

One-time setup:

```bash
pip install "modal>=0.73"
modal token new
```

Copy the generated token ID/secret into the repository:

`Settings -> Secrets and variables -> Actions -> New repository secret`

- `MODAL_TOKEN_ID`
- `MODAL_TOKEN_SECRET`

Then run **Actions -> gpu-tests-modal -> Run workflow**. The workflow skips
itself with a warning when the secrets are absent, so it never breaks normal CI.

Local run (from the repository root, requires a Modal token):

```bash
modal run scripts/modal_gpu_tests.py                 # default: T4
MODAL_GPU=A100 modal run scripts/modal_gpu_tests.py  # pick another GPU
```

The image is built on Modal's CPU workers (CUDA compilation does not need a
GPU), then the selected GPU is attached only for the tests. The first run takes
a few minutes because of the CUDA build; later runs reuse the cached image until
the repository changes.

| GPU | Architecture |
|---|---|
| T4 | `75` |
| L4 | `89` |
| A10G | `86` |
| A100 | `80` |
| H100 | `90` |

Cost note: T4 is the cheapest option and supports native FP64, which is enough
for correctness tests. Real performance benchmarking must use the same GPU model
as the target deployment and should be recorded in
`labs/05-fp64-matrix-multiply/results/benchmark.csv`.

## 2. Temporary cloud GPU + self-hosted runner

Rent a GPU by the hour (RunPod, Vast.ai, AutoDL, Lambda, an AWS/GCP/Azure GPU
instance), register it as a runner, run the manual `gpu-tests` workflow, then
destroy the instance.

On the rented Linux machine:

```bash
# Runner version must match https://github.com/actions/runner/releases
mkdir actions-runner && cd actions-runner
curl -o runner.tar.gz -L <actions-runner-linux-x64-*.tar.gz URL>
tar xzf runner.tar.gz

# Get the registration token from:
# Settings -> Actions -> Runners -> New self-hosted runner
./config.sh \
  --url https://github.com/edidada/cuda-finance-fp64 \
  --token <RUNNER_TOKEN> \
  --labels self-hosted,linux,gpu \
  --unattended

# Foreground test, then install as a service if needed
./run.sh
```

Then run **Actions -> gpu-tests**. The workflow already targets
`runs-on: [self-hosted, linux, gpu]`.

Cost control:

- Prefer spot / interruptible instances.
- Stop or delete the instance immediately after the run.
- Do not leave the runner registered to a machine that is usually offline,
  otherwise queued GPU jobs will wait forever.

## 3. Free notebook GPUs (manual)

Google Colab or Kaggle Notebooks provide free GPUs. This is useful for:

- quickly checking a kernel or a Lab,
- reproducing a user report,
- running a one-off benchmark.

It is not CI: there is no GitHub status check and no automatic trigger. Clone
the repository in the notebook and run:

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DFINANCE_ENABLE_CUDA=ON \
  -DFINANCE_CUDA_ARCHITECTURES=75   # adjust to the notebook GPU
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

## What already runs without a GPU

- `build-linux`: CUDA 12.4 container, compiles the library, apps, benchmarks,
  labs and links every CUDA translation unit; runs all CPU tests.
- `build-windows`: MSVC + CUDA 12.9 compile on a hosted runner.
- `cpu-tests`: CPU reference build and the complete CPU test suite.

GPU test binaries skip device-dependent checks automatically when
`cudaGetDeviceCount` returns no usable device, so all three workflows stay green
on hosted runners.
