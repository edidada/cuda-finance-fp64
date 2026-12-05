# Optimization notes

- **Occupancy**: the tiled kernel uses two 16x16 FP64 tiles (4 KiB) per block;
  the register kernel uses two 32x32 tiles (16 KiB) per block. Both are well
  below the 48 KiB default shared-memory limit on Volta/Ampere.
- **Bank conflicts**: adjacent threads read adjacent columns of `tile_b`; the
  row stride of 16 or 32 doubles maps to 2 or 4 banks per thread group. Padding
  to 33 columns removes the residual conflicts at the cost of one extra column
  of shared memory.
- **Register tiling**: 2x2 is a teaching step. Production kernels use 4x4 or
  8x8 thread tiles plus double buffering / `cp.async` on Ampere+.
- **FP64 throughput**: V100, A100 and H100 have dedicated FP64 pipelines;
  consumer cards (RTX 4090, RTX 5090) run FP64 at a small fraction of FP32.
  Always record the SKU when publishing numbers.
- **Tensor cores**: native FP64 tensor core MMA is available on A100/H100
  data-center parts. It requires CUTLASS or architecture specific PTX; it is
  not exercised by this lab.
- **Streams and graphs**: for batched pricing workloads, launch independent
  GEMMs on separate streams or capture the sequence in a CUDA graph to reduce
  CPU launch overhead.
