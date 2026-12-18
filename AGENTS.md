# Agent Instructions

- Read `README.md` before planning or changing this repository.
- Target hardware is NVIDIA GTX 1660 Ti Max-Q (Turing `TU116`, `sm_75`, no Tensor Cores, no hardware BF16, 6 GB GDDR6, 60 W TDP).
- Build inside `nvidia/cuda:12.6.3-devel-ubuntu24.04` with `-DCMAKE_CUDA_ARCHITECTURES=75`.
- Before running GPU binaries or benchmarks on a shared host, verify free VRAM headroom with `nvidia-smi` (and unload any resident instance via `POST /v1/unload` if needed).
- Never use `CUBLAS_COMPUTE_16F` default on TU116 (`cuBLAS 12.6` falls back to 0.62 TFLOP/s); use `CUBLAS_COMPUTE_16F_PEDANTIC` (9.05 TFLOP/s) or `CUBLAS_COMPUTE_32I` DP4A (15.70 TOP/s sustained).
