# Optimization Methodology & Hardware Analysis

This document explains how `qwen3-asr-engine` was designed for the **NVIDIA GeForce GTX 1660 Ti with Max-Q Design** (`TU116` / `sm_75`): first measuring the silicon roofline, then diagnosing the baseline bottlenecks, making evidence-based precision decisions, implementing stage-by-stage optimizations, and quantifying how much headroom remains.

For setup, deployment, and HTTP API usage, see [../README.md](../README.md).

---

## 1. Target Silicon & Measured Roofline

The target GPU is a laptop Max-Q part with **no Tensor Cores** and **no hardware BF16**:

| Property | Value |
| --- | --- |
| Architecture / Compute Capability | Turing `TU116` / `sm_75` |
| VRAM | 6,144 MiB GDDR6 (5,748 MiB usable) |
| Power Limit / Clocks | 60 W TDP (`SW_POWER_CAP` at ~54.8 W, `SM=1410 MHz`, `MEM=6000 MHz`, `60 °C`, zero thermal throttling) |
| Theoretical GDDR6 Bandwidth | 288.0 GB/s |
| Sustained GDDR6 Bandwidth (measured) | **264.86 GB/s** (92.0% of peak) |

### Critical `cuBLAS 12.6` Microbenchmark Findings

On `M = 1600, K = 2048, N = 6144` (matching `Qwen3-ASR-1.7B` FFN):

| Compute Mode | Latency | Effective Throughput | Note |
| --- | ---: | ---: | --- |
| `CUBLAS_COMPUTE_16F` + `DEFAULT` | 64.53 ms | **0.62 TFLOP/s** | Broken fallback path on `TU116` |
| `CUBLAS_COMPUTE_16F` + `DEFAULT_TENSOR_OP` | 64.46 ms | **0.62 TFLOP/s** | Same fallback path |
| `CUBLAS_COMPUTE_32F` (FP16 in/out) | 69.13 ms | **0.58 TFLOP/s** | Avoid |
| `CUBLAS_COMPUTE_32F` (FP32) | 11.01 ms | **3.66 TFLOP/s** | Reference |
| **`CUBLAS_COMPUTE_16F_PEDANTIC`** | **4.45 ms** | **9.05 TFLOP/s** | **14.6× faster** than default `16F` (83% of 10.88 TFLOP/s peak) |
| **`CUBLAS_COMPUTE_32I` (INT8 → INT32 DP4A)** | **2.203 ms** | **18.28 TOP/s** peak | **19.61 TOP/s** on `2048×2048` (`M=3200`) |

Sustained 6-second `INT8-32I` throughput holds steady at **15.69–15.74 TOP/s** at `54.81 W` / `60 °C` with no thermal throttling. Because `TU116` decode GEMMs are heavily memory-bandwidth-bound, batch scaling on `ASR_FFN (2048×6144)` is nearly flat:

| Batch `M` | 24 | 32 | 48 | 64 | 96 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Latency (`INT8-32I`) | 0.255 ms | 0.256 ms | 0.257 ms | 0.259 ms | 0.260 ms | 0.260 ms |

---

## 2. Baseline Bottleneck Audit

The baseline stack ran **two containers** (`qwen3-asr-server` in Python + `llama.cpp` `server-cuda` `b12648` with `--models-max 1` and `parallel = 2`). On a 21-minute bilingual talk (`1,260 s`, 44 chunks), total inference took **126.4 s** (`84.1 s` ASR + `42.3 s` ForcedAligner, ~8.5% effective hardware utilization).

Five bottlenecks dominated runtime:

1. **No Tensor Core path & `BF16` emulation**: `llama.cpp` emitted its non-Tensor-Core warning (`DGGML_CUDA_FORCE_MMQ` recommended), while `ForcedAligner`'s `mmproj` ran in `BF16` on silicon without native BF16 (97% SM utilization, only 14% memory bandwidth).
2. **Low batch concurrency & bandwidth starvation**: `parallel = 2` achieved only ~45 tok/s/slot (~90 tok/s aggregate), wasting the flat-cost batch scaling shown above.
3. **Mandatory model swapping**: `--models-max 1` forced every job to load `ASR-1.7B`, unload it, load `ForcedAligner-0.6B`, and unload again.
4. **Single-stream audio encoding**: `mtmd` encoded chunks sequentially and blocked the server between chunks.
5. **Alignment over JSON + CPU**: `llama-server` serialized ~10 MB of float embeddings over HTTP JSON to Python, which performed the `[N_ts, 1024] × [5000, 1024]^T` matmul and an $O(n^2)$ monotonic repair on CPU (concurrency `1.00×`).

### Empirical Decisions (What Was Rejected & Why)

| Experiment | Measurement | Decision |
| --- | --- | --- |
| `Q5_K_M` / 4-bit weight quantization (`ASR-1.7B`) | 8-min bilingual talk: `0.138%` CER; 7-min dense numeric speech: **`2.311%` CER (59 errors, 35 insertions)**, drifting counts (`2799`: 2→4, `24G`: 3→5) | **Rejected.** Locked **8-bit `W8A8` (`INT8-32I`)** as primary precision + `FP16_PEDANTIC` for sensitive layers (`conv1`, aligner head). |
| `ForcedAligner` `mmproj` precision vs `BF16` (2,172 words) | `F16`: **0.06 ms MAE** (max 80 ms); `Q8_0`: **0.15 ms MAE** (max 80 ms) | **Accepted.** Load `mmproj` directly into `INT8-32I` to eliminate `BF16` compute on `TU116`. |
| Silero VAD pre-trimming on CPU | Talking-head videos are **98.6–99.1% speech** (trims only ~1% while costing ~18 s CPU/hr); pure-BGM clip dropped all 15 baseline-hallucinated words | **Rejected.** Replaced with a C++ 20 ms RMS pause-seeking chunker (`< 5 ms/hr`). |

---

## 3. Targeted Optimizations

### 3.1 Dual-Model VRAM Co-Residency (`4.90 GB / 5.75 GB`)

- **`tie_word_embeddings = true` on `Qwen3-ASR-1.7B`**: Stores one copy of `token_embd`/`output.weight` (**−331 MB VRAM**).
- **CPU-resident `token_embd` on `ForcedAligner-0.6B`**: Only ~450 row lookups per chunk, keeping the embedding table in host RAM (**−311 MB VRAM**).
- **`SharedArena` (`420 MB`)**: Single reusable CUDA scratch buffer shared sequentially across audio encoding, ASR prefill/decode, and ForcedAligner.
- **Paged INT8 KV Cache (`B = 44, max_seq_len = 640`)**: Per-token-head FP16 scales in `1,819 MB`. Together with `2,825 MB` of INT8 weights for both models, total VRAM peaks at **4,906–5,004 MiB** (~750 MiB safety margin).

### 3.2 Audio Frontend & Batched `qwen3a` Encoder (`src/mel.cu`, `src/audio_encoder.cu`)

- GPU Whisper-style 128-bin `log10` Mel spectrogram with Slaney filterbank and reflection padding.
- NHWC `im2col + INT8-32I` for `conv2` and `conv3` (`conv1` stays `FP16_PEDANTIC`): microbenchmark **10.22 ms / 30 s chunk** (**24× faster** than naive FP16).
- Packed batching up to 8 chunks (3,120 tokens), exploiting the architecture's independent **104-token** attention windows (`n_window_infer = 800` frames).
- Fused `W_qkv` projection and fused `fc1 → GELU → INT8` activation quantization.
- Result: **68.72 ms / 30 s chunk** (`8.25 s/hr`), cosine similarity **0.9962** vs `FP16_PEDANTIC`.

### 3.3 Continuous-Batched `Qwen3-ASR-1.7B` Decoder (`src/llm_engine.cu`)

- **Shared prompt KV prefix**: Encodes the `system` (`context`) prompt once and shares full pages across all chunks in a job.
- **Packed prefill**: Tiled shared-memory causal FlashAttention (`Br = 8, Bc = 16`) across up to 8 chunks per wave (**3,154 tok/s** on 18,354 prompt tokens, **4.5×** faster than `llama-bench` `pp512 = 694 tok/s`).
- **`B = 44` decode wave**: A 21-minute recording runs in a single concurrent wave. Uses fused `W_qkv`, fused `W_gate_up` + SwiGLU-to-INT8, fused per-head QK-RMSNorm + 1D RoPE (audio-only Qwen3-VL MRoPE reduces identically to 1D RoPE with `rope_theta = 1e6`), GQA 2:1 shared-KV FlashDecoding, pinned host metadata, and GPU `lm_head` + greedy `argmax`.
- Result: **866–879 tok/s aggregate decode** (**~9.6×** faster than baseline `parallel = 2`).

### 3.4 GPU-Native `ForcedAligner-0.6B` (`src/aligner.cu`, `src/text_utils.cpp`)

- Eliminates HTTP JSON embedding transfer, Python CPU matmul, and $O(n^2)$ monotonic repair.
- Loads both `mmproj-bf16` and `0.6B` LLM weights directly into `INT8-32I`.
- Runs packed causal forward passes with contiguous FP16 KV (no KV cache allocation), gathers only `<timestamp>` rows, applies an `FP16_PEDANTIC` `[5000, 1024]` head, and runs GPU `argmax` so only integer bin IDs (80 ms/bin) cross PCIe.
- Repairs monotonicity on CPU with $O(n \log n)$ longest non-decreasing subsequence.
- Result: **42.3 s → 11.25 s** (**3.76× speedup**, `112× RT` aligner alone).

### 3.5 Loading, Lifecycle & Client-Latency Optimizations

| Optimization | Before | After | Gain |
| --- | ---: | ---: | ---: |
| Parallel GGUF loader (`madvise(MADV_SEQUENTIAL)`, 65k `fp16` LUT, `-fno-math-errno`, fused `Q8_0/BF16 → row INT8` thread pool, host caching of `Tokenizer` & Aligner `token_embd`) | ~20.1 s reload | **1.87 s** reload (**2.12–3.77 s** cold) | **10.7× faster** |
| Resident mode (`QASR_IDLE_UNLOAD_S=0`, `QASR_PRELOAD=1`) + `POST /v1/unload` + Ollama proxy | Model swap / 5-min idle unload | `0 s` cold start (`3.7 W` idle) / **103.5 ms** yield | Zero wait in normal use |
| Lock-free atomic `/health` | Blocked during inference | **0.7–1.3 ms** | Always responsive |
| Explicit long-poll `GET /v1/jobs/{id}?wait=25&after=<p>` + per-wave progress callbacks | Fixed 3 s polling (`0–3 s` tail, `2.56 s` observed) | **5.65 ms** completion wakeup | Tail delay eliminated |

---

## 4. Measured Results & Accuracy Parity

### End-to-End Comparison (21-min Bilingual Talk, 44 Chunks, 5,553 Words)

| Stage | Baseline (`llama.cpp` + Python) | `qwen3-asr-engine` (`W8A8`) | Speedup |
| --- | ---: | ---: | ---: |
| ASR Audio Encoder (`mmproj`) | *(inside ASR)* | 3.01 s | — |
| ASR Prefill (18,354 tok) | *(inside ASR)* | 5.82 s (`3,154 tok/s`) | — |
| ASR Decode (112 steps, 4,029 tok) | *(inside ASR)* | 4.65 s (`866 tok/s`) | — |
| **ASR Subtotal** | **84.1 s** (`15.0× RT`) | **13.48 s** (`93.5× RT`) | **6.24×** |
| **ForcedAligner Subtotal** | **42.3 s** (`29.8× RT`) | **11.25 s** (`112.0× RT`) | **3.76×** |
| **Total GPU Inference** | **126.4 s** (`9.97× RT`) | **24.78 s** (`50.8× RT`) | **5.10×** |
| HTTP E2E (upload + `ffmpeg` + JSON + long-poll) | >130 s | **30.11 s** (`41.8× RT`) | **>4.3×** |

### Accuracy & Timestamp Parity vs Baseline

- **8-min bilingual tech talk** (2,172 reference tokens): normalized CER **0.276%** (`6 / 2,172`), `2,169 / 2,172` matched words, timestamp **MAE = 12.0 ms**, `p50 = 0.0 ms`, `p95 = 80.0 ms` (1 bin).
- **21-min bilingual talk** (5,566 reference tokens): `5,392 / 5,566` matched words, timestamp **MAE = 15.6 ms**, `p50 = 0.0 ms`, `p95 = 80.0 ms`.
- **7-min dense numeric speech**: improved ITN accuracy for product codes and units (`H255`, `USB 3.0`, `2799 元`, `130x150x55`) compared to the baseline.
- **Monotonicity & alignment**: **0** non-monotonic words and **0** unaligned chunks across all tested items.
- **Note on auto language detection**: On code-switched clips without an explicit `language` parameter, `Qwen3-ASR` can bias chunk-level language detection toward the dominant script of `context` (consistent with the upstream model behavior). Pass `language` or provide context matching the primary spoken language for predictable behavior.

---

## 5. Distance to the Physical Roofline

Using sustained `TU116` benchmarks (**15.70 TOP/s INT8-32I**, **9.05 TFLOP/s FP16**, **264.9 GB/s GDDR6**) while preserving model sizes (`1.7B + 0.6B`), `W8A8` precision, and `ForcedAligner`:

| Stage (21-min benchmark) | Measured | Theoretical `W8A8` Floor | Utilization | Remaining Headroom & Cause |
| --- | ---: | ---: | ---: | --- |
| ASR Audio Encoder | 3.01 s | ~1.15–1.30 s | ~40–43% | ~2.3× (`im2col`, LN/GELU memory traffic, window attention) |
| ASR Prefill | 5.82 s | ~3.55–3.75 s | **~61–64%** | ~1.6× (dynamic quantization and paged FlashAttention overhead) |
| ASR Decode | 4.65 s | ~1.40–1.80 s | ~35–39% | ~2.6× (straggler tail batch decay `44 → 1`, full 152k `lm_head`, launch overhead) |
| ForcedAligner (0.6B) | 11.25 s | ~3.80–4.20 s | ~35–37% | ~2.7× (3–4 chunk/wave `mmproj`, unfused FP16 causal attention, extra quant passes) |
| **Total GPU Inference** | **24.78 s** | **~10.4–11.5 s** (`~115× RT`) | **~42–46%** | **~2.1–2.4×** (up from **~8.5%** on baseline) |
| Non-GPU E2E (`ffmpeg` + HTTP) | ~5.3 s | ~2.5–3.5 s | — | CPU audio decode dominates (~3.9 s) |

### Highest-Leverage Future Work (If Pushing Toward 12–15 s)

1. **Split ForcedAligner batching** (~4–5 s potential): Run Aligner `mmproj` separately at `B = 8` before packed LLM passes, and switch Aligner causal attention to tiled FlashAttention.
2. **Compact `lm_head` + CUDA Graphs + cross-wave refill** (~1.5–2 s potential): Microbenchmarks show a compact 49k CJK+EN `lm_head` cuts projection time 3.1× (`4.92 ms → 1.60 ms` at `B = 64`).
3. **Streaming `ffmpeg` overlap** (~2–3 s E2E potential): Overlap CPU decoding of later chunks with GPU encoding/prefill of earlier chunks.
