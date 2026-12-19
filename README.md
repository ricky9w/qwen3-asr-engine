# qwen3-asr-engine

Custom C++/CUDA inference engine for **Qwen3-ASR-1.7B** + **Qwen3-ForcedAligner-0.6B**, engineered for **GTX 1660 Ti with Max-Q Design**, Turing `TU116` / `sm_75`, **no Tensor Cores**, 6 GB GDDR6, 60 W TDP) for offline speech transcription.

## Why a Custom Engine?

On `TU116` (`sm_75` without Tensor Cores):
- `cuBLAS 12.6` default `CUBLAS_COMPUTE_16F` silently falls back to **0.62 TFLOP/s** (14.6× slower than `CUBLAS_COMPUTE_16F_PEDANTIC` at **9.05 TFLOP/s**).
- `cuBLAS` integer DP4A (`CUDA_R_8I → CUDA_R_32I`, `CUBLAS_COMPUTE_32I`) hits **18.3–19.6 TOP/s peak** and **15.70 TOP/s sustained** @ 55 W / 60 °C with zero thermal throttling.
- Sustained GDDR6 bandwidth is **264.9 GB/s** (92% of theoretical 288 GB/s).
- `Qwen3-ASR-1.7B` has `tie_word_embeddings = true` (saving 331 MB VRAM by keeping one copy of `token_embd`/`output.weight`).
- Both models fit simultaneously in **2.82 GB** INT8 weights, leaving room for paged INT8 KV cache (`B = 44, max_seq = 640`) and a **420 MB `SharedArena`** (**5,004 MiB / 5,748 MiB** total VRAM used) — eliminating model-swap overhead while keeping automatic idle unload back to **0 MiB** (host baseline) for `ollama` coexistence.

## Architecture

1. **Audio Frontend** (`src/audio.cpp`, `src/mel.cu`): `ffmpeg` decode to 16 kHz mono PCM → 20 ms RMS pause-seeking chunker (≤ 30 s, 2 s overlap when cut inside speech) → GPU Whisper-style 128-bin log10 Mel spectrogram (`MelExtractor` lifecycle tied to `AudioEncoder::load()`/`unload()` so startup VRAM is 0 MiB and `cudaDeviceReset()` reloads cleanly).
2. **Batched `qwen3a` Audio Encoder** (`src/audio_encoder.cu`):
   - Sub-chunks of 100 mel frames (`128 × 100`) → 3× Conv2D (`s=2, p=1`) + `GELU_ERF` (Conv1 in `FP16_PEDANTIC`, Conv2/Conv3 via NHWC `im2col + INT8-32I`).
   - `conv_out` (`7680 → 1024`) + per-sub-chunk sinusoidal PE (`0..12`).
   - 24-layer windowed bidirectional Transformer (`n_window_infer=800` → independent blocks of ≤ 104 tokens) with fused QKV GEMM and fused `fc1 → GELU → INT8` activation quantization.
   - Post-LN + MLP projector (`1024 → 2048` ASR, `1024 → 1024` Aligner).
   - Verified speed: **68.72 ms / 30 s chunk** (`8.25 s/hr`), cosine sim `0.9962` vs `FP16_PEDANTIC`.
3. **Continuous-Batched Qwen3-ASR-1.7B Decoder** (`src/llm_engine.cu`):
   - Shared system-prompt (`context`) KV prefix cache across all chunks of a job.
   - Packed multi-chunk prefill with tiled causal FlashAttention (`cu_seqlens`, `Br=8, Bc=16`).
   - Batched decode (`B = 44`) with paged INT8 KV cache (per-token-head FP16 scale), fused `W_qkv`, fused `W_gate_up` + SwiGLU-to-INT8, fused QK-RMSNorm + 1D RoPE (`rope_theta = 1e6`), GQA 2:1 shared-KV FlashDecoding, pinned host metadata, and GPU-side `lm_head` + greedy `argmax`.
   - Online repetition detection with early stop + half-split retry.
4. **GPU-Native ForcedAligner-0.6B** (`src/aligner.cu`, `src/text_utils.cpp`):
   - Loads `Qwen3-ForcedAligner-0.6B-Q8_0.gguf` + `mmproj-Qwen3-ForcedAligner-0.6B-bf16.gguf` directly into INT8-32I (`token_embd` kept in CPU RAM; classification head `[5000, 1024]` in `FP16_PEDANTIC`).
   - Single packed causal forward pass with contiguous FP16 KV and GPU-side `argmax` returning integer bin IDs (80 ms/bin).
   - `O(n log n)` LIS monotonic repair and sentence segmentation.
5. **Drop-in HTTP Server** (`src/server.cpp`, `src/main.cpp`, `src/pipeline.cpp`):
   - Drop-in replacement for `qwen3-asr-server` (`GET /health` non-blocking, `POST /v1/jobs`, `GET /v1/jobs/{id}` with optional long-poll `?wait=<sec>&after=<progress>`, `POST /v1/audio/transcriptions`, `POST /v1/unload`, constant-time Bearer auth, `401`/`404` `ready-check`, formats `verbose_json`/`json`/`text`/`srt`/`vtt`).
   - Atomic load state so `GET /health` responds in `< 2 ms` during active transcription.
   - Default resident mode (`QASR_IDLE_UNLOAD_S=0`, `QASR_PRELOAD=1`) with on-demand `POST /v1/unload` (`?wait=0|1&timeout=60`; returns `409` if busy with `wait=0`) calling `unload()` + `cudaDeviceReset()`.
   - Paired with `deploy/ollama-gpu-proxy.mjs` (`ollama-gpu-proxy.service`) which sits transparently on `0.0.0.0:11434 → 127.0.0.1:11435`: read-only Ollama calls leave ASR loaded; GPU-allocating inference calls trigger `POST /v1/unload` in ~103 ms before forwarding (fail-open).
   - Fast parallel weight loader (`src/gguf.cpp`): `madvise(MADV_SEQUENTIAL)`, 65k `fp16→f32` LUT, fused multi-threaded `Q8_0`/`BF16`/`F16 → row INT8` + `-fno-math-errno`, and host-RAM caching of parsed `Tokenizer` and CPU `token_embd`. Measured cold load **3.77 s**, transparent reload **1.87 s** (down from ~20 s).

## Verified Shadow-Port Benchmarks (GTX 1660 Ti Max-Q, `qwen3-asr-engine:0.1.0`)

Image size: `4.58 GB` disk (`1.7 GB` content). Loaded VRAM: **`5,004 / 5,748 MiB`** (idle unloaded: **`100 MiB`** host baseline, 0 MiB engine usage).

| Recording | Duration | Engine Infer Time | Speed | Breakdown (`enc / pre / dec / align`) | Segments / Words | Prod Baseline |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 8-min bilingual talk (`verbose_json`, warm SRT run) | 485.9 s | **12.39 s** | **39.2× RT** | `1.18 / 2.28 / 4.51 / 4.40 s` | 98 / 2,175 | — |
| 8-min bilingual talk (`text`, no align) | 485.9 s | **8.02 s** | **60.6× RT** | `1.19 / 2.28 / 4.53 / 0.00 s` | 17 / 0 | — |
| 7-min dense numeric speech (`verbose_json`) | 435.0 s | **13.70 s** | **31.8× RT** | `1.02 / 1.98 / 6.15 / 4.53 s` | 110 / 2,533 | — |
| 21-min bilingual talk (`verbose_json`) | 1,260.0 s | **24.82 s** | **50.8× RT** | `3.00 / 5.86 / 4.66 / 11.25 s` | 251 / 5,553 | **126.4 s** (`84.1 + 42.3 s`) |
| 1-min background-music clip (`verbose_json`) | 72.0 s | **1.05 s** | **68.5× RT** | `0.19 / 0.36 / 0.39 / 0.11 s` | 1 / 15 | — |

- **21-min bilingual talk E2E speedup**: **5.09× faster** inference (`24.82 s` vs `126.4 s`; ASR alone `13.52 s` vs `84.1 s` = **6.22×**, Aligner alone `11.25 s` vs `42.3 s` = **3.76×**). HTTP end-to-end incl. upload/decode/JSON/polling: `30.70 s` (**4.12× faster**).
- **Accuracy & Timestamps (parity check vs production `content.json`)**:
  - 8-min bilingual talk: CER **0.276%** (`6/2172`), matched `2169/2172` words, timestamp **MAE = 12.0 ms**, `p50 = 0.0 ms`, `p95 = 80.0 ms` (1 bin).
  - 21-min bilingual talk: matched `5392/5566` words, timestamp **MAE = 15.6 ms**, `p50 = 0.0 ms`, `p95 = 80.0 ms`.
  - Monotonicity: **0** non-monotonic words and **0** unaligned chunks across all tested items.
- **Lifecycle checks (GTX 1660 Ti Max-Q, `0.1.1`)**:
  - Resident idle: **`P8, 3.68 W, 36 °C, 4,900 MiB`** (barely +0.7 W vs unloaded `3 W`).
  - `/health` non-blocking (`0.7–1.3 ms` during inference).
  - Read-only Ollama passthrough (`/api/version`, `/api/tags`, `/api/ps`): keeps ASR resident.
  - `POST /v1/unload`: `401` without auth, `409` with `?wait=0` while busy.
  - Auto GPU yield via `ollama /api/generate`: **`4,900 MiB → 4 MiB` in `103.5 ms`**.
  - Cold preload: **`3.77 s`** (`asr=2.45s, aligner=1.32s`); transparent reload: **`1.87 s`** (`asr=1.36s, aligner=0.51s`, down from `~20.1 s` = **10.7× faster**).

## Configuration (Environment Variables)

| Variable | Default | Description |
| --- | --- | --- |
| `QASR_API_KEYS` / `QASR_API_KEYS_FILE` | *(required)* | Comma-separated Bearer keys or path to newline-delimited key file |
| `QASR_HOST` / `QASR_PORT` | `0.0.0.0` / `8080` | Bind address and port inside container |
| `QASR_VERSION` | `0.1.2` | Version string reported by `GET /health` |
| `QASR_MODELS_DIR` | `/models` | Directory containing the 4 GGUF model files |
| `QASR_ASR_LLM_GGUF` | `$QASR_MODELS_DIR/Qwen3-ASR-1.7B-Q8_0.gguf` | ASR decoder GGUF |
| `QASR_ASR_MMPROJ_GGUF` | `$QASR_MODELS_DIR/mmproj-Qwen3-ASR-1.7B-Q8_0.gguf` | ASR audio encoder GGUF |
| `QASR_ALIGNER_LLM_GGUF` | `$QASR_MODELS_DIR/Qwen3-ForcedAligner-0.6B-Q8_0.gguf` | ForcedAligner decoder GGUF |
| `QASR_ALIGNER_MMPROJ_GGUF` | `$QASR_MODELS_DIR/mmproj-Qwen3-ForcedAligner-0.6B-bf16.gguf` | ForcedAligner audio encoder GGUF |
| `QASR_IDLE_UNLOAD_S` | `0` | Seconds of inactivity before unloading (`0` = stay resident until `POST /v1/unload`) |
| `QASR_PRELOAD` | `0` (`1` in `compose.yml`) | Preload both models into GPU memory on startup |
| `QASR_MAX_QUEUE` | `10` | Max queued jobs before returning `503` |
| `QASR_JOB_TTL_S` | `3600` | Retention duration for completed jobs |
| `QASR_MAX_AUDIO_S` | `21600` | Maximum decoded audio duration (6 h) |
| `QASR_MAX_UPLOAD_BYTES` | `2147483648` | Maximum HTTP upload size (2 GiB) |
| `QASR_LOAD_TIMEOUT_S` | `180` | Max wait for free VRAM (`>= 4900 MiB`) during lazy load |
| `QASR_MAX_BATCH` | `44` | Max concurrent ASR chunks per wave |
| `QASR_MAX_SEQ_LEN` | `640` | Max KV sequence length per ASR chunk |
| `QASR_ARENA_MB` | `420` | Shared CUDA scratch arena size (MiB) |

## Build & Deploy

```bash
# Build production Docker image (single container, CUDA 12.6 runtime + ffmpeg)
docker build -t qwen3-asr-engine:0.1.2 --build-arg QASR_VERSION=0.1.2 .

# Deploy with Docker Compose (single-container deployment)
docker compose -f deploy/compose.yml up -d
```

## Development Tests

```bash
# Compile inside CUDA 12.6 dev container
docker run --rm --device nvidia.com/gpu=all \
  -v "$PWD:/src" -v /path/to/models:/models:ro \
  -w /src nvidia/cuda:12.6.3-devel-ubuntu24.04 bash -c "
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j6
  "

# HTTP contract, idle-unload, and transparent-reload verification
python3 tests/test_http_api.py --url http://127.0.0.1:8091 --key shadow-test-key \
  --out-dir /tmp/qasr-m3-out --idle-wait-s 26 --items "name=/path/to/audio::context"
```
