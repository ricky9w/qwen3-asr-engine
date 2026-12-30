# qwen3-asr-engine

A single-binary C++/CUDA inference engine and HTTP server for **Qwen3-ASR-1.7B** and **Qwen3-ForcedAligner-0.6B**, built specifically for the **NVIDIA GeForce GTX 1660 Ti with Max-Q Design** (Turing `TU116` / `sm_75`, 6 GB GDDR6, 60 W TDP, no Tensor Cores, no hardware BF16).

Compared to a two-container `llama.cpp` + Python baseline on the same GPU, `qwen3-asr-engine` runs **5.1× faster end-to-end** (**50.8× real-time** including word-level timestamps) with no loss in transcription accuracy or timestamp precision, while keeping both models co-resident in **4.9 GB VRAM** and yielding the GPU on demand in **~100 ms**.

For the hardware microbenchmarks, baseline bottleneck audit, rejected approaches, and remaining roofline headroom, see [docs/OPTIMIZATION.md](docs/OPTIMIZATION.md).

## Performance Summary

Measured on GTX 1660 Ti Max-Q (`sm_75`, 60 W TDP, 5,748 MiB usable VRAM), `W8A8` DP4A (`INT8 → INT32`) with `FP16_PEDANTIC` on sensitive layers, `B = 44`, `max_seq_len = 640`, both models resident:

| Workload | Duration | Engine Time | Speed | Breakdown (`enc / pre / dec / align`) | Baseline (`llama.cpp` + Python) |
| --- | ---: | ---: | ---: | --- | ---: |
| 21-min bilingual talk (with words) | 1,260.0 s | **24.78 s** | **50.8× RT** | `3.01 / 5.82 / 4.65 / 11.25 s` | 126.4 s (`84.1 + 42.3 s`) |
| 16-min Chinese talk (with words) | 966.6 s | **22.87 s** | **42.3× RT** | `2.27 / 4.41 / 6.01 / 10.15 s` | — |
| 8-min bilingual tech talk (with words) | 485.9 s | **11.92 s** | **40.8× RT** | `1.17 / 2.36 / 4.21 / 4.16 s` | — |
| 8-min bilingual tech talk (text only) | 485.9 s | **8.02 s** | **60.6× RT** | `1.19 / 2.28 / 4.53 / 0.00 s` | — |
| 7-min dense numeric speech (with words) | 435.0 s | **13.70 s** | **31.8× RT** | `1.02 / 1.98 / 6.15 / 4.53 s` | — |
| 1-min background-music clip (with words) | 72.0 s | **1.05 s** | **68.5× RT** | `0.19 / 0.36 / 0.39 / 0.11 s` | — |

| Lifecycle & Accuracy Metric | Value |
| --- | --- |
| Cold preload (both models, 2.82 GB weights) | **2.12–3.77 s** |
| Transparent reload after GPU yield (CPU cache warm) | **1.87 s** |
| On-demand GPU yield (`POST /v1/unload`) | **103.5 ms** (`4,900 MiB → 4 MiB`) |
| Resident idle power draw | **3.68–3.81 W** (`P8`, `36–40 °C`) |
| `GET /health` latency during active inference | **0.7–1.3 ms** (non-blocking) |
| Long-poll completion wakeup latency (`?wait=25`) | **5.65 ms** |
| Word-level timestamp parity vs `BF16` baseline | **MAE 12.0–15.6 ms**, `p50 = 0.0 ms`, `p95 = 80.0 ms` (1 bin), 0 non-monotonic |
| Normalized CER vs baseline (8-min bilingual talk) | **0.276%** (`6 / 2,172` tokens) |

## Architecture

1. **Audio Frontend** (`src/audio.cpp`, `src/mel.cu`): Decodes any `ffmpeg`-supported audio or video to 16 kHz mono PCM, splits it with a 20 ms RMS pause-seeking chunker (≤ 30 s per chunk, 2 s overlap when cut inside speech), and computes Whisper-style 128-bin `log10` Mel spectrograms on the GPU. `MelExtractor` allocates GPU buffers only while models are loaded, allowing clean `cudaDeviceReset()` unload and reload.
2. **Batched `qwen3a` Audio Encoder** (`src/audio_encoder.cu`): Processes up to 8 chunks (3,120 tokens) per batch. Runs `conv1` in `FP16_PEDANTIC`, `conv2`/`conv3` via NHWC `im2col + INT8-32I`, and 24 windowed bidirectional Transformer layers (`104`-token independent windows) with fused `QKV` projections and fused `fc1 → GELU → INT8` quantization.
3. **Continuous-Batched Qwen3-ASR-1.7B Decoder** (`src/llm_engine.cu`): Exploits `tie_word_embeddings` (single weight copy, saving 331 MB VRAM), caches the shared `context` system-prompt KV prefix across chunks, packs multi-chunk prefill with tiled causal FlashAttention (`Br=8, Bc=16`), and decodes up to `B = 44` chunks concurrently with paged INT8 KV cache, fused `W_qkv`, fused `W_gate_up` + SwiGLU-to-INT8, fused QK-RMSNorm + 1D RoPE, GQA 2:1 shared-KV FlashDecoding, pinned host metadata, and GPU greedy `argmax`. Includes online repetition detection with half-split retry.
4. **GPU-Native ForcedAligner-0.6B** (`src/aligner.cu`, `src/text_utils.cpp`): Quantizes both the `BF16` audio encoder and `0.6B` LLM directly to INT8-32I (keeping `token_embd` in CPU RAM to save ~311 MB VRAM), runs a single packed causal forward pass, projects only `<timestamp>` hidden states through an `FP16_PEDANTIC` `[5000, 1024]` classification head with GPU `argmax` (80 ms/bin), and repairs monotonicity with $O(n \log n)$ LIS.
5. **Fast Parallel Loader & Native HTTP Server** (`src/gguf.cpp`, `src/pipeline.cpp`, `src/server.cpp`, `src/main.cpp`): Uses `madvise(MADV_SEQUENTIAL)`, a 65k `fp16 → f32` LUT, and a reusable CPU thread pool for fused row-wise INT8 conversion, caching parsed tokenizers and CPU embeddings across GPU reloads. Serves an OpenAI/qwen3-asr-server compatible HTTP API with explicit long-poll progress reporting and on-demand VRAM yielding.

## Quick Start

### 1. Prepare GGUF Models

Place the four GGUF model files in a directory (for example `./models/`):

```text
models/
├── Qwen3-ASR-1.7B-Q8_0.gguf
├── mmproj-Qwen3-ASR-1.7B-Q8_0.gguf
├── Qwen3-ForcedAligner-0.6B-Q8_0.gguf
└── mmproj-Qwen3-ForcedAligner-0.6B-bf16.gguf
```

### 2. Create API Key & Get the Image

```bash
# One Bearer token per line; lines starting with # are ignored
openssl rand -hex 24 > api-keys && chmod 600 api-keys

docker pull ghcr.io/ricky9w/qwen3-asr-engine:0.1.3
```

To build it from source instead (CUDA 12.6 + ffmpeg), give it the name `compose.yml` uses:

```bash
docker build -t ghcr.io/ricky9w/qwen3-asr-engine:dev --build-arg QASR_VERSION=dev .   # then QASR_VERSION=dev in .env
```

### 3. Run with Docker Compose

```bash
cat > .env <<'EOF'
QASR_LISTEN=127.0.0.1:8090
QASR_VERSION=0.1.3
QASR_IDLE_UNLOAD_S=0
QASR_PRELOAD=1
EOF

docker compose --project-directory . -f deploy/compose.yml up -d
curl -fsS http://127.0.0.1:8090/health
```

### 4. Share the GPU with Ollama (Optional)

To keep ASR models resident at `~3.7 W` idle while still letting Ollama use the GPU seamlessly:

1. Point `ollama.service` at `127.0.0.1:11435` (for example via `Environment="OLLAMA_HOST=127.0.0.1:11435"`).
2. Copy `deploy/ollama-gpu-proxy.mjs` to `/opt/qwen3-asr/ollama-gpu-proxy.mjs` and install `deploy/ollama-gpu-proxy.service` (adjusting `User`, `Group`, `ExecStart`, and `Environment` overrides for your host).
3. The proxy listens on `0.0.0.0:11434`. Read-only calls (`/api/tags`, `/api/ps`, `/api/version`, `/v1/models`) pass straight through without touching ASR; GPU-allocating inference calls (`POST` to `/api/generate`, `/api/chat`, `/api/embed`, `/api/embeddings`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`) call `POST /v1/unload?wait=1&timeout=60` first and fail open if ASR is unreachable.

## HTTP API Reference

All endpoints except `GET /health` require Bearer authentication (constant-time comparison):

```text
Authorization: Bearer <api-key>
```

Missing or invalid keys return `401` with `WWW-Authenticate: Bearer` and `{"error":{"message":"...","type":"invalid_request_error"}}`.

### `GET /health`

Unauthenticated, lock-free status check (`< 2 ms` even while transcribing).

```json
{"status":"ok","version":"0.1.3","recognition":"loaded","aligner":"loaded","queued":0}
```

`recognition` and `aligner` report `"loaded"` or `"unloaded"`.

### `POST /v1/jobs` (Asynchronous Transcription)

Accepts `multipart/form-data` and returns `202 Accepted` with `{"id":"...","status":"queued","progress":0.0}`. Returns `400` on invalid input or `503` with `Retry-After: 30` when the queue is full (`QASR_MAX_QUEUE`).

| Field | Required | Default | Description |
| --- | :---: | --- | --- |
| `file` | Yes | — | Audio or video file decoded via `ffmpeg` (up to `QASR_MAX_UPLOAD_BYTES`) |
| `response_format` | No | `json` | Output format: `json`, `verbose_json`, `text`, `srt`, `vtt` |
| `timestamp_granularities[]` | No | — | Pass `word` to run ForcedAligner for word-level timestamps and sentence segments (also accepts `timestamp_granularities` or `timestamps=1\|true\|word`; enabled automatically for `srt` and `vtt`) |
| `context` | No | `""` | Hotwords, speaker names, or topic context injected into the shared system prompt (OpenAI alias `prompt` also accepted) |
| `language` | No | auto | Force one of 30 languages by ISO-639-1 code (`zh`, `en`, `ja`, `ko`, `yue`, …), BCP-47 tag (`zh-CN`), or full English name (`Chinese`, `English`, …). Empty or `auto` enables per-chunk auto-detection |

Supported languages: `Arabic`, `Cantonese`, `Chinese`, `Czech`, `Danish`, `Dutch`, `English`, `Filipino`, `Finnish`, `French`, `German`, `Greek`, `Hindi`, `Hungarian`, `Indonesian`, `Italian`, `Japanese`, `Korean`, `Macedonian`, `Malay`, `Persian`, `Polish`, `Portuguese`, `Romanian`, `Russian`, `Spanish`, `Swedish`, `Thai`, `Turkish`, `Vietnamese`.

```bash
curl -fsS -X POST http://127.0.0.1:8090/v1/jobs \
  -H "Authorization: Bearer $QASR_API_KEY" \
  -F "file=@sample.m4a" \
  -F "response_format=verbose_json" \
  -F "timestamp_granularities[]=word" \
  -F "context=Alice Smith, Bob Jones, CUDA, GGUF" \
  -F "language=auto"
```

### `GET /v1/jobs/{id}` (Poll & Explicit Long-Poll)

Returns `200` with job state (`queued`, `running`, `done`, `failed`), `progress` (`0.0`–`1.0`), and `result` (object for `json`/`verbose_json`, string for `text`/`srt`/`vtt`) or `error`. Returns `404` for unknown or expired job IDs (so `GET /v1/jobs/ready-check` works as a combined auth + readiness probe).

| Query Param | Default | Description |
| --- | --- | --- |
| `wait` | `0` | Seconds (`0`–`30`) to hold the request open until progress advances or the job finishes |
| `after` | current progress | Last observed progress value; wakes immediately when progress crosses the next 10% bucket (`floor(progress * 10)`) or the job completes/fails |

```bash
# Immediate wakeup on next progress bucket or job completion
curl -fsS "http://127.0.0.1:8090/v1/jobs/${JOB_ID}?wait=25&after=0" \
  -H "Authorization: Bearer $QASR_API_KEY"
```

Example `verbose_json` `result` object:

```json
{
  "task": "transcribe",
  "language": "Chinese",
  "duration": 12.4,
  "text": "你好世界。Hello CUDA.",
  "finish_reason": "eos",
  "segments": [
    {"id": 0, "start": 0.16, "end": 1.28, "text": "你好世界。"},
    {"id": 1, "start": 1.52, "end": 2.72, "text": "Hello CUDA."}
  ],
  "words": [
    {"word": "你好", "start": 0.16, "end": 0.64},
    {"word": "世界", "start": 0.64, "end": 1.28},
    {"word": "Hello", "start": 1.52, "end": 2.00},
    {"word": "CUDA", "start": 2.00, "end": 2.72}
  ],
  "chunks": [
    {"start": 0.0, "end": 12.4, "finish_reason": "eos", "language": "Chinese", "aligned": true}
  ]
}
```

### `POST /v1/audio/transcriptions` (Synchronous)

OpenAI-compatible wrapper accepting the same multipart fields as `POST /v1/jobs`. Blocks until transcription completes and returns the rendered body directly with `Content-Type` matching `response_format` (`application/json`, `text/plain`, `application/x-subrip`, or `text/vtt`).

```bash
curl -fsS -X POST http://127.0.0.1:8090/v1/audio/transcriptions \
  -H "Authorization: Bearer $QASR_API_KEY" \
  -F "file=@sample.m4a" \
  -F "response_format=srt"
```

### `POST /v1/unload` (On-Demand VRAM Yield)

Releases both models, KV cache, scratch arena, and resets the CUDA device so other GPU workloads can allocate the full 6 GB VRAM.

| Query Param | Default | Description |
| --- | --- | --- |
| `wait` | `1` | When `1` (default), blocks new queued jobs and waits for the active job to finish before unloading. When `0`, returns `409` immediately if a job is running |
| `timeout` | `60` | Maximum seconds (`0`–`300`) to wait for an active job before returning `409` |

Returns `200 {"status":"unloaded","was_loaded":true}` (or `false` if already unloaded).

```bash
curl -fsS -X POST "http://127.0.0.1:8090/v1/unload?wait=1&timeout=60" \
  -H "Authorization: Bearer $QASR_API_KEY"
```

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `QASR_API_KEYS` / `QASR_API_KEYS_FILE` | *(required)* | Comma-separated Bearer keys or path to newline-delimited key file |
| `QASR_HOST` / `QASR_PORT` | `0.0.0.0` / `8080` | Bind address and port inside container |
| `QASR_VERSION` | set in the image | Version string reported by `GET /health`; in `.env` it selects the image tag |
| `QASR_MODELS_DIR` | `/models` | Base directory for the four GGUF files |
| `QASR_ASR_LLM_GGUF` | `$QASR_MODELS_DIR/Qwen3-ASR-1.7B-Q8_0.gguf` | ASR decoder weights |
| `QASR_ASR_MMPROJ_GGUF` | `$QASR_MODELS_DIR/mmproj-Qwen3-ASR-1.7B-Q8_0.gguf` | ASR audio encoder weights |
| `QASR_ALIGNER_LLM_GGUF` | `$QASR_MODELS_DIR/Qwen3-ForcedAligner-0.6B-Q8_0.gguf` | ForcedAligner decoder weights |
| `QASR_ALIGNER_MMPROJ_GGUF` | `$QASR_MODELS_DIR/mmproj-Qwen3-ForcedAligner-0.6B-bf16.gguf` | ForcedAligner audio encoder weights |
| `QASR_IDLE_UNLOAD_S` | `0` | Idle seconds before auto-unload (`0` keeps models resident until `POST /v1/unload`) |
| `QASR_PRELOAD` | `0` (`1` in `compose.yml`) | Preload both models on server startup |
| `QASR_MAX_QUEUE` | `10` | Maximum queued jobs before returning `503` |
| `QASR_JOB_TTL_S` | `3600` | Retention duration for finished jobs (seconds) |
| `QASR_MAX_AUDIO_S` | `21600` | Maximum decoded audio length (6 h) |
| `QASR_MAX_UPLOAD_BYTES` | `2147483648` | Maximum HTTP multipart upload size (2 GiB) |
| `QASR_LOAD_TIMEOUT_S` | `180` | Max seconds to wait for ≥ 4,900 MiB free VRAM during lazy load |
| `QASR_MAX_BATCH` | `44` | Maximum concurrent ASR chunks per decode wave |
| `QASR_MAX_SEQ_LEN` | `640` | Maximum KV cache sequence length per ASR chunk |
| `QASR_ARENA_MB` | `420` | Shared CUDA scratch arena size (MiB) |

## Releasing & Deploying

The version is the git tag. Pushing `vX.Y.Z` on a commit of `main` builds the image on GitHub and publishes `ghcr.io/ricky9w/qwen3-asr-engine:X.Y.Z`. It does not deploy: that restarts the service and loses the transcription in progress.

```bash
git tag v0.1.3 && git push origin v0.1.3
QASR_DEPLOY_HOST=user@gpu-host deploy/deploy.sh 0.1.3
```

`deploy/deploy.sh` runs `deploy/host-deploy.sh` on the host, in `/opt/qwen3-asr` with `api-keys`, `models/` and `.env` beside the compose file. It pulls the image, takes the `compose.yml` that version was released with, switches, and checks that `/health` reports the new version with its models loaded and that a caller without a key gets 401. If not, it puts the previous version back. To roll back by hand, deploy the older version. Images before `0.1.3` were not published and cannot be deployed this way.

`deploy/approve.sh` is for a host where an automated account may deploy; its header explains it.

## Building & Testing from Source

Requires CUDA Toolkit 12.6, CMake ≥ 3.20, a C++20 compiler, and `ffmpeg` on the runtime host.

```bash
# Build inside the CUDA 12.6 devel container targeting TU116 (sm_75)
docker run --rm --device nvidia.com/gpu=all \
  -v "$PWD:/src" -v /path/to/models:/models:ro \
  -w /src nvidia/cuda:12.6.3-devel-ubuntu24.04 bash -c "
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 &&
    cmake --build build -j\$(nproc)
  "

# Unit / parity checks
./build/test_assemble
./build/test_tokenizer /models/Qwen3-ASR-1.7B-Q8_0.gguf
./build/test_mel_and_aut /models/mmproj-Qwen3-ASR-1.7B-Q8_0.gguf /path/to/audio.m4a
./build/test_asr_parity --llm /models/Qwen3-ASR-1.7B-Q8_0.gguf --mmproj /models/mmproj-Qwen3-ASR-1.7B-Q8_0.gguf --audio /path/to/audio.m4a
./build/test_aligner_parity --asr-llm /models/Qwen3-ASR-1.7B-Q8_0.gguf --asr-mmproj /models/mmproj-Qwen3-ASR-1.7B-Q8_0.gguf \
  --align-llm /models/Qwen3-ForcedAligner-0.6B-Q8_0.gguf --align-mmproj /models/mmproj-Qwen3-ForcedAligner-0.6B-bf16.gguf \
  --audio /path/to/audio.m4a

# Chunk seam joining (also builds without CUDA: g++ -std=c++20 -Isrc tests/test_seam.cpp src/audio.cpp)
./build/test_seam

# End-to-end HTTP contract, idle-unload, and reload verification
python3 tests/test_http_api.py --url http://127.0.0.1:8091 --key test-key \
  --out-dir /tmp/qasr-out --idle-wait-s 26 --items "sample=/path/to/audio.m4a::context"
```

## Third-Party Components

- [`third_party/httplib.h`](third_party/httplib.h) — `cpp-httplib` v0.18.3 (MIT)
- [`third_party/json.hpp`](third_party/json.hpp) — `nlohmann/json` v3.11.3 (MIT)
- Model weights: Qwen3-ASR-1.7B and Qwen3-ForcedAligner-0.6B (loaded at runtime from external GGUF files; not bundled in this repository)

## License

MIT — see [LICENSE](LICENSE).
