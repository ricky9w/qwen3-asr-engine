#pragma once

#include "aligner.h"
#include "arena.h"
#include "audio.h"
#include "llm_engine.h"
#include "text_utils.h"

#include <atomic>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace qasr {

struct PipelineOptions {
    std::string language; // normalized model name ("" = auto)
    std::string context;
    bool words = false;
};

struct Segment {
    double start = 0.0;
    double end = 0.0;
    std::string text;
};

struct ChunkReport {
    double start = 0.0;
    double end = 0.0;
    std::string finish_reason;
    std::string language;
    bool has_aligned = false;
    bool aligned = false;
};

struct Transcript {
    std::string text;
    std::string language; // "" if none
    double duration = 0.0;
    std::vector<Segment> segments;
    bool has_words = false;
    std::vector<Word> words;
    std::vector<ChunkReport> chunks;
    std::string finish_reason() const;

    // Timing breakdown for diagnostics/logs
    double encode_s = 0.0;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    double align_s = 0.0;
    double total_s = 0.0;
};

// Owns CUDA context objects + SharedArena + AsrEngine + AlignerEngine.
// Thread-safe lazy load, transcription, and idle auto-unload back to 0 MiB VRAM.
class EngineRuntime {
public:
    struct Config {
        std::string asr_llm_gguf;
        std::string asr_mmproj_gguf;
        std::string aligner_llm_gguf;
        std::string aligner_mmproj_gguf;
        int max_batch = 44;
        int max_seq_len = 640;
        size_t arena_bytes = size_t(420) * 1024 * 1024;
        double load_timeout_s = 180.0;
    };

    explicit EngineRuntime(Config cfg);
    ~EngineRuntime();

    // Ensure both models are resident on GPU (retries until load_timeout_s if VRAM held by ollama).
    void ensure_loaded();
    void unload();

    bool is_asr_loaded() const;
    bool is_aligner_loaded() const;

    Transcript transcribe_file(
        const std::string& audio_path,
        const PipelineOptions& opts,
        double max_audio_s = 21600.0,
        const std::function<void(double)>& on_progress = nullptr
    );

    Transcript transcribe_samples(
        const float* samples, int64_t n_samples,
        const PipelineOptions& opts,
        const std::function<void(double)>& on_progress = nullptr
    );

    size_t total_weight_bytes() const { return asr_.weight_bytes() + aligner_.weight_bytes(); }

private:
    void ensure_loaded_locked();

    Config cfg_;
    mutable std::mutex mu_;
    std::atomic<bool> loaded_{false};
    cublasHandle_t cublas_ = nullptr;
    cudaStream_t stream_ = nullptr;
    SharedArena arena_;
    AsrEngine asr_;
    AlignerEngine aligner_;
};

// Exact port of qasr/formats.py
std::string render_transcript(const Transcript& t, const std::string& fmt);

// Helper to assemble chunks + word alignments into Transcript (matches qasr/pipeline.py:assemble)
Transcript assemble_transcript(
    const std::vector<ChunkResult>& chunks,
    const std::vector<std::vector<Word>>& words_per_chunk,
    const std::vector<bool>& aligned_per_chunk,
    double duration,
    bool want_words
);

} // namespace qasr
