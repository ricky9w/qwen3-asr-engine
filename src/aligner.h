#pragma once

#include "arena.h"
#include "audio.h"
#include "audio_encoder.h"
#include "gguf.h"
#include "kernels.cuh"
#include "text_utils.h"
#include "tokenizer.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace qasr {

struct AlignerLayer {
    float* attn_norm_w = nullptr;
    LinearWeight w_qkv;
    LinearWeight w_o;
    float* q_norm_w = nullptr;
    float* k_norm_w = nullptr;
    float* ffn_norm_w = nullptr;
    LinearWeight w_gate_up;
    LinearWeight w_down;
    void free();
};

class AlignerEngine {
public:
    AlignerEngine() = default;
    ~AlignerEngine();
    AlignerEngine(const AlignerEngine&) = delete;
    AlignerEngine& operator=(const AlignerEngine&) = delete;

    void load(const std::string& llm_gguf_path,
              const std::string& mmproj_gguf_path,
              cublasHandle_t cublas,
              cudaStream_t stream,
              SharedArena& arena);
    void unload();
    bool is_loaded() const { return loaded_; }

    // Align a batch of (audio slice, transcript text) pairs in packed GPU waves.
    // Returns words[i] and aligned[i] (false if a chunk exceeds MAX_ALIGN_SEQ).
    void align_batch(
        const float* samples,
        const std::vector<Chunk>& chunks,
        const std::vector<std::string>& texts,
        std::vector<std::vector<Word>>& out_words,
        std::vector<bool>& out_aligned,
        double& out_align_s,
        const std::function<void(double)>& on_progress = nullptr
    );

    size_t weight_bytes() const { return weight_bytes_ + audio_enc_.weight_bytes(); }
    static constexpr double STEP_S = 0.08;
    static constexpr int MAX_ALIGN_TOK = 3600;
    static constexpr int MAX_SEQ_PER_CHUNK = 1600;

private:
    bool loaded_ = false;
    cublasHandle_t cublas_ = nullptr;
    cudaStream_t stream_ = nullptr;
    SharedArena* arena_ = nullptr;
    std::unique_ptr<Tokenizer> tokenizer_;
    AudioEncoder audio_enc_;

    int n_layers_ = 28;
    int d_model_ = 1024;
    int ffn_dim_ = 3072;
    int n_heads_q_ = 16;
    int n_heads_kv_ = 8;
    int head_dim_ = 128;
    int n_classes_ = 5000;
    float rms_eps_ = 1e-6f;
    float rope_theta_ = 1e6f;

    // token_embd kept in pinned CPU RAM (saves ~311 MB GPU VRAM!)
    std::vector<uint16_t> h_tok_emb_f16_;
    int32_t vocab_size_ = 152064;

    std::vector<AlignerLayer> layers_;
    float* out_norm_w_ = nullptr;
    LinearWeight cls_head_; // [5000, 1024] FP16_PEDANTIC (~10 MB)
    size_t weight_bytes_ = 0;

    // Small persistent device buffers
    half* d_audio_emb_ = nullptr; // [3200, 1024] (~6.5 MB)
    int* d_pos_ = nullptr;
    int* d_cu_q_ = nullptr;
    int* d_ts_idx_ = nullptr;
    int32_t* d_out_bins_ = nullptr;
};

} // namespace qasr
