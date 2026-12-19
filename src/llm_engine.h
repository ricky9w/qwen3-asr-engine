#pragma once

#include "arena.h"
#include "audio.h"
#include "audio_encoder.h"
#include "gguf.h"
#include "kernels.cuh"
#include "tokenizer.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace qasr {

struct LlmLayer {
    float* attn_norm_w = nullptr;
    LinearWeight w_qkv;     // fused [H_q*D + 2*H_kv*D, d_model]
    LinearWeight w_o;
    float* q_norm_w = nullptr;
    float* k_norm_w = nullptr;
    float* ffn_norm_w = nullptr;
    LinearWeight w_gate_up; // fused [2*ffn_dim, d_model]
    LinearWeight w_down;
    void free();
};

struct ChunkResult {
    int64_t start = 0;
    int64_t end = 0;
    int64_t lead = 0;
    std::string text;
    std::string language;
    std::string finish_reason;
    int n_prompt_tokens = 0;
    int n_output_tokens = 0;
};

struct TranscribeStats {
    double audio_s = 0.0;
    double encode_s = 0.0;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    double total_s = 0.0;
    int n_chunks = 0;
    int n_retries = 0;
    int total_prompt_tok = 0;
    int total_output_tok = 0;
    int decode_steps = 0;
};

class AsrEngine {
public:
    AsrEngine() = default;
    ~AsrEngine();
    AsrEngine(const AsrEngine&) = delete;
    AsrEngine& operator=(const AsrEngine&) = delete;

    // Load using caller-owned cublas, stream, and SharedArena (so AsrEngine + AlignerEngine share 1 arena!).
    void load(const std::string& llm_gguf_path,
              const std::string& mmproj_gguf_path,
              PrecisionMode mode,
              cublasHandle_t cublas,
              cudaStream_t stream,
              SharedArena& arena,
              int max_batch = 48,
              int max_seq_len = 640);
    void unload();
    bool is_loaded() const { return loaded_; }

    std::string transcribe(
        const float* samples, int64_t n_samples,
        const std::string& context,
        const std::string& forced_lang,
        std::vector<ChunkResult>& out_chunks,
        TranscribeStats& out_stats,
        const std::function<void(double)>& on_progress = nullptr
    );

    const Tokenizer& tokenizer() const { return *tokenizer_; }
    size_t weight_bytes() const { return weight_bytes_ + audio_enc_.weight_bytes(); }
    size_t kv_bytes() const { return kv_bytes_; }

    static constexpr int PAGE_SIZE = 16;
    static constexpr int MAX_PREFILL_TOK = 3400; // 8 chunks * ~420 tokens

private:
    bool loaded_ = false;
    PrecisionMode mode_ = PrecisionMode::W8A8;
    cublasHandle_t cublas_ = nullptr;
    cudaStream_t stream_ = nullptr;
    SharedArena* arena_ = nullptr;
    std::unique_ptr<Tokenizer> tokenizer_;
    AudioEncoder audio_enc_;

    int n_layers_ = 28;
    int d_model_ = 2048;
    int ffn_dim_ = 6144;
    int n_heads_q_ = 16;
    int n_heads_kv_ = 8;
    int head_dim_ = 128;
    int vocab_size_ = 151936;
    float rms_eps_ = 1e-6f;
    float rope_theta_ = 1e6f;

    LinearWeight tok_emb_lm_head_;
    std::vector<LlmLayer> layers_;
    float* out_norm_w_ = nullptr;
    size_t weight_bytes_ = 0;

    // Paged INT8 KV cache
    int max_batch_ = 48;
    int max_seq_len_ = 640;
    int max_pages_per_seq_ = 0;
    int max_pages_total_ = 0;
    size_t kv_bytes_ = 0;
    int8_t* k_cache_ = nullptr;
    half*   k_scale_ = nullptr;
    int8_t* v_cache_ = nullptr;
    half*   v_scale_ = nullptr;
    std::vector<int> free_pages_;

    // Small persistent device buffers (metadata + audio emb handoff)
    half* d_audio_emb_ = nullptr; // [3200, d_model] (~13 MB)
    int32_t* d_tok_ids_ = nullptr;
    int32_t* d_out_ids_ = nullptr;
    int* d_pos_ = nullptr;
    int* d_slot_pages_ = nullptr;
    int* d_slot_offs_ = nullptr;
    int* d_page_table_ = nullptr;
    int* d_cu_q_ = nullptr;
    int* d_seq_lens_ = nullptr;

    // Pinned host metadata buffers for genuine async H2D/D2H
    int* h_pos_ = nullptr;
    int* h_sp_ = nullptr;
    int* h_so_ = nullptr;
    int* h_pt_ = nullptr;
    int* h_seq_lens_ = nullptr;
    int32_t* h_tok_ids_ = nullptr;
    int32_t* h_out_ids_ = nullptr;

    void alloc_kv_and_meta();
    void free_kv_and_meta();
    int alloc_page();
    void free_page(int p);

    half* forward_layers(
        int M, bool is_decode, int B, int max_q,
        const int* h_pos, const int* h_slot_pages, const int* h_slot_offs,
        const int* h_page_table, const int* h_cu_q, const int* h_seq_lens,
        half* d_x, half* d_x2, half* d_q, half* d_k, half* d_v, half* d_attn,
        int8_t* d_xi8, float* d_sx, int32_t* d_yi32
    );

    void sample_greedy(const half* d_hidden, int B, int8_t* d_xi8, float* d_sx, int32_t* d_logits_i32,
                       std::vector<int32_t>& out_ids);

    void prefill_prefix(const std::vector<int32_t>& prefix_ids, std::vector<int>& out_pages);

    void run_chunks_batched(
        const float* samples,
        const std::vector<Chunk>& chunks,
        const std::vector<int32_t>& prefix_ids,
        const std::vector<int>& prefix_pages,
        const std::vector<int32_t>& suffix_ids,
        const std::string& forced_lang,
        std::vector<ChunkResult>& out_results,
        TranscribeStats& stats,
        const std::function<void(double)>& on_progress = nullptr
    );
};

} // namespace qasr
