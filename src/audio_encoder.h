#pragma once

#include "arena.h"
#include "gguf.h"
#include "kernels.cuh"
#include "mel.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <vector>

namespace qasr {

struct AudioEncLayer {
    float* ln1_w = nullptr;
    float* ln1_b = nullptr;
    LinearWeight w_qkv; // fused [3*d_model, d_model]
    LinearWeight w_o;
    float* ln2_w = nullptr;
    float* ln2_b = nullptr;
    LinearWeight w_fc1, w_fc2;
    void free();
};

class AudioEncoder {
public:
    AudioEncoder() = default;
    ~AudioEncoder();
    AudioEncoder(const AudioEncoder&) = delete;
    AudioEncoder& operator=(const AudioEncoder&) = delete;

    // Load mmproj GGUF (works for both Qwen3-ASR-1.7B and Qwen3-ForcedAligner-0.6B).
    // Does NOT allocate scratch — uses SharedArena passed to encode_batch()!
    void load(const GgufFile& mmproj, PrecisionMode mode, cublasHandle_t cublas);
    void unload();
    bool is_loaded() const { return loaded_; }

    // Encode a batch of waveforms (each <= 30 s, sum of sub-chunks <= MAX_SUB=260, tokens <= MAX_TOTAL_TOKENS=3200).
    int encode_batch(
        const std::vector<std::pair<const float*, int64_t>>& chunks,
        half* d_out,
        SharedArena& arena,
        std::vector<int>& out_counts,
        cudaStream_t stream = nullptr
    );

    int output_dim() const { return out_dim_; }
    int d_model() const { return d_model_; }
    size_t weight_bytes() const { return weight_bytes_; }

    static constexpr int CONV_MB = 30;
    static constexpr int MAX_SUB = 260;            // >= 8 chunks of 30s (240 sub-chunks)
    static constexpr int MAX_TOTAL_TOKENS = 3200;  // >= 8 chunks * 390 = 3120
    static constexpr int MAX_WINS = 64;

private:
    bool loaded_ = false;
    bool use_i8_ = true;
    cublasHandle_t cublas_ = nullptr;
    std::unique_ptr<MelExtractor> mel_;

    int n_mel_ = 128;
    int d_model_ = 1024;
    int ffn_dim_ = 4096;
    int n_layers_ = 24;
    int n_heads_ = 16;
    int head_dim_ = 64;
    int out_dim_ = 2048;
    float ln_eps_ = 1e-5f;
    size_t weight_bytes_ = 0;

    LinearWeight conv1_, conv2_, conv3_;
    LinearWeight conv_out_;
    float* pos_emb_ = nullptr; // [1500, d_model] FP32
    std::vector<AudioEncLayer> layers_;
    float* post_ln_w_ = nullptr;
    float* post_ln_b_ = nullptr;
    LinearWeight mlp1_, mlp2_;
};

} // namespace qasr
