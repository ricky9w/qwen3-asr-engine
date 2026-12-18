#pragma once

#include "gguf.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace qasr {

#define QASR_CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        throw std::runtime_error(std::string("CUDA error ") + __FILE__ + ":" + std::to_string(__LINE__) + ": " + cudaGetErrorString(_e)); \
    } \
} while (0)

#define QASR_CHECK_CUBLAS(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        throw std::runtime_error(std::string("cuBLAS error ") + __FILE__ + ":" + std::to_string(__LINE__) + ": status=" + std::to_string(int(_s))); \
    } \
} while (0)

enum class PrecisionMode {
    W8A8,   // cublasGemmEx INT8-32I everywhere (except conv1 & aligner head)
    HYBRID, // INT8-32I for Q/K/V/O/Gate/Up; FP16_PEDANTIC for ffn_down & lm_head
    FP16,   // cublasGemmEx CUBLAS_COMPUTE_16F_PEDANTIC everywhere
};

struct LinearWeight {
    int64_t N = 0;
    int64_t K = 0;
    int8_t* w_i8 = nullptr;
    float*  s_w  = nullptr; // [N]
    half*   w_f16 = nullptr;
    float*  bias = nullptr; // [N] optional FP32
    bool    use_i8 = true;

    void free();
    size_t bytes() const {
        size_t b = use_i8 ? size_t(N * K + N * 4) : size_t(N * K * 2);
        if (bias) b += size_t(N * 4);
        return b;
    }
};

void upload_linear(LinearWeight& dst, const GgufTensor& t, int64_t N, int64_t K,
                   bool as_i8, const GgufTensor* bias_t = nullptr);

// Concatenate multiple GGUF matrices [K, Ni] vertically into one fused [K, sum(Ni)] matrix!
void upload_linear_concat(
    LinearWeight& dst,
    const std::vector<const GgufTensor*>& ws,
    const std::vector<int64_t>& Ns,
    int64_t K, bool as_i8,
    const std::vector<const GgufTensor*>& bs = {}
);

void upload_linear_raw(LinearWeight& dst, const float* w_f32, int64_t N, int64_t K,
                       bool as_i8, const float* bias_f32 = nullptr);

void linear_gemm_f16(
    cublasHandle_t cublas, cudaStream_t stream,
    const LinearWeight& w,
    int M, const half* x_f16,
    half* y_f16,
    int8_t* tmp_xi8, float* tmp_sx, int32_t* tmp_yi32,
    bool gelu_erf = false,
    const half* residual = nullptr
);

void linear_gemm_prequant(
    cublasHandle_t cublas, cudaStream_t stream,
    const LinearWeight& w,
    int M, const int8_t* x_i8, const float* s_x,
    int32_t* tmp_yi32,
    half* y_f16,
    bool gelu_erf = false,
    const half* residual = nullptr
);

void linear_gemm_prequant_i32(
    cublasHandle_t cublas, cudaStream_t stream,
    const LinearWeight& w,
    int M, const int8_t* x_i8, const float* s_x,
    int32_t* y_i32
);

// ---- Elementwise / Norm / Quant / Fused Epilogue Kernels ----

void launch_quant_rows_f16_to_i8(const half* x, int8_t* q, float* s, int M, int K, cudaStream_t stream);
void launch_dequant_i32_to_f16(const int32_t* y, const float* sx, const float* sw, const float* bias,
                               half* out, int M, int N, bool gelu_erf, const half* residual, cudaStream_t stream);
void launch_dequant_gelu_quant_i8(const int32_t* y, const float* sx, const float* sw, const float* bias,
                                  int8_t* out_q, float* out_s, int M, int N, cudaStream_t stream);
void launch_add_bias_gelu_f16(half* y, const float* bias, int M, int N, bool gelu_erf, const half* residual, cudaStream_t stream);

// Split fused QKV INT32 [M, Q_dim + 2*KV_dim] -> separate Q, K, V FP16 tensors
void launch_split_qkv_dequant_f16(
    const int32_t* qkv_i32, const float* sx, const float* sw, const float* bias,
    half* Q, half* K, half* V,
    int M, int q_dim, int kv_dim, cudaStream_t stream
);

// Fused SwiGLU reading from fused [M, 2*N] gate_up INT32 -> dynamic INT8 + scale [M, N]
void launch_swiglu_fused_i32_to_i8(
    const int32_t* gate_up, const float* sw, const float* sx,
    int8_t* out_q, float* out_s, int M, int N, cudaStream_t stream
);
void launch_swiglu_i32_to_i8(const int32_t* gate, const float* sw_g,
                             const int32_t* up, const float* sw_u,
                             const float* sx, int8_t* out_q, float* out_s,
                             int M, int N, cudaStream_t stream);
void launch_swiglu_f16(const half* gate, const half* up, half* out, int total, cudaStream_t stream);

void launch_layernorm_f16(const half* x, const float* w, const float* b, half* out,
                          int M, int D, float eps, cudaStream_t stream);
void launch_layernorm_f16_to_i8(const half* x, const float* w, const float* b,
                                int8_t* out_q, float* out_s, int M, int D, float eps, cudaStream_t stream);
void launch_rmsnorm_f16(const half* x, const float* w, half* out, int M, int D, float eps, cudaStream_t stream);
void launch_rmsnorm_f16_to_i8(const half* x, const float* w, int8_t* out_q, float* out_s,
                              int M, int D, float eps, cudaStream_t stream);

void launch_im2col_nhwc_f16(const half* in, half* col, int batch, int C, int H, int W, int Ho, int Wo, cudaStream_t stream);
void launch_im2col_nhwc_i8(const int8_t* in, int8_t* col, int batch, int C, int H, int W, int Ho, int Wo, cudaStream_t stream);
void launch_quant_tensor_f16_to_i8(const half* x, int8_t* q, float* s_scalar, int64_t n, cudaStream_t stream);
void launch_dequant_conv_i32_to_f16(const int32_t* y, const float* sx_scalar, const float* sw, const float* bias,
                                    half* out, int M, int Co, bool gelu_erf, cudaStream_t stream);

void launch_argmax_rows_i32(const int32_t* logits, const float* sw, int32_t* out_ids, int M, int N, cudaStream_t stream);
void launch_argmax_rows_f16(const half* logits, int32_t* out_ids, int M, int N, cudaStream_t stream);

void launch_window_attn_f16(
    const half* Q, const half* K, const half* V, half* O,
    const int* cu_seqlens, int n_windows, int n_heads, int head_dim, float scale,
    cudaStream_t stream
);

void launch_qk_norm_rope_f16(
    half* Q, half* K,
    const float* q_norm_w, const float* k_norm_w,
    const int* positions,
    int total_tokens, int n_heads_q, int n_heads_kv, int head_dim,
    float eps, float rope_theta, cudaStream_t stream
);

void launch_embed_lookup_i8(const int8_t* emb_i8, const float* emb_s, const int32_t* ids,
                            half* out, int M, int D, cudaStream_t stream);
void launch_embed_lookup_f16(const half* emb_f16, const int32_t* ids,
                             half* out, int M, int D, cudaStream_t stream);
void launch_copy_rows_f16(const half* src, half* dst, int rows, int D, cudaStream_t stream);
void launch_gather_rows_f16(const half* src, const int* indices, half* dst, int count, int D, cudaStream_t stream);

void launch_kv_write_paged_i8(
    const half* K, const half* V,
    int8_t* k_cache, half* k_scale,
    int8_t* v_cache, half* v_scale,
    const int* slot_pages, const int* slot_offsets,
    int num_tokens, int page_size, int H_kv, int D, cudaStream_t stream
);

// Tiled shared-memory causal FlashAttention over paged INT8 KV cache (arbitrary max_q!)
void launch_prefill_attn_paged_i8(
    const half* Q,
    const int8_t* k_cache, const half* k_scale,
    const int8_t* v_cache, const half* v_scale,
    const int* page_table, int max_pages_per_seq,
    const int* cu_q, const int* seq_lens,
    half* O,
    int B, int max_q, int page_size, int H_q, int H_kv, int D, float scale, cudaStream_t stream
);

// Tiled causal FlashAttention over contiguous FP16 K/V (for non-autoregressive ForcedAligner!)
void launch_causal_attn_contig_f16(
    const half* Q, const half* K, const half* V, half* O,
    const int* cu_q, int B, int max_q, int H_q, int H_kv, int D, float scale, cudaStream_t stream
);

// GQA 2:1 shared-KV decode attention over paged INT8 KV cache (reads each KV page ONCE for 2 Q heads!)
void launch_decode_attn_paged_i8(
    const half* Q,
    const int8_t* k_cache, const half* k_scale,
    const int8_t* v_cache, const half* v_scale,
    const int* page_table, int max_pages_per_seq,
    const int* seq_lens,
    half* O,
    int B, int page_size, int H_q, int H_kv, int D, float scale, cudaStream_t stream
);

} // namespace qasr
