#include "audio_encoder.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace qasr {

void AudioEncLayer::free() {
    if (ln1_w) { cudaFree(ln1_w); ln1_w = nullptr; }
    if (ln1_b) { cudaFree(ln1_b); ln1_b = nullptr; }
    w_qkv.free(); w_o.free();
    if (ln2_w) { cudaFree(ln2_w); ln2_w = nullptr; }
    if (ln2_b) { cudaFree(ln2_b); ln2_b = nullptr; }
    w_fc1.free(); w_fc2.free();
}

namespace {

__global__ void pack_mel_subchunks_k(
    const float* __restrict__ mel, int n_mel, int n_eff,
    half* __restrict__ dst, int sub_offset, int n_sub_chunk
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_sub_chunk * n_mel * 100;
    if (idx >= total) return;
    int t_local = idx % 100;
    int tmp = idx / 100;
    int m = tmp % n_mel;
    int s = tmp / n_mel;
    int t = s * 100 + t_local;
    float v = (t < n_eff) ? mel[size_t(m) * n_eff + t] : 0.0f;
    dst[size_t(sub_offset + s) * n_mel * 100 + size_t(m) * 100 + t_local] = __float2half(v);
}

__global__ void transpose_conv3_out_k(
    const half* __restrict__ src, half* __restrict__ dst, int n_sub, int out_offset_sub
) {
    int total = n_sub * 13 * 480 * 16;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int f = idx & 15;
    int tmp = idx >> 4;
    int c = tmp % 480;
    tmp /= 480;
    int t = tmp % 13;
    int s = tmp / 13;
    dst[size_t(out_offset_sub + s) * (13 * 7680) + size_t(t) * 7680 + c * 16 + f] =
        src[((size_t(s) * 16 + f) * 13 + t) * 480 + c];
}

__global__ void gather_add_pos_k(
    const half* __restrict__ src, const float* __restrict__ pos_emb,
    const int* __restrict__ src_idx, half* __restrict__ dst,
    int total_kept, int d_model
) {
    int tok = blockIdx.x;
    if (tok >= total_kept) return;
    int s = src_idx[tok];
    int pos = s % 13;
    const half* sp = src + size_t(s) * d_model;
    const float* pe = pos_emb + size_t(pos) * d_model;
    half* dp = dst + size_t(tok) * d_model;
    for (int d = threadIdx.x; d < d_model; d += blockDim.x) {
        dp[d] = __float2half(__half2float(sp[d]) + pe[d]);
    }
}

void upload_f32_vec(float*& ptr, const GgufTensor& t) {
    std::vector<float> h;
    tensor_to_f32(t, h);
    QASR_CHECK_CUDA(cudaMalloc(&ptr, h.size() * 4));
    QASR_CHECK_CUDA(cudaMemcpy(ptr, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
}

void upload_conv_weight(LinearWeight& dst, const GgufTensor& wt, const GgufTensor& bt,
                        int OC, int IC, int KH, int KW, bool as_i8) {
    std::vector<float> wf;
    tensor_to_f32(wt, wf);
    std::vector<float> out(size_t(OC) * KH * KW * IC);
    for (int oc = 0; oc < OC; ++oc)
        for (int ic = 0; ic < IC; ++ic)
            for (int kh = 0; kh < KH; ++kh)
                for (int kw = 0; kw < KW; ++kw)
                    out[size_t(oc) * (KH * KW * IC) + size_t(kh * KW + kw) * IC + ic] =
                        wf[((size_t(oc) * IC + ic) * KH + kh) * KW + kw];
    std::vector<float> bf;
    tensor_to_f32(bt, bf);
    upload_linear_raw(dst, out.data(), OC, KH * KW * IC, as_i8, bf.data());
}

} // namespace

AudioEncoder::~AudioEncoder() { unload(); }

void AudioEncoder::load(const GgufFile& mmproj, PrecisionMode mode, cublasHandle_t cublas) {
    unload();
    cublas_ = cublas;
    use_i8_ = (mode != PrecisionMode::FP16);
    mel_ = std::make_unique<MelExtractor>();

    if (auto kv = mmproj.get_kv("clip.audio.embedding_length")) d_model_ = int(kv->as_uint(1024));
    if (auto kv = mmproj.get_kv("clip.audio.feed_forward_length")) ffn_dim_ = int(kv->as_uint(4096));
    if (auto kv = mmproj.get_kv("clip.audio.block_count")) n_layers_ = int(kv->as_uint(24));
    if (auto kv = mmproj.get_kv("clip.audio.attention.head_count")) n_heads_ = int(kv->as_uint(16));
    if (auto kv = mmproj.get_kv("clip.audio.projection_dim")) out_dim_ = int(kv->as_uint(2048));
    if (auto kv = mmproj.get_kv("clip.audio.attention.layer_norm_epsilon")) ln_eps_ = float(kv->as_double(1e-5));
    head_dim_ = d_model_ / n_heads_;

    upload_conv_weight(conv1_, mmproj.tensor("a.conv2d.1.weight"), mmproj.tensor("a.conv2d.1.bias"), 480, 1, 3, 3, false);
    upload_conv_weight(conv2_, mmproj.tensor("a.conv2d.2.weight"), mmproj.tensor("a.conv2d.2.bias"), 480, 480, 3, 3, use_i8_);
    upload_conv_weight(conv3_, mmproj.tensor("a.conv2d.3.weight"), mmproj.tensor("a.conv2d.3.bias"), 480, 480, 3, 3, use_i8_);

    upload_linear(conv_out_, mmproj.tensor("a.conv_out.weight"), d_model_, 7680, use_i8_, mmproj.find_tensor("a.conv_out.bias"));
    upload_f32_vec(pos_emb_, mmproj.tensor("a.position_embd.weight"));

    layers_.resize(n_layers_);
    for (int i = 0; i < n_layers_; ++i) {
        std::string p = "a.blk." + std::to_string(i) + ".";
        auto& L = layers_[i];
        upload_f32_vec(L.ln1_w, mmproj.tensor(p + "ln1.weight"));
        upload_f32_vec(L.ln1_b, mmproj.tensor(p + "ln1.bias"));
        // Fuse Q/K/V into one [3*d_model, d_model] matrix!
        upload_linear_concat(
            L.w_qkv,
            {&mmproj.tensor(p + "attn_q.weight"), &mmproj.tensor(p + "attn_k.weight"), &mmproj.tensor(p + "attn_v.weight")},
            {d_model_, d_model_, d_model_}, d_model_, use_i8_,
            {mmproj.find_tensor(p + "attn_q.bias"), mmproj.find_tensor(p + "attn_k.bias"), mmproj.find_tensor(p + "attn_v.bias")}
        );
        upload_linear(L.w_o, mmproj.tensor(p + "attn_out.weight"), d_model_, d_model_, use_i8_, mmproj.find_tensor(p + "attn_out.bias"));
        upload_f32_vec(L.ln2_w, mmproj.tensor(p + "ln2.weight"));
        upload_f32_vec(L.ln2_b, mmproj.tensor(p + "ln2.bias"));
        upload_linear(L.w_fc1, mmproj.tensor(p + "ffn_up.weight"), ffn_dim_, d_model_, use_i8_, mmproj.find_tensor(p + "ffn_up.bias"));
        upload_linear(L.w_fc2, mmproj.tensor(p + "ffn_down.weight"), d_model_, ffn_dim_, use_i8_, mmproj.find_tensor(p + "ffn_down.bias"));
    }

    upload_f32_vec(post_ln_w_, mmproj.tensor("a.post_ln.weight"));
    upload_f32_vec(post_ln_b_, mmproj.tensor("a.post_ln.bias"));
    upload_linear(mlp1_, mmproj.tensor("mm.a.mlp.1.weight"), d_model_, d_model_, use_i8_, mmproj.find_tensor("mm.a.mlp.1.bias"));
    upload_linear(mlp2_, mmproj.tensor("mm.a.mlp.2.weight"), out_dim_, d_model_, use_i8_, mmproj.find_tensor("mm.a.mlp.2.bias"));

    weight_bytes_ = conv1_.bytes() + conv2_.bytes() + conv3_.bytes() + conv_out_.bytes() + mlp1_.bytes() + mlp2_.bytes()
                  + size_t(1500) * d_model_ * 4;
    for (const auto& L : layers_) {
        weight_bytes_ += L.w_qkv.bytes() + L.w_o.bytes() + L.w_fc1.bytes() + L.w_fc2.bytes();
    }
    loaded_ = true;
}

void AudioEncoder::unload() {
    mel_.reset();
    if (!loaded_ && layers_.empty()) return;
    conv1_.free(); conv2_.free(); conv3_.free(); conv_out_.free();
    if (pos_emb_) { cudaFree(pos_emb_); pos_emb_ = nullptr; }
    for (auto& L : layers_) L.free();
    layers_.clear();
    if (post_ln_w_) { cudaFree(post_ln_w_); post_ln_w_ = nullptr; }
    if (post_ln_b_) { cudaFree(post_ln_b_); post_ln_b_ = nullptr; }
    mlp1_.free(); mlp2_.free();
    loaded_ = false;
}

int AudioEncoder::encode_batch(
    const std::vector<std::pair<const float*, int64_t>>& chunks,
    half* d_out,
    SharedArena& arena,
    std::vector<int>& out_counts,
    cudaStream_t stream
) {
    out_counts.clear();
    out_counts.reserve(chunks.size());

    // Carve Conv phase slices from SharedArena (~385 MB total when use_i8_)
    auto cur_a = arena.cursor();
    half* d_conv_flat  = cur_a.take<half>(size_t(MAX_SUB) * 13 * 7680);       // 51.9 MB (kept across conv->conv_out)
    float* d_mel       = cur_a.take<float>(size_t(128) * 3200);               // 1.6 MB
    half* d_sub_in     = cur_a.take<half>(size_t(MAX_SUB) * 128 * 100);       // 6.7 MB
    half* d_c1_col     = cur_a.take<half>(size_t(CONV_MB) * 64 * 50 * 9);     // 1.7 MB
    half* d_c1_out     = cur_a.take<half>(size_t(CONV_MB) * 64 * 50 * 480);   // 92.2 MB
    int8_t* d_c2_in_i8 = use_i8_ ? cur_a.take<int8_t>(size_t(CONV_MB) * 64 * 50 * 480) : nullptr;    // 46.1 MB
    int8_t* d_c2_col_i8= use_i8_ ? cur_a.take<int8_t>(size_t(CONV_MB) * 32 * 25 * 4320) : nullptr;   // 103.7 MB
    half* d_c2_col_f16 = !use_i8_? cur_a.take<half>(size_t(CONV_MB) * 32 * 25 * 4320) : nullptr;
    half* d_c2_out     = cur_a.take<half>(size_t(CONV_MB) * 32 * 25 * 480);   // 23.0 MB
    half* d_c3_out     = cur_a.take<half>(size_t(CONV_MB) * 16 * 13 * 480);   // 11.5 MB
    int32_t* d_conv_i32= cur_a.take<int32_t>(size_t(CONV_MB) * 32 * 25 * 480);// 46.1 MB
    float* d_scalar_s  = cur_a.take<float>(1);

    std::vector<int> h_keep_src;
    std::vector<int> h_cu_win = {0};
    int sub_offset = 0;

    for (const auto& [samples, n_samples] : chunks) {
        int n_eff = mel_->compute(samples, n_samples, d_mel, stream);
        int n_sub = (n_eff + 99) / 100;
        if (sub_offset + n_sub > MAX_SUB) throw std::runtime_error("AudioEncoder batch exceeds MAX_SUB");
        int total = n_sub * n_mel_ * 100;
        pack_mel_subchunks_k<<<(total + 255) / 256, 256, 0, stream>>>(
            d_mel, n_mel_, n_eff, d_sub_in, sub_offset, n_sub);
        int tok_len = int(qwen3a_tokens_for_frames(n_eff));
        out_counts.push_back(tok_len);
        for (int t = 0; t < tok_len; ++t) h_keep_src.push_back(sub_offset * 13 + t);
        int rem = tok_len;
        while (rem > 0) {
            int w = std::min(104, rem);
            h_cu_win.push_back(h_cu_win.back() + w);
            rem -= w;
        }
        sub_offset += n_sub;
    }

    const int total_sub = sub_offset;
    const int total_kept = int(h_keep_src.size());
    const int n_windows = int(h_cu_win.size()) - 1;
    if (total_kept == 0) return 0;
    if (total_kept > MAX_TOTAL_TOKENS || n_windows > MAX_WINS) {
        throw std::runtime_error("AudioEncoder batch exceeds MAX_TOTAL_TOKENS/MAX_WINS");
    }

    QASR_CHECK_CUBLAS(cublasSetStream(cublas_, stream));

    // Conv1 -> Conv2 -> Conv3 in micro-batches of CONV_MB=30 sub-chunks
    for (int sb = 0; sb < total_sub; sb += CONV_MB) {
        int mb = std::min(CONV_MB, total_sub - sb);
        const half* x0 = d_sub_in + size_t(sb) * 128 * 100;

        int M1 = mb * 64 * 50;
        launch_im2col_nhwc_f16(x0, d_c1_col, mb, 1, 128, 100, 64, 50, stream);
        {
            half a = __float2half(1.0f), b = __float2half(0.0f);
            QASR_CHECK_CUBLAS(cublasGemmEx(
                cublas_, CUBLAS_OP_T, CUBLAS_OP_N, 480, M1, 9,
                &a, conv1_.w_f16, CUDA_R_16F, 9, d_c1_col, CUDA_R_16F, 9,
                &b, d_c1_out, CUDA_R_16F, 480,
                CUBLAS_COMPUTE_16F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
            launch_add_bias_gelu_f16(d_c1_out, conv1_.bias, M1, 480, true, nullptr, stream);
        }

        int M2 = mb * 32 * 25;
        if (use_i8_) {
            launch_quant_tensor_f16_to_i8(d_c1_out, d_c2_in_i8, d_scalar_s, int64_t(M1) * 480, stream);
            launch_im2col_nhwc_i8(d_c2_in_i8, d_c2_col_i8, mb, 480, 64, 50, 32, 25, stream);
            int32_t a = 1, b = 0;
            QASR_CHECK_CUBLAS(cublasGemmEx(
                cublas_, CUBLAS_OP_T, CUBLAS_OP_N, 480, M2, 4320,
                &a, conv2_.w_i8, CUDA_R_8I, 4320, d_c2_col_i8, CUDA_R_8I, 4320,
                &b, d_conv_i32, CUDA_R_32I, 480,
                CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
            launch_dequant_conv_i32_to_f16(d_conv_i32, d_scalar_s, conv2_.s_w, conv2_.bias, d_c2_out, M2, 480, true, stream);
        } else {
            launch_im2col_nhwc_f16(d_c1_out, d_c2_col_f16, mb, 480, 64, 50, 32, 25, stream);
            half a = __float2half(1.0f), b = __float2half(0.0f);
            QASR_CHECK_CUBLAS(cublasGemmEx(
                cublas_, CUBLAS_OP_T, CUBLAS_OP_N, 480, M2, 4320,
                &a, conv2_.w_f16, CUDA_R_16F, 4320, d_c2_col_f16, CUDA_R_16F, 4320,
                &b, d_c2_out, CUDA_R_16F, 480,
                CUBLAS_COMPUTE_16F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
            launch_add_bias_gelu_f16(d_c2_out, conv2_.bias, M2, 480, true, nullptr, stream);
        }

        int M3 = mb * 16 * 13;
        if (use_i8_) {
            launch_quant_tensor_f16_to_i8(d_c2_out, d_c2_in_i8, d_scalar_s, int64_t(M2) * 480, stream);
            launch_im2col_nhwc_i8(d_c2_in_i8, d_c2_col_i8, mb, 480, 32, 25, 16, 13, stream);
            int32_t a = 1, b = 0;
            QASR_CHECK_CUBLAS(cublasGemmEx(
                cublas_, CUBLAS_OP_T, CUBLAS_OP_N, 480, M3, 4320,
                &a, conv3_.w_i8, CUDA_R_8I, 4320, d_c2_col_i8, CUDA_R_8I, 4320,
                &b, d_conv_i32, CUDA_R_32I, 480,
                CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
            launch_dequant_conv_i32_to_f16(d_conv_i32, d_scalar_s, conv3_.s_w, conv3_.bias, d_c3_out, M3, 480, true, stream);
        } else {
            launch_im2col_nhwc_f16(d_c2_out, d_c2_col_f16, mb, 480, 32, 25, 16, 13, stream);
            half a = __float2half(1.0f), b = __float2half(0.0f);
            QASR_CHECK_CUBLAS(cublasGemmEx(
                cublas_, CUBLAS_OP_T, CUBLAS_OP_N, 480, M3, 4320,
                &a, conv3_.w_f16, CUDA_R_16F, 4320, d_c2_col_f16, CUDA_R_16F, 4320,
                &b, d_c3_out, CUDA_R_16F, 480,
                CUBLAS_COMPUTE_16F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
            launch_add_bias_gelu_f16(d_c3_out, conv3_.bias, M3, 480, true, nullptr, stream);
        }

        int tot3 = mb * 13 * 480 * 16;
        transpose_conv3_out_k<<<(tot3 + 255) / 256, 256, 0, stream>>>(d_c3_out, d_conv_flat, mb, sb);
    }

    // Reclaim Conv scratch right after d_conv_flat!
    auto cur_t = arena.cursor();
    cur_t.off = (size_t(MAX_SUB) * 13 * 7680 * sizeof(half) + 255) / 256 * 256; // keep d_conv_flat live
    int n_pos = total_sub * 13;
    half* d_x     = cur_t.take<half>(size_t(MAX_SUB * 13) * d_model_);
    half* d_x2    = cur_t.take<half>(size_t(MAX_SUB * 13) * d_model_);
    half* d_q     = cur_t.take<half>(size_t(MAX_TOTAL_TOKENS) * d_model_);
    half* d_k     = cur_t.take<half>(size_t(MAX_TOTAL_TOKENS) * d_model_);
    half* d_v     = cur_t.take<half>(size_t(MAX_TOTAL_TOKENS) * d_model_);
    half* d_attn  = cur_t.take<half>(size_t(MAX_TOTAL_TOKENS) * d_model_);
    half* d_ffn   = cur_t.take<half>(size_t(MAX_TOTAL_TOKENS) * std::max(ffn_dim_, out_dim_));
    int8_t* d_xi8 = cur_t.take<int8_t>(size_t(MAX_SUB) * 13 * 7680);
    float* d_sx   = cur_t.take<float>(size_t(MAX_SUB) * 13);
    int32_t* d_yi32 = cur_t.take<int32_t>(size_t(MAX_TOTAL_TOKENS) * ffn_dim_);
    int* d_cu_win   = cur_t.take<int>(MAX_WINS + 1);
    int* d_keep_src = cur_t.take<int>(MAX_TOTAL_TOKENS);

    linear_gemm_f16(cublas_, stream, conv_out_, n_pos, d_conv_flat, d_x, d_xi8, d_sx, d_yi32, false, nullptr);

    QASR_CHECK_CUDA(cudaMemcpyAsync(d_keep_src, h_keep_src.data(), h_keep_src.size() * 4, cudaMemcpyHostToDevice, stream));
    QASR_CHECK_CUDA(cudaMemcpyAsync(d_cu_win, h_cu_win.data(), h_cu_win.size() * 4, cudaMemcpyHostToDevice, stream));
    gather_add_pos_k<<<total_kept, 256, 0, stream>>>(d_x, pos_emb_, d_keep_src, d_x2, total_kept, d_model_);

    half* cur = d_x2;
    half* nxt = d_x;
    const float scale = 1.0f / std::sqrt(float(head_dim_));

    for (int i = 0; i < n_layers_; ++i) {
        const auto& L = layers_[i];
        if (use_i8_) {
            launch_layernorm_f16_to_i8(cur, L.ln1_w, L.ln1_b, d_xi8, d_sx, total_kept, d_model_, ln_eps_, stream);
            // Fused single QKV GEMM!
            linear_gemm_prequant_i32(cublas_, stream, L.w_qkv, total_kept, d_xi8, d_sx, d_yi32);
            launch_split_qkv_dequant_f16(d_yi32, d_sx, L.w_qkv.s_w, L.w_qkv.bias, d_q, d_k, d_v,
                                         total_kept, d_model_, d_model_, stream);
        } else {
            launch_layernorm_f16(cur, L.ln1_w, L.ln1_b, nxt, total_kept, d_model_, ln_eps_, stream);
            linear_gemm_f16(cublas_, stream, L.w_qkv, total_kept, nxt, d_ffn, d_xi8, d_sx, d_yi32);
            // Quick slice copy for FP16 mode
            QASR_CHECK_CUDA(cudaMemcpy2DAsync(d_q, d_model_ * 2, d_ffn, 3 * d_model_ * 2, d_model_ * 2, total_kept, cudaMemcpyDeviceToDevice, stream));
            QASR_CHECK_CUDA(cudaMemcpy2DAsync(d_k, d_model_ * 2, d_ffn + d_model_, 3 * d_model_ * 2, d_model_ * 2, total_kept, cudaMemcpyDeviceToDevice, stream));
            QASR_CHECK_CUDA(cudaMemcpy2DAsync(d_v, d_model_ * 2, d_ffn + 2 * d_model_, 3 * d_model_ * 2, d_model_ * 2, total_kept, cudaMemcpyDeviceToDevice, stream));
        }

        launch_window_attn_f16(d_q, d_k, d_v, d_attn, d_cu_win, n_windows, n_heads_, head_dim_, scale, stream);
        linear_gemm_f16(cublas_, stream, L.w_o, total_kept, d_attn, nxt, d_xi8, d_sx, d_yi32, false, cur);
        std::swap(cur, nxt);

        if (use_i8_) {
            // Fused LN2 -> INT8, FC1 -> INT32, dequant+GELU+quant -> INT8, FC2 -> FP16 + residual!
            launch_layernorm_f16_to_i8(cur, L.ln2_w, L.ln2_b, d_xi8, d_sx, total_kept, d_model_, ln_eps_, stream);
            linear_gemm_prequant_i32(cublas_, stream, L.w_fc1, total_kept, d_xi8, d_sx, d_yi32);
            launch_dequant_gelu_quant_i8(d_yi32, d_sx, L.w_fc1.s_w, L.w_fc1.bias, d_xi8, d_sx, total_kept, ffn_dim_, stream);
            linear_gemm_prequant(cublas_, stream, L.w_fc2, total_kept, d_xi8, d_sx, d_yi32, nxt, false, cur);
        } else {
            launch_layernorm_f16(cur, L.ln2_w, L.ln2_b, nxt, total_kept, d_model_, ln_eps_, stream);
            linear_gemm_f16(cublas_, stream, L.w_fc1, total_kept, nxt, d_ffn, d_xi8, d_sx, d_yi32, true);
            linear_gemm_f16(cublas_, stream, L.w_fc2, total_kept, d_ffn, nxt, d_xi8, d_sx, d_yi32, false, cur);
        }
        std::swap(cur, nxt);
    }

    if (use_i8_) {
        launch_layernorm_f16_to_i8(cur, post_ln_w_, post_ln_b_, d_xi8, d_sx, total_kept, d_model_, ln_eps_, stream);
        linear_gemm_prequant_i32(cublas_, stream, mlp1_, total_kept, d_xi8, d_sx, d_yi32);
        launch_dequant_gelu_quant_i8(d_yi32, d_sx, mlp1_.s_w, mlp1_.bias, d_xi8, d_sx, total_kept, d_model_, stream);
        linear_gemm_prequant(cublas_, stream, mlp2_, total_kept, d_xi8, d_sx, d_yi32, d_out, false, nullptr);
    } else {
        launch_layernorm_f16(cur, post_ln_w_, post_ln_b_, nxt, total_kept, d_model_, ln_eps_, stream);
        linear_gemm_f16(cublas_, stream, mlp1_, total_kept, nxt, d_ffn, d_xi8, d_sx, d_yi32, true);
        linear_gemm_f16(cublas_, stream, mlp2_, total_kept, d_ffn, d_out, d_xi8, d_sx, d_yi32, false, nullptr);
    }
    return total_kept;
}

} // namespace qasr
