#include "aligner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace qasr {

void AlignerLayer::free() {
    if (attn_norm_w) { cudaFree(attn_norm_w); attn_norm_w = nullptr; }
    w_qkv.free(); w_o.free();
    if (q_norm_w) { cudaFree(q_norm_w); q_norm_w = nullptr; }
    if (k_norm_w) { cudaFree(k_norm_w); k_norm_w = nullptr; }
    if (ffn_norm_w) { cudaFree(ffn_norm_w); ffn_norm_w = nullptr; }
    w_gate_up.free(); w_down.free();
}

namespace {

void upload_f32(float*& ptr, const GgufTensor& t) {
    std::vector<float> h;
    tensor_to_f32(t, h);
    QASR_CHECK_CUDA(cudaMalloc(&ptr, h.size() * 4));
    QASR_CHECK_CUDA(cudaMemcpy(ptr, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

} // namespace

AlignerEngine::~AlignerEngine() { unload(); }

void AlignerEngine::load(const std::string& llm_gguf_path, const std::string& mmproj_gguf_path,
                         cublasHandle_t cublas, cudaStream_t stream, SharedArena& arena) {
    unload();
    cublas_ = cublas;
    stream_ = stream;
    arena_ = &arena;

    auto llm = GgufFile::open(llm_gguf_path);
    auto mmproj = GgufFile::open(mmproj_gguf_path);
    if (!tokenizer_) tokenizer_ = std::make_unique<Tokenizer>(*llm);

    if (auto kv = llm->get_kv("qwen3vl.block_count")) n_layers_ = int(kv->as_uint(28));
    if (auto kv = llm->get_kv("qwen3vl.embedding_length")) d_model_ = int(kv->as_uint(1024));
    if (auto kv = llm->get_kv("qwen3vl.feed_forward_length")) ffn_dim_ = int(kv->as_uint(3072));
    if (auto kv = llm->get_kv("qwen3vl.attention.head_count")) n_heads_q_ = int(kv->as_uint(16));
    if (auto kv = llm->get_kv("qwen3vl.attention.head_count_kv")) n_heads_kv_ = int(kv->as_uint(8));
    if (auto kv = llm->get_kv("qwen3vl.attention.key_length")) head_dim_ = int(kv->as_uint(128));
    if (auto kv = llm->get_kv("qwen3vl.attention.layer_norm_rms_epsilon")) rms_eps_ = float(kv->as_double(1e-6));
    if (auto kv = llm->get_kv("qwen3vl.rope.freq_base")) rope_theta_ = float(kv->as_double(1e6));
    vocab_size_ = tokenizer_->vocab_size();

    // Keep token_embd in CPU RAM (saves 156-311 MB GPU VRAM; only ~450 lookups/chunk!)
    // Reuse across GPU unload/reload since it holds zero CUDA resources.
    if (h_tok_emb_f16_.empty()) {
        tensor_to_f16(llm->tensor("token_embd.weight"), h_tok_emb_f16_);
    }

    // Classification head [5000, 1024] in FP16_PEDANTIC (~10 MB)
    const auto& head_t = llm->tensor("output.weight");
    n_classes_ = int(head_t.ne[1]);
    upload_linear(cls_head_, head_t, n_classes_, d_model_, false);
    upload_f32(out_norm_w_, llm->tensor("output_norm.weight"));

    int q_dim = n_heads_q_ * head_dim_;
    int kv_dim = n_heads_kv_ * head_dim_;
    layers_.resize(n_layers_);
    for (int i = 0; i < n_layers_; ++i) {
        std::string p = "blk." + std::to_string(i) + ".";
        auto& L = layers_[i];
        upload_f32(L.attn_norm_w, llm->tensor(p + "attn_norm.weight"));
        upload_linear_concat(
            L.w_qkv,
            {&llm->tensor(p + "attn_q.weight"), &llm->tensor(p + "attn_k.weight"), &llm->tensor(p + "attn_v.weight")},
            {q_dim, kv_dim, kv_dim}, d_model_, true);
        upload_linear(L.w_o, llm->tensor(p + "attn_output.weight"), d_model_, q_dim, true);
        upload_f32(L.q_norm_w, llm->tensor(p + "attn_q_norm.weight"));
        upload_f32(L.k_norm_w, llm->tensor(p + "attn_k_norm.weight"));
        upload_f32(L.ffn_norm_w, llm->tensor(p + "ffn_norm.weight"));
        upload_linear_concat(
            L.w_gate_up,
            {&llm->tensor(p + "ffn_gate.weight"), &llm->tensor(p + "ffn_up.weight")},
            {ffn_dim_, ffn_dim_}, d_model_, true);
        upload_linear(L.w_down, llm->tensor(p + "ffn_down.weight"), d_model_, ffn_dim_, true);
    }

    weight_bytes_ = cls_head_.bytes();
    for (const auto& L : layers_) {
        weight_bytes_ += L.w_qkv.bytes() + L.w_o.bytes() + L.w_gate_up.bytes() + L.w_down.bytes();
    }

    // Load BF16/Q8_0 mmproj directly into INT8-32I (eliminates BF16 on TU116!)
    audio_enc_.load(*mmproj, PrecisionMode::W8A8, cublas_);

    QASR_CHECK_CUDA(cudaMalloc(&d_audio_emb_, size_t(3200) * d_model_ * 2));
    QASR_CHECK_CUDA(cudaMalloc(&d_pos_, size_t(MAX_ALIGN_TOK) * 4));
    QASR_CHECK_CUDA(cudaMalloc(&d_cu_q_, size_t(16) * 4));
    QASR_CHECK_CUDA(cudaMalloc(&d_ts_idx_, size_t(MAX_ALIGN_TOK) * 4));
    QASR_CHECK_CUDA(cudaMalloc(&d_out_bins_, size_t(MAX_ALIGN_TOK) * 4));
    loaded_ = true;
}

void AlignerEngine::unload() {
    if (!loaded_ && layers_.empty()) return;
    audio_enc_.unload();
    cls_head_.free();
    if (out_norm_w_) { cudaFree(out_norm_w_); out_norm_w_ = nullptr; }
    for (auto& L : layers_) L.free();
    layers_.clear();
    // Keep CPU-only h_tok_emb_f16_ and tokenizer_ cached across GPU unload/reload.
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(d_audio_emb_); cf(d_pos_); cf(d_cu_q_); cf(d_ts_idx_); cf(d_out_bins_);
    loaded_ = false;
}

void AlignerEngine::align_batch(
    const float* samples,
    const std::vector<Chunk>& chunks,
    const std::vector<std::string>& texts,
    std::vector<std::vector<Word>>& out_words,
    std::vector<bool>& out_aligned,
    double& out_align_s,
    const std::function<void(double)>& on_progress
) {
    const int N = int(chunks.size());
    out_words.assign(N, {});
    out_aligned.assign(N, true);
    double t0 = now_s();

    const int32_t ts_id = tokenizer_->timestamp_id();
    const int32_t aud_start_id = tokenizer_->audio_start_id();
    const int32_t aud_end_id = tokenizer_->audio_end_id();

    // Prepare units & tokenized bodies for all non-empty chunks
    struct Item {
        int idx = 0;
        std::vector<Unit> units;
        std::vector<int32_t> body_ids;
        std::vector<int> ts_local; // indices of <timestamp> inside body_ids
        int est_aud_tok = 0;
    };
    std::vector<Item> items;
    items.reserve(N);
    for (int i = 0; i < N; ++i) {
        if (texts[i].empty()) continue;
        Item it;
        it.idx = i;
        it.units = split_units(texts[i]);
        if (it.units.empty()) continue;
        std::string body;
        body.reserve(texts[i].size() + it.units.size() * 24);
        for (const auto& u : it.units) {
            body += u.text;
            body += "<timestamp><timestamp>";
        }
        it.body_ids = tokenizer_->encode(body, true);
        for (int t = 0; t < int(it.body_ids.size()); ++t) {
            if (it.body_ids[t] == ts_id) it.ts_local.push_back(t);
        }
        int64_t n_samp = chunks[i].end - chunks[i].start;
        int64_t n_eff = std::max<int64_t>(1, n_samp / 160);
        it.est_aud_tok = int(qwen3a_tokens_for_frames(n_eff));
        int est_total = 2 + it.est_aud_tok + int(it.body_ids.size());
        if (est_total > MAX_SEQ_PER_CHUNK || int(it.ts_local.size()) != int(it.units.size()) * 2) {
            out_aligned[i] = false;
            continue;
        }
        items.push_back(std::move(it));
    }

    const float attn_scale = 1.0f / std::sqrt(float(head_dim_));
    const int q_dim = n_heads_q_ * head_dim_;
    const int kv_dim = n_heads_kv_ * head_dim_;

    // Pack items into waves <= MAX_ALIGN_TOK (typically 3-4 chunks per wave, <= 8!)
    size_t pos_i = 0;
    while (pos_i < items.size()) {
        std::vector<int> wave_idx;
        int sum_tok = 0, sum_aud = 0;
        while (pos_i < items.size() && wave_idx.size() < 8) {
            int seq_est = 2 + items[pos_i].est_aud_tok + int(items[pos_i].body_ids.size());
            if (!wave_idx.empty() && (sum_tok + seq_est > MAX_ALIGN_TOK || sum_aud + items[pos_i].est_aud_tok > 3150)) break;
            sum_tok += seq_est;
            sum_aud += items[pos_i].est_aud_tok;
            wave_idx.push_back(int(pos_i));
            ++pos_i;
        }
        const int B = int(wave_idx.size());

        // 1. Batched AuT encode for wave
        std::vector<std::pair<const float*, int64_t>> w_aud;
        w_aud.reserve(B);
        for (int wi : wave_idx) {
            const auto& c = chunks[items[wi].idx];
            w_aud.emplace_back(samples + c.start, c.end - c.start);
        }
        std::vector<int> aud_counts;
        audio_enc_.encode_batch(w_aud, d_audio_emb_, *arena_, aud_counts, stream_);

        // 2. Assemble packed embeddings [<|audio_start|>, audio_emb, <|audio_end|>, body_emb]
        std::vector<int> h_cu_q = {0}, h_pos, h_ts_global;
        std::vector<int> ts_chunk_offset = {0};
        int max_q = 0, total_q = 0;
        for (int k = 0; k < B; ++k) {
            const auto& it = items[wave_idx[k]];
            int alen = aud_counts[k];
            int q_len = 2 + alen + int(it.body_ids.size());
            max_q = std::max(max_q, q_len);
            for (int t = 0; t < q_len; ++t) h_pos.push_back(t);
            for (int tl : it.ts_local) h_ts_global.push_back(total_q + 2 + alen + tl);
            ts_chunk_offset.push_back(int(h_ts_global.size()));
            total_q += q_len;
            h_cu_q.push_back(total_q);
        }
        const int n_ts = int(h_ts_global.size());

        auto ca = arena_->cursor();
        half* d_x     = ca.take<half>(size_t(total_q) * d_model_);
        half* d_x2    = ca.take<half>(size_t(total_q) * d_model_);
        half* d_q     = ca.take<half>(size_t(total_q) * q_dim);
        half* d_k     = ca.take<half>(size_t(total_q) * kv_dim);
        half* d_v     = ca.take<half>(size_t(total_q) * kv_dim);
        half* d_attn  = ca.take<half>(size_t(total_q) * q_dim);
        int8_t* d_xi8 = ca.take<int8_t>(size_t(total_q) * ffn_dim_);
        float* d_sx   = ca.take<float>(total_q);
        int32_t* d_yi32 = ca.take<int32_t>(size_t(total_q) * 2 * ffn_dim_);
        half* d_ts_h  = ca.take<half>(size_t(std::max(1, n_ts)) * d_model_);
        half* d_logits = ca.take<half>(size_t(std::max(1, n_ts)) * n_classes_);

        // Gather text token embeddings on CPU into contiguous staging buffer and upload text rows!
        std::vector<uint16_t> h_txt;
        h_txt.reserve(size_t(total_q) * d_model_);
        std::vector<uint16_t> h_start_tok(d_model_), h_end_tok(d_model_);
        std::memcpy(h_start_tok.data(), h_tok_emb_f16_.data() + size_t(aud_start_id) * d_model_, size_t(d_model_) * 2);
        std::memcpy(h_end_tok.data(),   h_tok_emb_f16_.data() + size_t(aud_end_id)   * d_model_, size_t(d_model_) * 2);

        int aud_off = 0, dst_off = 0;
        for (int k = 0; k < B; ++k) {
            const auto& it = items[wave_idx[k]];
            int alen = aud_counts[k];
            int blen = int(it.body_ids.size());
            size_t base_vec = h_txt.size();
            h_txt.resize(base_vec + size_t(1 + blen) * d_model_);
            std::memcpy(h_txt.data() + base_vec, h_end_tok.data(), size_t(d_model_) * 2);
            for (int t = 0; t < blen; ++t) {
                std::memcpy(h_txt.data() + base_vec + size_t(1 + t) * d_model_,
                            h_tok_emb_f16_.data() + size_t(it.body_ids[t]) * d_model_, size_t(d_model_) * 2);
            }
            aud_off += alen;
        }
        // Upload packed text rows into d_x2 temporarily, then assemble into d_x!
        QASR_CHECK_CUDA(cudaMemcpyAsync(d_x2, h_txt.data(), h_txt.size() * 2, cudaMemcpyHostToDevice, stream_));
        // Upload single start token at tail of d_x2? Better: copy directly from host or small offset!
        half* d_start_tok = d_x2 + h_txt.size(); // wait: check bound! safer to just upload start_tok in h_txt slot 0!
        // Re-pack cleanly: copy <|audio_start|>, audio_emb, <|audio_end|>+body_emb
        QASR_CHECK_CUDA(cudaMemcpyAsync(d_pos_, h_pos.data(), h_pos.size() * 4, cudaMemcpyHostToDevice, stream_));
        QASR_CHECK_CUDA(cudaMemcpyAsync(d_cu_q_, h_cu_q.data(), h_cu_q.size() * 4, cudaMemcpyHostToDevice, stream_));

        size_t txt_row = 0;
        aud_off = 0; dst_off = 0;
        for (int k = 0; k < B; ++k) {
            const auto& it = items[wave_idx[k]];
            int alen = aud_counts[k];
            int blen = int(it.body_ids.size());
            // <|audio_start|> (1 row from CPU)
            QASR_CHECK_CUDA(cudaMemcpyAsync(d_x + size_t(dst_off) * d_model_, h_start_tok.data(), size_t(d_model_) * 2, cudaMemcpyHostToDevice, stream_));
            // audio_emb
            launch_copy_rows_f16(d_audio_emb_ + size_t(aud_off) * d_model_, d_x + size_t(dst_off + 1) * d_model_, alen, d_model_, stream_);
            // <|audio_end|> + body
            launch_copy_rows_f16(d_x2 + txt_row * d_model_, d_x + size_t(dst_off + 1 + alen) * d_model_, 1 + blen, d_model_, stream_);
            txt_row += size_t(1 + blen);
            aud_off += alen;
            dst_off += 2 + alen + blen;
        }
        (void)d_start_tok;

        // 3. 28L causal forward pass (contiguous FP16 K/V, NO KV cache needed!)
        half* cur = d_x;
        half* nxt = d_x2;
        for (int i = 0; i < n_layers_; ++i) {
            const auto& L = layers_[i];
            launch_rmsnorm_f16_to_i8(cur, L.attn_norm_w, d_xi8, d_sx, total_q, d_model_, rms_eps_, stream_);
            linear_gemm_prequant_i32(cublas_, stream_, L.w_qkv, total_q, d_xi8, d_sx, d_yi32);
            launch_split_qkv_dequant_f16(d_yi32, d_sx, L.w_qkv.s_w, nullptr, d_q, d_k, d_v, total_q, q_dim, kv_dim, stream_);
            launch_qk_norm_rope_f16(d_q, d_k, L.q_norm_w, L.k_norm_w, d_pos_,
                                    total_q, n_heads_q_, n_heads_kv_, head_dim_, rms_eps_, rope_theta_, stream_);
            launch_causal_attn_contig_f16(d_q, d_k, d_v, d_attn, d_cu_q_, B, max_q, n_heads_q_, n_heads_kv_, head_dim_, attn_scale, stream_);
            linear_gemm_f16(cublas_, stream_, L.w_o, total_q, d_attn, nxt, d_xi8, d_sx, d_yi32, false, cur);
            std::swap(cur, nxt);

            launch_rmsnorm_f16_to_i8(cur, L.ffn_norm_w, d_xi8, d_sx, total_q, d_model_, rms_eps_, stream_);
            linear_gemm_prequant_i32(cublas_, stream_, L.w_gate_up, total_q, d_xi8, d_sx, d_yi32);
            launch_swiglu_fused_i32_to_i8(d_yi32, L.w_gate_up.s_w, d_sx, d_xi8, d_sx, total_q, ffn_dim_, stream_);
            linear_gemm_prequant(cublas_, stream_, L.w_down, total_q, d_xi8, d_sx, d_yi32, nxt, false, cur);
            std::swap(cur, nxt);
        }

        // 4. Gather ONLY <timestamp> hidden states -> final RMSNorm -> FP16_PEDANTIC head -> GPU argmax!
        QASR_CHECK_CUDA(cudaMemcpyAsync(d_ts_idx_, h_ts_global.data(), h_ts_global.size() * 4, cudaMemcpyHostToDevice, stream_));
        launch_gather_rows_f16(cur, d_ts_idx_, d_ts_h, n_ts, d_model_, stream_);
        launch_rmsnorm_f16(d_ts_h, out_norm_w_, d_x, n_ts, d_model_, rms_eps_, stream_);
        QASR_CHECK_CUBLAS(cublasSetStream(cublas_, stream_));
        half a = __float2half(1.0f), b = __float2half(0.0f);
        QASR_CHECK_CUBLAS(cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N, n_classes_, n_ts, d_model_,
            &a, cls_head_.w_f16, CUDA_R_16F, d_model_,
            d_x, CUDA_R_16F, d_model_,
            &b, d_logits, CUDA_R_16F, n_classes_,
            CUBLAS_COMPUTE_16F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
        launch_argmax_rows_f16(d_logits, d_out_bins_, n_ts, n_classes_, stream_);

        std::vector<int32_t> h_bins(n_ts);
        QASR_CHECK_CUDA(cudaMemcpyAsync(h_bins.data(), d_out_bins_, size_t(n_ts) * 4, cudaMemcpyDeviceToHost, stream_));
        QASR_CHECK_CUDA(cudaStreamSynchronize(stream_));

        // 5. Repair monotonicity (O(n log n) LIS) and convert bin IDs -> seconds
        for (int k = 0; k < B; ++k) {
            const auto& it = items[wave_idx[k]];
            int ta = ts_chunk_offset[k], tb = ts_chunk_offset[k + 1];
            std::vector<int> raw_bins(h_bins.begin() + ta, h_bins.begin() + tb);
            auto fixed = repair_monotonic(raw_bins);
            double limit = double(chunks[it.idx].end - chunks[it.idx].start) / double(AUDIO_RATE);
            auto& wvec = out_words[it.idx];
            wvec.reserve(it.units.size());
            for (size_t u = 0; u < it.units.size(); ++u) {
                double s = std::min(fixed[2 * u] * STEP_S, limit);
                double e = std::min(std::max(fixed[2 * u + 1] * STEP_S, s), limit);
                wvec.push_back({it.units[u].text, s, e, it.units[u].start, it.units[u].end});
            }
        }
        if (on_progress && !items.empty()) {
            on_progress(double(pos_i) / double(items.size()));
        }
    }
    out_align_s = now_s() - t0;
}

} // namespace qasr
