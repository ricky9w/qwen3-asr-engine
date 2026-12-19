#include "llm_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace qasr {

void LlmLayer::free() {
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

AsrEngine::~AsrEngine() { unload(); }

void AsrEngine::alloc_kv_and_meta() {
    max_pages_per_seq_ = (max_seq_len_ + PAGE_SIZE - 1) / PAGE_SIZE;
    max_pages_total_ = max_batch_ * max_pages_per_seq_ + 32;

    size_t per_layer_kv = size_t(max_pages_total_) * PAGE_SIZE * n_heads_kv_ * head_dim_;
    size_t per_layer_sc = size_t(max_pages_total_) * PAGE_SIZE * n_heads_kv_ * sizeof(half);
    kv_bytes_ = size_t(n_layers_) * 2 * (per_layer_kv + per_layer_sc);

    QASR_CHECK_CUDA(cudaMalloc(&k_cache_, size_t(n_layers_) * per_layer_kv));
    QASR_CHECK_CUDA(cudaMalloc(&v_cache_, size_t(n_layers_) * per_layer_kv));
    QASR_CHECK_CUDA(cudaMalloc(&k_scale_, size_t(n_layers_) * per_layer_sc));
    QASR_CHECK_CUDA(cudaMalloc(&v_scale_, size_t(n_layers_) * per_layer_sc));

    free_pages_.resize(max_pages_total_);
    for (int i = 0; i < max_pages_total_; ++i) free_pages_[i] = max_pages_total_ - 1 - i;

    QASR_CHECK_CUDA(cudaMalloc(&d_audio_emb_, size_t(3200) * d_model_ * 2));
    QASR_CHECK_CUDA(cudaMalloc(&d_tok_ids_, size_t(MAX_PREFILL_TOK) * 4));
    QASR_CHECK_CUDA(cudaMalloc(&d_out_ids_, size_t(max_batch_) * 4));
    QASR_CHECK_CUDA(cudaMalloc(&d_pos_, size_t(MAX_PREFILL_TOK) * 4));
    QASR_CHECK_CUDA(cudaMalloc(&d_slot_pages_, size_t(MAX_PREFILL_TOK) * 4));
    QASR_CHECK_CUDA(cudaMalloc(&d_slot_offs_, size_t(MAX_PREFILL_TOK) * 4));
    QASR_CHECK_CUDA(cudaMalloc(&d_page_table_, size_t(max_batch_) * max_pages_per_seq_ * 4));
    QASR_CHECK_CUDA(cudaMalloc(&d_cu_q_, size_t(max_batch_ + 1) * 4));
    QASR_CHECK_CUDA(cudaMalloc(&d_seq_lens_, size_t(max_batch_) * 4));

    QASR_CHECK_CUDA(cudaMallocHost(&h_pos_, size_t(max_batch_) * 4));
    QASR_CHECK_CUDA(cudaMallocHost(&h_sp_, size_t(max_batch_) * 4));
    QASR_CHECK_CUDA(cudaMallocHost(&h_so_, size_t(max_batch_) * 4));
    QASR_CHECK_CUDA(cudaMallocHost(&h_pt_, size_t(max_batch_) * max_pages_per_seq_ * 4));
    QASR_CHECK_CUDA(cudaMallocHost(&h_seq_lens_, size_t(max_batch_) * 4));
    QASR_CHECK_CUDA(cudaMallocHost(&h_tok_ids_, size_t(max_batch_) * 4));
    QASR_CHECK_CUDA(cudaMallocHost(&h_out_ids_, size_t(max_batch_) * 4));
}

void AsrEngine::free_kv_and_meta() {
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto ch = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    cf(k_cache_); cf(v_cache_); cf(k_scale_); cf(v_scale_);
    cf(d_audio_emb_); cf(d_tok_ids_); cf(d_out_ids_);
    cf(d_pos_); cf(d_slot_pages_); cf(d_slot_offs_); cf(d_page_table_); cf(d_cu_q_); cf(d_seq_lens_);
    ch(h_pos_); ch(h_sp_); ch(h_so_); ch(h_pt_); ch(h_seq_lens_); ch(h_tok_ids_); ch(h_out_ids_);
    free_pages_.clear();
}

int AsrEngine::alloc_page() {
    if (free_pages_.empty()) throw std::runtime_error("KV cache out of pages");
    int p = free_pages_.back();
    free_pages_.pop_back();
    return p;
}
void AsrEngine::free_page(int p) { free_pages_.push_back(p); }

void AsrEngine::load(const std::string& llm_gguf_path, const std::string& mmproj_gguf_path,
                     PrecisionMode mode, cublasHandle_t cublas, cudaStream_t stream,
                     SharedArena& arena, int max_batch, int max_seq_len) {
    unload();
    mode_ = mode;
    cublas_ = cublas;
    stream_ = stream;
    arena_ = &arena;
    max_batch_ = max_batch;
    max_seq_len_ = max_seq_len;

    auto llm = GgufFile::open(llm_gguf_path);
    auto mmproj = GgufFile::open(mmproj_gguf_path);
    if (!tokenizer_) tokenizer_ = std::make_unique<Tokenizer>(*llm);

    if (auto kv = llm->get_kv("qwen3vl.block_count")) n_layers_ = int(kv->as_uint(28));
    if (auto kv = llm->get_kv("qwen3vl.embedding_length")) d_model_ = int(kv->as_uint(2048));
    if (auto kv = llm->get_kv("qwen3vl.feed_forward_length")) ffn_dim_ = int(kv->as_uint(6144));
    if (auto kv = llm->get_kv("qwen3vl.attention.head_count")) n_heads_q_ = int(kv->as_uint(16));
    if (auto kv = llm->get_kv("qwen3vl.attention.head_count_kv")) n_heads_kv_ = int(kv->as_uint(8));
    if (auto kv = llm->get_kv("qwen3vl.attention.key_length")) head_dim_ = int(kv->as_uint(128));
    if (auto kv = llm->get_kv("qwen3vl.attention.layer_norm_rms_epsilon")) rms_eps_ = float(kv->as_double(1e-6));
    if (auto kv = llm->get_kv("qwen3vl.rope.freq_base")) rope_theta_ = float(kv->as_double(1e6));
    vocab_size_ = tokenizer_->vocab_size();

    const bool use_i8 = (mode_ == PrecisionMode::W8A8);
    if (!use_i8) throw std::runtime_error("Milestone 2 fused AsrEngine runs in W8A8 mode");

    upload_linear(tok_emb_lm_head_, llm->tensor("token_embd.weight"), vocab_size_, d_model_, true);
    upload_f32(out_norm_w_, llm->tensor("output_norm.weight"));

    layers_.resize(n_layers_);
    int q_dim = n_heads_q_ * head_dim_;
    int kv_dim = n_heads_kv_ * head_dim_;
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

    weight_bytes_ = tok_emb_lm_head_.bytes();
    for (const auto& L : layers_) {
        weight_bytes_ += L.w_qkv.bytes() + L.w_o.bytes() + L.w_gate_up.bytes() + L.w_down.bytes();
    }

    audio_enc_.load(*mmproj, mode_, cublas_);
    alloc_kv_and_meta();
    loaded_ = true;
}

void AsrEngine::unload() {
    if (!loaded_ && layers_.empty()) return;
    audio_enc_.unload();
    tok_emb_lm_head_.free();
    if (out_norm_w_) { cudaFree(out_norm_w_); out_norm_w_ = nullptr; }
    for (auto& L : layers_) L.free();
    layers_.clear();
    free_kv_and_meta();
    // Keep parsed CPU-only tokenizer_ cached across GPU unload/reload.
    loaded_ = false;
}

half* AsrEngine::forward_layers(
    int M, bool is_decode, int B, int max_q,
    const int* h_pos, const int* h_slot_pages, const int* h_slot_offs,
    const int* h_page_table, const int* h_cu_q, const int* h_seq_lens,
    half* d_x, half* d_x2, half* d_q, half* d_k, half* d_v, half* d_attn,
    int8_t* d_xi8, float* d_sx, int32_t* d_yi32
) {
    QASR_CHECK_CUDA(cudaMemcpyAsync(d_pos_, h_pos, size_t(M) * 4, cudaMemcpyHostToDevice, stream_));
    QASR_CHECK_CUDA(cudaMemcpyAsync(d_slot_pages_, h_slot_pages, size_t(M) * 4, cudaMemcpyHostToDevice, stream_));
    QASR_CHECK_CUDA(cudaMemcpyAsync(d_slot_offs_, h_slot_offs, size_t(M) * 4, cudaMemcpyHostToDevice, stream_));
    if (h_page_table)
        QASR_CHECK_CUDA(cudaMemcpyAsync(d_page_table_, h_page_table, size_t(B) * max_pages_per_seq_ * 4, cudaMemcpyHostToDevice, stream_));
    if (h_seq_lens)
        QASR_CHECK_CUDA(cudaMemcpyAsync(d_seq_lens_, h_seq_lens, size_t(B) * 4, cudaMemcpyHostToDevice, stream_));
    if (!is_decode && h_cu_q)
        QASR_CHECK_CUDA(cudaMemcpyAsync(d_cu_q_, h_cu_q, size_t(B + 1) * 4, cudaMemcpyHostToDevice, stream_));

    const float attn_scale = 1.0f / std::sqrt(float(head_dim_));
    const int q_dim = n_heads_q_ * head_dim_;
    const int kv_dim = n_heads_kv_ * head_dim_;
    const size_t per_layer_kv = size_t(max_pages_total_) * PAGE_SIZE * n_heads_kv_ * head_dim_;
    const size_t per_layer_sc = size_t(max_pages_total_) * PAGE_SIZE * n_heads_kv_;

    half* cur = d_x;
    half* nxt = d_x2;
    for (int i = 0; i < n_layers_; ++i) {
        const auto& L = layers_[i];
        // 1. RMSNorm -> INT8, single fused QKV GEMM, split to Q/K/V FP16
        launch_rmsnorm_f16_to_i8(cur, L.attn_norm_w, d_xi8, d_sx, M, d_model_, rms_eps_, stream_);
        linear_gemm_prequant_i32(cublas_, stream_, L.w_qkv, M, d_xi8, d_sx, d_yi32);
        launch_split_qkv_dequant_f16(d_yi32, d_sx, L.w_qkv.s_w, nullptr, d_q, d_k, d_v, M, q_dim, kv_dim, stream_);

        // 2. Fused per-head QK-RMSNorm + 1D RoPE
        launch_qk_norm_rope_f16(d_q, d_k, L.q_norm_w, L.k_norm_w, d_pos_,
                                M, n_heads_q_, n_heads_kv_, head_dim_, rms_eps_, rope_theta_, stream_);

        // 3. Paged INT8 KV Write
        int8_t* kc = k_cache_ + size_t(i) * per_layer_kv;
        int8_t* vc = v_cache_ + size_t(i) * per_layer_kv;
        half* ks = k_scale_ + size_t(i) * per_layer_sc;
        half* vs = v_scale_ + size_t(i) * per_layer_sc;
        launch_kv_write_paged_i8(d_k, d_v, kc, ks, vc, vs, d_slot_pages_, d_slot_offs_,
                                 M, PAGE_SIZE, n_heads_kv_, head_dim_, stream_);

        // 4. Tiled FlashAttention (prefill) or GQA 2:1 Shared-KV FlashDecoding (decode)
        if (is_decode) {
            launch_decode_attn_paged_i8(d_q, kc, ks, vc, vs, d_page_table_, max_pages_per_seq_,
                                        d_seq_lens_, d_attn, B, PAGE_SIZE, n_heads_q_, n_heads_kv_, head_dim_, attn_scale, stream_);
        } else {
            launch_prefill_attn_paged_i8(d_q, kc, ks, vc, vs, d_page_table_, max_pages_per_seq_,
                                         d_cu_q_, d_seq_lens_, d_attn, B, max_q, PAGE_SIZE, n_heads_q_, n_heads_kv_, head_dim_, attn_scale, stream_);
        }

        // 5. O proj + residual
        linear_gemm_f16(cublas_, stream_, L.w_o, M, d_attn, nxt, d_xi8, d_sx, d_yi32, false, cur);
        std::swap(cur, nxt);

        // 6. RMSNorm -> INT8, single fused Gate+Up GEMM, fused SwiGLU -> INT8, Down GEMM + residual!
        launch_rmsnorm_f16_to_i8(cur, L.ffn_norm_w, d_xi8, d_sx, M, d_model_, rms_eps_, stream_);
        linear_gemm_prequant_i32(cublas_, stream_, L.w_gate_up, M, d_xi8, d_sx, d_yi32);
        launch_swiglu_fused_i32_to_i8(d_yi32, L.w_gate_up.s_w, d_sx, d_xi8, d_sx, M, ffn_dim_, stream_);
        linear_gemm_prequant(cublas_, stream_, L.w_down, M, d_xi8, d_sx, d_yi32, nxt, false, cur);
        std::swap(cur, nxt);
    }
    return cur;
}

void AsrEngine::sample_greedy(const half* d_hidden, int B, int8_t* d_xi8, float* d_sx,
                              int32_t* d_logits_i32, std::vector<int32_t>& out_ids) {
    out_ids.resize(B);
    launch_rmsnorm_f16_to_i8(d_hidden, out_norm_w_, d_xi8, d_sx, B, d_model_, rms_eps_, stream_);
    linear_gemm_prequant_i32(cublas_, stream_, tok_emb_lm_head_, B, d_xi8, d_sx, d_logits_i32);
    launch_argmax_rows_i32(d_logits_i32, tok_emb_lm_head_.s_w, d_out_ids_, B, vocab_size_, stream_);
    QASR_CHECK_CUDA(cudaMemcpyAsync(h_out_ids_, d_out_ids_, size_t(B) * 4, cudaMemcpyDeviceToHost, stream_));
    QASR_CHECK_CUDA(cudaStreamSynchronize(stream_));
    std::memcpy(out_ids.data(), h_out_ids_, size_t(B) * 4);
}

void AsrEngine::prefill_prefix(const std::vector<int32_t>& prefix_ids, std::vector<int>& out_pages) {
    int L = int(prefix_ids.size());
    int n_pg = (L + PAGE_SIZE - 1) / PAGE_SIZE;
    out_pages.resize(n_pg);
    std::vector<int> h_pt(max_pages_per_seq_, 0);
    for (int i = 0; i < n_pg; ++i) { out_pages[i] = alloc_page(); h_pt[i] = out_pages[i]; }
    std::vector<int> h_pos(L), h_sp(L), h_so(L);
    for (int i = 0; i < L; ++i) { h_pos[i] = i; h_sp[i] = out_pages[i / PAGE_SIZE]; h_so[i] = i % PAGE_SIZE; }
    int h_cu[2] = {0, L};
    int h_sl[1] = {L};

    auto c = arena_->cursor();
    half* d_x    = c.take<half>(size_t(L) * d_model_);
    half* d_x2   = c.take<half>(size_t(L) * d_model_);
    half* d_q    = c.take<half>(size_t(L) * n_heads_q_ * head_dim_);
    half* d_k    = c.take<half>(size_t(L) * n_heads_kv_ * head_dim_);
    half* d_v    = c.take<half>(size_t(L) * n_heads_kv_ * head_dim_);
    half* d_attn = c.take<half>(size_t(L) * n_heads_q_ * head_dim_);
    int8_t* d_xi8 = c.take<int8_t>(size_t(L) * ffn_dim_);
    float* d_sx   = c.take<float>(L);
    int32_t* d_yi32 = c.take<int32_t>(size_t(L) * 2 * ffn_dim_);

    QASR_CHECK_CUDA(cudaMemcpyAsync(d_tok_ids_, prefix_ids.data(), size_t(L) * 4, cudaMemcpyHostToDevice, stream_));
    launch_embed_lookup_i8(tok_emb_lm_head_.w_i8, tok_emb_lm_head_.s_w, d_tok_ids_, d_x, L, d_model_, stream_);
    forward_layers(L, false, 1, L, h_pos.data(), h_sp.data(), h_so.data(), h_pt.data(), h_cu, h_sl,
                   d_x, d_x2, d_q, d_k, d_v, d_attn, d_xi8, d_sx, d_yi32);
    QASR_CHECK_CUDA(cudaStreamSynchronize(stream_));
}

void AsrEngine::run_chunks_batched(
    const float* samples, const std::vector<Chunk>& chunks,
    const std::vector<int32_t>& prefix_ids, const std::vector<int>& prefix_pages,
    const std::vector<int32_t>& suffix_ids, const std::string& forced_lang,
    std::vector<ChunkResult>& out_results, TranscribeStats& stats,
    const std::function<void(double)>& on_progress
) {
    const int N = int(chunks.size());
    out_results.assign(N, {});
    if (N == 0) return;
    int completed_chunks = 0;
    double last_prog = -1.0;
    auto report_prog = [&](double p) {
        if (!on_progress) return;
        p = std::clamp(p, 0.0, 0.99);
        if (p > last_prog + 0.005) {
            last_prog = p;
            on_progress(p);
        }
    };

    const int prefix_len = int(prefix_ids.size());
    const int prefix_rem = prefix_len % PAGE_SIZE;
    const bool share_last_partial = (prefix_rem != 0);
    const int full_prefix_pages = prefix_len / PAGE_SIZE;

    auto clone_partial_prefix_page = [&](int dst_pg) {
        int src_pg = prefix_pages[full_prefix_pages];
        size_t per_layer_kv = size_t(max_pages_total_) * PAGE_SIZE * n_heads_kv_ * head_dim_;
        size_t per_layer_sc = size_t(max_pages_total_) * PAGE_SIZE * n_heads_kv_;
        size_t pg_kv_bytes = size_t(PAGE_SIZE) * n_heads_kv_ * head_dim_;
        size_t pg_sc_bytes = size_t(PAGE_SIZE) * n_heads_kv_ * sizeof(half);
        for (int l = 0; l < n_layers_; ++l) {
            QASR_CHECK_CUDA(cudaMemcpyAsync(
                k_cache_ + size_t(l) * per_layer_kv + size_t(dst_pg) * pg_kv_bytes,
                k_cache_ + size_t(l) * per_layer_kv + size_t(src_pg) * pg_kv_bytes,
                pg_kv_bytes, cudaMemcpyDeviceToDevice, stream_));
            QASR_CHECK_CUDA(cudaMemcpyAsync(
                v_cache_ + size_t(l) * per_layer_kv + size_t(dst_pg) * pg_kv_bytes,
                v_cache_ + size_t(l) * per_layer_kv + size_t(src_pg) * pg_kv_bytes,
                pg_kv_bytes, cudaMemcpyDeviceToDevice, stream_));
            QASR_CHECK_CUDA(cudaMemcpyAsync(
                k_scale_ + size_t(l) * per_layer_sc + size_t(dst_pg) * (PAGE_SIZE * n_heads_kv_),
                k_scale_ + size_t(l) * per_layer_sc + size_t(src_pg) * (PAGE_SIZE * n_heads_kv_),
                pg_sc_bytes, cudaMemcpyDeviceToDevice, stream_));
            QASR_CHECK_CUDA(cudaMemcpyAsync(
                v_scale_ + size_t(l) * per_layer_sc + size_t(dst_pg) * (PAGE_SIZE * n_heads_kv_),
                v_scale_ + size_t(l) * per_layer_sc + size_t(src_pg) * (PAGE_SIZE * n_heads_kv_),
                pg_sc_bytes, cudaMemcpyDeviceToDevice, stream_));
        }
    };

    struct Slot {
        int chunk_idx = -1;
        std::vector<int> pages;
        int seq_len = 0, limit = 0, gen_count = 0;
        int32_t last_tok = 0;
        std::vector<int32_t> gen_ids;
    };

    std::vector<Slot> active;
    active.reserve(max_batch_);
    int next_chunk = 0;

    auto release_slot = [&](Slot& s, const std::string& reason) {
        auto& r = out_results[s.chunk_idx];
        r.start = chunks[s.chunk_idx].start;
        r.end = chunks[s.chunk_idx].end;
        r.lead = chunks[s.chunk_idx].lead;
        r.finish_reason = reason;
        r.n_output_tokens = s.gen_count;
        r.text = parse_asr_output(tokenizer_->decode(s.gen_ids, false), r.language, forced_lang);
        stats.total_output_tok += s.gen_count;
        ++completed_chunks;
        for (size_t i = full_prefix_pages; i < s.pages.size(); ++i) free_page(s.pages[i]);
    };

    auto fill_wave = [&]() {
        while (next_chunk < N && int(active.size()) < max_batch_) {
            int room = max_batch_ - int(active.size());
            int wave_n = std::min({room, N - next_chunk, 8});

            std::vector<std::pair<const float*, int64_t>> w_audio;
            w_audio.reserve(wave_n);
            for (int k = 0; k < wave_n; ++k) {
                const auto& c = chunks[next_chunk + k];
                w_audio.emplace_back(samples + c.start, c.end - c.start);
            }

            double t0 = now_s();
            std::vector<int> aud_counts;
            audio_enc_.encode_batch(w_audio, d_audio_emb_, *arena_, aud_counts, stream_);
            QASR_CHECK_CUDA(cudaStreamSynchronize(stream_));
            stats.encode_s += now_s() - t0;

            double t1 = now_s();
            int total_q = 0, max_q = 0;
            std::vector<int> h_cu_q = {0};
            std::vector<int> h_pos, h_sp, h_so, h_seq_lens, h_last_row;
            std::vector<int> h_pt(size_t(wave_n) * max_pages_per_seq_, 0);
            std::vector<int> start_slot_idx;

            for (int k = 0; k < wave_n; ++k) {
                int cidx = next_chunk + k;
                const auto& c = chunks[cidx];
                int q_len = aud_counts[k] + int(suffix_ids.size());
                int total_len = prefix_len + q_len;
                max_q = std::max(max_q, q_len);

                Slot s;
                s.chunk_idx = cidx;
                s.seq_len = total_len;
                s.limit = 48 + int(double(c.end - c.start) / AUDIO_RATE * 12.0);
                if (total_len + s.limit > max_seq_len_) {
                    s.limit = std::max(32, max_seq_len_ - total_len - 1);
                }
                for (int p = 0; p < full_prefix_pages; ++p) s.pages.push_back(prefix_pages[p]);
                int needed_pages = (total_len + PAGE_SIZE - 1) / PAGE_SIZE;
                for (int p = full_prefix_pages; p < needed_pages; ++p) {
                    int pg = alloc_page();
                    if (p == full_prefix_pages && share_last_partial) clone_partial_prefix_page(pg);
                    s.pages.push_back(pg);
                }
                for (size_t p = 0; p < s.pages.size(); ++p) h_pt[size_t(k) * max_pages_per_seq_ + p] = s.pages[p];
                for (int t = 0; t < q_len; ++t) {
                    int abs_pos = prefix_len + t;
                    h_pos.push_back(abs_pos);
                    h_sp.push_back(s.pages[abs_pos / PAGE_SIZE]);
                    h_so.push_back(abs_pos % PAGE_SIZE);
                }
                h_seq_lens.push_back(total_len);
                h_cu_q.push_back(total_q + q_len);
                h_last_row.push_back(total_q + q_len - 1);
                total_q += q_len;
                out_results[cidx].n_prompt_tokens = total_len;
                stats.total_prompt_tok += total_len;
                start_slot_idx.push_back(int(active.size()));
                active.push_back(std::move(s));
            }

            // Carve prefill slices from SharedArena
            auto cp = arena_->cursor();
            half* d_x     = cp.take<half>(size_t(total_q) * d_model_);
            half* d_x2    = cp.take<half>(size_t(total_q) * d_model_);
            half* d_q     = cp.take<half>(size_t(total_q) * n_heads_q_ * head_dim_);
            half* d_k     = cp.take<half>(size_t(total_q) * n_heads_kv_ * head_dim_);
            half* d_v     = cp.take<half>(size_t(total_q) * n_heads_kv_ * head_dim_);
            half* d_attn  = cp.take<half>(size_t(total_q) * n_heads_q_ * head_dim_);
            int8_t* d_xi8 = cp.take<int8_t>(size_t(total_q) * ffn_dim_);
            float* d_sx   = cp.take<float>(total_q);
            int32_t* d_yi32 = cp.take<int32_t>(size_t(total_q) * 2 * ffn_dim_);
            int32_t* d_logits = cp.take<int32_t>(size_t(max_batch_) * vocab_size_);

            int aud_off = 0, dst_off = 0;
            half* d_suf_emb = d_audio_emb_ + size_t(3150) * d_model_;
            QASR_CHECK_CUDA(cudaMemcpyAsync(d_tok_ids_, suffix_ids.data(), suffix_ids.size() * 4, cudaMemcpyHostToDevice, stream_));
            launch_embed_lookup_i8(tok_emb_lm_head_.w_i8, tok_emb_lm_head_.s_w, d_tok_ids_, d_suf_emb, int(suffix_ids.size()), d_model_, stream_);
            for (int k = 0; k < wave_n; ++k) {
                int alen = aud_counts[k], slen = int(suffix_ids.size());
                launch_copy_rows_f16(d_audio_emb_ + size_t(aud_off) * d_model_, d_x + size_t(dst_off) * d_model_, alen, d_model_, stream_);
                launch_copy_rows_f16(d_suf_emb, d_x + size_t(dst_off + alen) * d_model_, slen, d_model_, stream_);
                aud_off += alen;
                dst_off += alen + slen;
            }

            half* hidden = forward_layers(total_q, false, wave_n, max_q,
                                          h_pos.data(), h_sp.data(), h_so.data(),
                                          h_pt.data(), h_cu_q.data(), h_seq_lens.data(),
                                          d_x, d_x2, d_q, d_k, d_v, d_attn, d_xi8, d_sx, d_yi32);

            QASR_CHECK_CUDA(cudaMemcpyAsync(d_cu_q_, h_last_row.data(), size_t(wave_n) * 4, cudaMemcpyHostToDevice, stream_));
            launch_gather_rows_f16(hidden, d_cu_q_, d_x, wave_n, d_model_, stream_);
            std::vector<int32_t> first_toks;
            sample_greedy(d_x, wave_n, d_xi8, d_sx, d_logits, first_toks);
            stats.prefill_s += now_s() - t1;

            const int32_t eos1 = tokenizer_->im_end_id(), eos2 = tokenizer_->endoftext_id();
            for (int k = wave_n - 1; k >= 0; --k) {
                Slot& s = active[start_slot_idx[k]];
                int32_t tok = first_toks[k];
                if (tok == eos1 || tok == eos2) {
                    release_slot(s, "eos");
                    active.erase(active.begin() + start_slot_idx[k]);
                } else {
                    s.gen_ids.push_back(tok);
                    s.last_tok = tok;
                    s.gen_count = 1;
                }
            }
            next_chunk += wave_n;
            report_prog(0.55 * double(next_chunk) / double(N));
        }
    };

    const int32_t eos1 = tokenizer_->im_end_id(), eos2 = tokenizer_->endoftext_id();
    fill_wave();

    while (!active.empty()) {
        double t0 = now_s();
        const int B = int(active.size());
        std::memset(h_pt_, 0, size_t(B) * max_pages_per_seq_ * sizeof(int));
        for (int b = 0; b < B; ++b) {
            Slot& s = active[b];
            int pos = s.seq_len;
            int pg_idx = pos / PAGE_SIZE;
            if (pg_idx >= int(s.pages.size())) s.pages.push_back(alloc_page());
            s.seq_len += 1;
            h_tok_ids_[b] = s.last_tok;
            h_pos_[b] = pos;
            h_sp_[b] = s.pages[pg_idx];
            h_so_[b] = pos % PAGE_SIZE;
            h_seq_lens_[b] = s.seq_len;
            for (size_t p = 0; p < s.pages.size(); ++p) h_pt_[size_t(b) * max_pages_per_seq_ + p] = s.pages[p];
        }

        auto cd = arena_->cursor();
        half* d_x     = cd.take<half>(size_t(B) * d_model_);
        half* d_x2    = cd.take<half>(size_t(B) * d_model_);
        half* d_q     = cd.take<half>(size_t(B) * n_heads_q_ * head_dim_);
        half* d_k     = cd.take<half>(size_t(B) * n_heads_kv_ * head_dim_);
        half* d_v     = cd.take<half>(size_t(B) * n_heads_kv_ * head_dim_);
        half* d_attn  = cd.take<half>(size_t(B) * n_heads_q_ * head_dim_);
        int8_t* d_xi8 = cd.take<int8_t>(size_t(B) * ffn_dim_);
        float* d_sx   = cd.take<float>(B);
        int32_t* d_yi32 = cd.take<int32_t>(size_t(B) * 2 * ffn_dim_);
        int32_t* d_logits = cd.take<int32_t>(size_t(B) * vocab_size_);

        QASR_CHECK_CUDA(cudaMemcpyAsync(d_tok_ids_, h_tok_ids_, size_t(B) * 4, cudaMemcpyHostToDevice, stream_));
        launch_embed_lookup_i8(tok_emb_lm_head_.w_i8, tok_emb_lm_head_.s_w, d_tok_ids_, d_x, B, d_model_, stream_);

        half* hidden = forward_layers(B, true, B, 1, h_pos_, h_sp_, h_so_, h_pt_, nullptr, h_seq_lens_,
                                      d_x, d_x2, d_q, d_k, d_v, d_attn, d_xi8, d_sx, d_yi32);
        std::vector<int32_t> next_toks;
        sample_greedy(hidden, B, d_xi8, d_sx, d_logits, next_toks);
        stats.decode_s += now_s() - t0;
        stats.decode_steps += 1;

        bool freed_any = false;
        for (int b = B - 1; b >= 0; --b) {
            Slot& s = active[b];
            int32_t tok = next_toks[b];
            if (tok == eos1 || tok == eos2) {
                release_slot(s, "eos");
                active.erase(active.begin() + b);
                freed_any = true;
                continue;
            }
            s.gen_ids.push_back(tok);
            s.last_tok = tok;
            s.gen_count += 1;
            if (s.gen_count >= s.limit) {
                release_slot(s, "length");
                active.erase(active.begin() + b);
                freed_any = true;
                continue;
            }
            if ((s.gen_count % 24) == 0 && s.gen_count >= 48) {
                if (is_looping(tokenizer_->decode(s.gen_ids, false))) {
                    release_slot(s, "repetition");
                    active.erase(active.begin() + b);
                    freed_any = true;
                }
            }
        }
        if (freed_any || (stats.decode_steps % 16) == 0) {
            double frac_prefill = 0.55 * double(next_chunk) / double(N);
            double frac_done = double(completed_chunks) / double(N);
            double frac_active = 0.0;
            for (const auto& s : active) {
                frac_active += std::min(0.95, double(s.gen_count) / std::max(1.0, double(s.limit) * 0.55));
            }
            frac_active /= double(N);
            report_prog(std::max(frac_prefill, frac_done + 0.45 * frac_active));
        }
        if (freed_any && next_chunk < N && (max_batch_ - int(active.size()) >= 8 || active.empty())) {
            fill_wave();
        }
    }
    if (on_progress) on_progress(1.0);
}

std::string AsrEngine::transcribe(
    const float* samples, int64_t n_samples, const std::string& context,
    const std::string& forced_lang, std::vector<ChunkResult>& out_chunks, TranscribeStats& out_stats,
    const std::function<void(double)>& on_progress
) {
    out_stats = {};
    out_stats.audio_s = double(n_samples) / double(AUDIO_RATE);
    double t_all = now_s();

    auto chunks = plan_chunks(samples, n_samples, 30.0, 12.0, 2.0);
    out_stats.n_chunks = int(chunks.size());
    if (chunks.empty()) { out_chunks.clear(); return ""; }

    std::string prefix_str = "<|im_start|>system\n" + context + "<|im_end|>\n<|im_start|>user\n<|audio_start|>";
    std::string suffix_str = "<|audio_end|><|im_end|>\n<|im_start|>assistant\n";
    if (!forced_lang.empty()) suffix_str += "language " + forced_lang + "<asr_text>";
    auto prefix_ids = tokenizer_->encode(prefix_str, true);
    auto suffix_ids = tokenizer_->encode(suffix_str, true);

    std::vector<int> prefix_pages;
    double tp = now_s();
    prefill_prefix(prefix_ids, prefix_pages);
    out_stats.prefill_s += now_s() - tp;

    run_chunks_batched(samples, chunks, prefix_ids, prefix_pages, suffix_ids, forced_lang, out_chunks, out_stats, on_progress);

    for (int round = 0; round < 2; ++round) {
        std::vector<Chunk> retry_chunks;
        std::vector<std::pair<int, int>> retry_map;
        for (int i = 0; i < int(out_chunks.size()); ++i) {
            double dur = double(out_chunks[i].end - out_chunks[i].start) / AUDIO_RATE;
            if (out_chunks[i].finish_reason != "eos" && dur >= 8.0) {
                auto [l, r] = split_half(samples, n_samples, {out_chunks[i].start, out_chunks[i].end, out_chunks[i].lead});
                retry_map.emplace_back(i, 0); retry_chunks.push_back(l);
                retry_map.emplace_back(i, 1); retry_chunks.push_back(r);
            }
        }
        if (retry_chunks.empty()) break;
        out_stats.n_retries += int(retry_map.size()) / 2;
        std::vector<ChunkResult> retry_res;
        run_chunks_batched(samples, retry_chunks, prefix_ids, prefix_pages, suffix_ids, forced_lang, retry_res, out_stats);
        for (size_t k = 0; k + 1 < retry_res.size(); k += 2) {
            int oi = retry_map[k].first;
            auto seam = compute_seam(retry_res[k].text, retry_res[k + 1].text, false);
            out_chunks[oi].text = retry_res[k].text.substr(0, seam.keep) + seam.sep + retry_res[k + 1].text.substr(seam.drop);
            out_chunks[oi].language = !retry_res[k].language.empty() ? retry_res[k].language : retry_res[k + 1].language;
            out_chunks[oi].finish_reason = (retry_res[k].finish_reason == "eos" && retry_res[k + 1].finish_reason == "eos") ? "eos" :
                ((retry_res[k].finish_reason == "repetition" || retry_res[k + 1].finish_reason == "repetition") ? "repetition" : "length");
        }
    }

    for (int p : prefix_pages) free_page(p);
    std::string full;
    for (const auto& c : out_chunks) {
        auto s = compute_seam(full, c.text, c.lead > 0);
        full = full.substr(0, s.keep) + s.sep + c.text.substr(s.drop);
    }
    out_stats.total_s = now_s() - t_all;
    return full;
}

} // namespace qasr
