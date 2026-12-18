#include "arena.h"
#include "audio.h"
#include "audio_encoder.h"
#include "gguf.h"
#include "mel.cuh"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

static std::vector<float> half_d2h_f32(const half* d, size_t n) {
    std::vector<uint16_t> h(n);
    QASR_CHECK_CUDA(cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost));
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = qasr::fp16_to_f32(h[i]);
    return out;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <mmproj.gguf> [audio_file]\n", argv[0]); return 2; }
    std::vector<float> wav;
    if (argc >= 3) wav = qasr::decode_audio_ffmpeg(argv[2], 3600.0);
    else {
        wav.resize(30 * qasr::AUDIO_RATE);
        for (size_t i = 0; i < wav.size(); ++i) wav[i] = 0.2f * std::sin(2.0f * 3.14159265f * 440.0f * float(i) / float(qasr::AUDIO_RATE));
    }
    auto chunks = qasr::plan_chunks(wav.data(), int64_t(wav.size()), 30.0, 12.0, 2.0);
    int64_t len = chunks[0].end - chunks[0].start;
    auto mmproj = qasr::GgufFile::open(argv[1]);
    cublasHandle_t cublas; QASR_CHECK_CUBLAS(cublasCreate(&cublas));
    qasr::SharedArena arena; arena.alloc(size_t(420) * 1024 * 1024);

    auto run_mode = [&](qasr::PrecisionMode mode, const char* name, int batch_n) {
        qasr::AudioEncoder enc;
        enc.load(*mmproj, mode, cublas);
        int out_dim = enc.output_dim();
        half* d_out = nullptr;
        QASR_CHECK_CUDA(cudaMalloc(&d_out, size_t(batch_n) * 400 * out_dim * 2));
        std::vector<std::pair<const float*, int64_t>> batch;
        for (int i = 0; i < batch_n; ++i) batch.emplace_back(wav.data() + chunks[0].start, len);
        std::vector<int> counts;
        int n_tok = enc.encode_batch(batch, d_out, arena, counts, nullptr);
        QASR_CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        int iters = 5;
        for (int i = 0; i < iters; ++i) n_tok = enc.encode_batch(batch, d_out, arena, counts, nullptr);
        QASR_CHECK_CUDA(cudaDeviceSynchronize());
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
        printf("[%s] batch=%d n_tok=%d | %.2f ms total | %.2f ms/chunk (%.2f s/hr) | weights=%.1f MB\n",
               name, batch_n, n_tok, ms, ms / batch_n, (ms / batch_n) * 120.0 / 1000.0, enc.weight_bytes() / 1e6);
        auto out = half_d2h_f32(d_out, size_t(counts[0]) * out_dim);
        cudaFree(d_out); enc.unload();
        return out;
    };

    auto ref = run_mode(qasr::PrecisionMode::FP16, "FP16_PEDANTIC", 1);
    auto i8_8 = run_mode(qasr::PrecisionMode::W8A8, "W8A8_FUSED", 8);
    printf("Cosine sim FP16 vs W8A8_FUSED (b=8): %.6f\n", cosine_sim(ref, i8_8));
    cublasDestroy(cublas);
    return 0;
}
