#include "arena.h"
#include "audio.h"
#include "llm_engine.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static std::string json_escape(const std::string& s) {
    std::string o; o.reserve(s.size() + 16);
    for (unsigned char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (c < 0x20) { char buf[8]; snprintf(buf, sizeof(buf), "\\u%04x", c); o += buf; }
        else o.push_back(char(c));
    }
    return o;
}

int main(int argc, char** argv) {
    std::string llm_path, mmproj_path, audio_path, context, lang, out_json;
    int batch = 48, max_seq = 640;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--llm" && i + 1 < argc) llm_path = argv[++i];
        else if (a == "--mmproj" && i + 1 < argc) mmproj_path = argv[++i];
        else if (a == "--audio" && i + 1 < argc) audio_path = argv[++i];
        else if (a == "--context" && i + 1 < argc) context = argv[++i];
        else if (a == "--language" && i + 1 < argc) lang = argv[++i];
        else if (a == "--batch" && i + 1 < argc) batch = std::atoi(argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc) max_seq = std::atoi(argv[++i]);
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
    }
    if (llm_path.empty() || mmproj_path.empty() || audio_path.empty()) {
        fprintf(stderr, "usage: %s --llm <gguf> --mmproj <gguf> --audio <file> [--context ...] [--batch 48] [--max-seq 640] [--out-json out.json]\n", argv[0]);
        return 2;
    }

    cublasHandle_t cublas; QASR_CHECK_CUBLAS(cublasCreate(&cublas));
    cudaStream_t stream; QASR_CHECK_CUDA(cudaStreamCreate(&stream));
    qasr::SharedArena arena; arena.alloc(size_t(420) * 1024 * 1024);

    qasr::AsrEngine eng;
    eng.load(llm_path, mmproj_path, qasr::PrecisionMode::W8A8, cublas, stream, arena, batch, max_seq);

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    printf("Loaded (B=%d, max_seq=%d): weights=%.1f MB | kv=%.1f MB | arena=%.1f MB | vram_used=%.1f / %.1f MiB (free=%.1f MiB)\n",
           batch, max_seq, eng.weight_bytes() / 1e6, eng.kv_bytes() / 1e6, arena.capacity() / 1e6,
           (total_b - free_b) / (1024.0 * 1024.0), total_b / (1024.0 * 1024.0), free_b / (1024.0 * 1024.0));

    auto wav = qasr::decode_audio_ffmpeg(audio_path, 3600.0);
    std::vector<qasr::ChunkResult> chunks;
    qasr::TranscribeStats st;
    std::string text = eng.transcribe(wav.data(), int64_t(wav.size()), context, lang, chunks, st);

    printf("RESULT: dur=%.1fs | chunks=%d (retries=%d) | wall=%.2fs (%.1fx RT, RTF=%.4f)\n",
           st.audio_s, st.n_chunks, st.n_retries, st.total_s, st.audio_s / st.total_s, st.total_s / st.audio_s);
    printf("  breakdown: encode=%.2fs | prefill=%.2fs | decode=%.2fs (%d steps, %.1f agg tok/s)\n",
           st.encode_s, st.prefill_s, st.decode_s, st.decode_steps,
           st.decode_s > 0 ? st.total_output_tok / st.decode_s : 0.0);
    printf("  tokens: prompt=%d output=%d\n", st.total_prompt_tok, st.total_output_tok);

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << "{\n  \"duration\": " << st.audio_s << ",\n  \"total_s\": " << st.total_s
          << ",\n  \"text\": \"" << json_escape(text) << "\",\n  \"chunks\": [\n";
        for (size_t i = 0; i < chunks.size(); ++i) {
            const auto& c = chunks[i];
            f << "    {\"start\": " << (double(c.start) / qasr::AUDIO_RATE)
              << ", \"end\": " << (double(c.end) / qasr::AUDIO_RATE)
              << ", \"finish_reason\": \"" << c.finish_reason << "\", \"out_tok\": " << c.n_output_tokens << "}"
              << (i + 1 < chunks.size() ? "," : "") << "\n";
        }
        f << "  ]\n}\n";
    }
    eng.unload(); arena.free(); cudaStreamDestroy(stream); cublasDestroy(cublas);
    return 0;
}
