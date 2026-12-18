#include "pipeline.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

int main(int argc, char** argv) {
    std::string asr_llm, asr_mm, al_llm, al_mm, audio, ctx, out_json;
    int batch = 44, max_seq = 640;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--asr-llm" && i + 1 < argc) asr_llm = argv[++i];
        else if (a == "--asr-mmproj" && i + 1 < argc) asr_mm = argv[++i];
        else if (a == "--align-llm" && i + 1 < argc) al_llm = argv[++i];
        else if (a == "--align-mmproj" && i + 1 < argc) al_mm = argv[++i];
        else if (a == "--audio" && i + 1 < argc) audio = argv[++i];
        else if (a == "--context" && i + 1 < argc) ctx = argv[++i];
        else if (a == "--batch" && i + 1 < argc) batch = std::atoi(argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc) max_seq = std::atoi(argv[++i]);
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
    }
    if (asr_llm.empty() || al_llm.empty() || audio.empty()) {
        fprintf(stderr, "usage: %s --asr-llm ... --asr-mmproj ... --align-llm ... --align-mmproj ... --audio ... [--context ...] [--out-json ...]\n", argv[0]);
        return 2;
    }

    qasr::EngineRuntime::Config cfg{asr_llm, asr_mm, al_llm, al_mm, batch, max_seq, size_t(420) * 1024 * 1024, 30.0};
    qasr::EngineRuntime rt(cfg);
    rt.ensure_loaded();

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    printf("BOTH MODELS LOADED: weights=%.1f MB | vram_used=%.1f / %.1f MiB (free=%.1f MiB)\n",
           rt.total_weight_bytes() / 1e6,
           (total_b - free_b) / (1024.0 * 1024.0), total_b / (1024.0 * 1024.0),
           free_b / (1024.0 * 1024.0));

    qasr::PipelineOptions opts{"", ctx, true};
    auto tr = rt.transcribe_file(audio, opts);

    printf("E2E RESULT: dur=%.1fs | wall=%.2fs (%.1fx RT, RTF=%.4f) | segs=%zu | words=%zu | finish=%s | lang=%s\n",
           tr.duration, tr.total_s, tr.duration / tr.total_s, tr.total_s / tr.duration,
           tr.segments.size(), tr.words.size(), tr.finish_reason().c_str(), tr.language.c_str());
    printf("  breakdown: encode=%.2fs | prefill=%.2fs | decode=%.2fs | align=%.2fs\n",
           tr.encode_s, tr.prefill_s, tr.decode_s, tr.align_s);

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << qasr::render_transcript(tr, "verbose_json") << "\n";
    }
    rt.unload();
    return 0;
}
