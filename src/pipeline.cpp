#include "pipeline.h"

#include "json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <thread>

namespace qasr {

using json = nlohmann::json;

namespace {

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double round3(double v) {
    return std::round(v * 1000.0) / 1000.0;
}

std::string trim_str(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::string fmt_clock(double seconds, char mark) {
    int64_t ms = int64_t(std::llround(seconds * 1000.0));
    if (ms < 0) ms = 0;
    int64_t h = ms / 3600000;
    int64_t m = (ms / 60000) % 60;
    int64_t s = (ms / 1000) % 60;
    int64_t r = ms % 1000;
    char buf[32];
    snprintf(buf, sizeof(buf), "%02lld:%02lld:%02lld%c%03lld",
             (long long)h, (long long)m, (long long)s, mark, (long long)r);
    return buf;
}

std::vector<Segment> group_by_sentence(const std::string& text, const std::vector<Word>& words) {
    std::vector<Segment> segs;
    auto spans = split_sentences(text, 42);
    size_t i = 0;
    for (const auto& sp : spans) {
        std::vector<const Word*> inside;
        while (i < words.size() && words[i].span_end <= sp.end) {
            if (words[i].span_start >= sp.start) inside.push_back(&words[i]);
            ++i;
        }
        if (!inside.empty()) {
            segs.push_back({inside.front()->start, inside.back()->end, trim_str(text.substr(sp.start, sp.end - sp.start))});
        }
    }
    return segs;
}

} // namespace

std::string Transcript::finish_reason() const {
    for (const auto& c : chunks) if (c.finish_reason == "repetition") return "repetition";
    for (const auto& c : chunks) if (c.finish_reason == "length") return "length";
    return "eos";
}

Transcript assemble_transcript(
    const std::vector<ChunkResult>& chunks,
    const std::vector<std::vector<Word>>& words_per_chunk,
    const std::vector<bool>& aligned_per_chunk,
    double duration,
    bool want_words
) {
    Transcript tr;
    tr.duration = duration;
    tr.has_words = want_words;

    std::string text;
    std::vector<Word> all_words;
    std::vector<size_t> starts;
    starts.reserve(chunks.size() + 1);

    for (size_t idx = 0; idx < chunks.size(); ++idx) {
        const auto& c = chunks[idx];
        auto seam = compute_seam(text, c.text, c.lead > 0);
        // Drop words that fall past seam.keep
        while (!all_words.empty() && all_words.back().span_end > seam.keep) {
            all_words.pop_back();
        }
        // Pull back chunk starts that fall past seam.keep: those chunks are now empty
        for (auto& s : starts) s = std::min(s, seam.keep);
        text = text.substr(0, seam.keep) + seam.sep;
        double offset = double(c.start) / double(AUDIO_RATE);
        int64_t shift = int64_t(text.size()) - int64_t(seam.drop);
        if (want_words && idx < words_per_chunk.size()) {
            for (const auto& w : words_per_chunk[idx]) {
                if (w.span_start >= seam.drop) {
                    all_words.push_back({
                        w.text,
                        w.start + offset,
                        w.end + offset,
                        size_t(int64_t(w.span_start) + shift),
                        size_t(int64_t(w.span_end) + shift),
                    });
                }
            }
        }
        starts.push_back(text.size());
        text += c.text.substr(seam.drop);

        ChunkReport rep;
        rep.start = double(c.start) / double(AUDIO_RATE);
        rep.end = double(c.end) / double(AUDIO_RATE);
        rep.finish_reason = c.finish_reason;
        rep.language = c.language;
        if (want_words) {
            rep.has_aligned = true;
            rep.aligned = (idx < aligned_per_chunk.size() ? aligned_per_chunk[idx] : false) || c.text.empty();
        }
        tr.chunks.push_back(std::move(rep));
    }
    starts.push_back(text.size());
    tr.text = std::move(text);

    // Majority language weighted by text length
    std::map<std::string, size_t> lang_wt;
    for (size_t i = 0; i < tr.chunks.size(); ++i) {
        if (!tr.chunks[i].language.empty()) lang_wt[tr.chunks[i].language] += (starts[i + 1] - starts[i]);
    }
    size_t best_w = 0;
    for (const auto& [l, w] : lang_wt) {
        if (w > best_w) { best_w = w; tr.language = l; }
    }

    bool all_aligned = want_words;
    for (const auto& r : tr.chunks) if (!r.aligned) all_aligned = false;

    if (all_aligned && !all_words.empty()) {
        tr.segments = group_by_sentence(tr.text, all_words);
    } else {
        for (size_t i = 0; i < tr.chunks.size(); ++i) {
            std::string seg_t = trim_str(tr.text.substr(starts[i], starts[i + 1] - starts[i]));
            if (!seg_t.empty()) tr.segments.push_back({tr.chunks[i].start, tr.chunks[i].end, std::move(seg_t)});
        }
    }
    if (want_words) tr.words = std::move(all_words);
    return tr;
}

std::string render_transcript(const Transcript& t, const std::string& fmt) {
    if (fmt == "json") {
        return json({{"text", t.text}}).dump();
    }
    if (fmt == "text") {
        return t.text + "\n";
    }
    if (fmt == "srt" || fmt == "vtt") {
        char mark = (fmt == "srt") ? ',' : '.';
        std::string out = (fmt == "vtt") ? "WEBVTT\n\n" : "";
        for (size_t i = 0; i < t.segments.size(); ++i) {
            const auto& s = t.segments[i];
            double end_t = std::max(s.end, s.start + 0.2);
            if (fmt == "srt") out += std::to_string(i + 1) + "\n";
            out += fmt_clock(s.start, mark) + " --> " + fmt_clock(end_t, mark) + "\n" + s.text + "\n\n";
        }
        return out;
    }
    // verbose_json
    json segs = json::array();
    for (size_t i = 0; i < t.segments.size(); ++i) {
        segs.push_back({
            {"id", i},
            {"start", round3(t.segments[i].start)},
            {"end", round3(t.segments[i].end)},
            {"text", t.segments[i].text}
        });
    }
    json chunks = json::array();
    for (const auto& c : t.chunks) {
        json cj = {
            {"start", round3(c.start)},
            {"end", round3(c.end)},
            {"finish_reason", c.finish_reason},
            {"language", c.language.empty() ? json(nullptr) : json(c.language)}
        };
        if (c.has_aligned) cj["aligned"] = c.aligned;
        chunks.push_back(std::move(cj));
    }
    json out = {
        {"task", "transcribe"},
        {"language", t.language.empty() ? json(nullptr) : json(t.language)},
        {"duration", round3(t.duration)},
        {"text", t.text},
        {"segments", std::move(segs)},
        {"finish_reason", t.finish_reason()},
        {"chunks", std::move(chunks)}
    };
    if (t.has_words) {
        json ws = json::array();
        for (const auto& w : t.words) {
            ws.push_back({{"word", w.text}, {"start", round3(w.start)}, {"end", round3(w.end)}});
        }
        out["words"] = std::move(ws);
    }
    return out.dump();
}

EngineRuntime::EngineRuntime(Config cfg) : cfg_(std::move(cfg)) {}

EngineRuntime::~EngineRuntime() { unload(); }

bool EngineRuntime::is_asr_loaded() const {
    return loaded_.load(std::memory_order_acquire);
}

bool EngineRuntime::is_aligner_loaded() const {
    return loaded_.load(std::memory_order_acquire);
}

void EngineRuntime::ensure_loaded_locked() {
    if (loaded_.load(std::memory_order_relaxed)) return;

    double deadline = now_s() + cfg_.load_timeout_s;
    std::string last_err;
    while (true) {
        try {
            // Check VRAM headroom (~5.1 GB needed for both models + shared arena + KV)
            size_t free_b = 0, total_b = 0;
            cudaError_t mem_e = cudaMemGetInfo(&free_b, &total_b);
            if (mem_e != cudaSuccess) throw std::runtime_error(std::string("cudaMemGetInfo: ") + cudaGetErrorString(mem_e));
            if (free_b < size_t(4900) * 1024 * 1024) {
                throw std::runtime_error("insufficient free VRAM (" + std::to_string(free_b / (1024 * 1024)) + " MiB free)");
            }

            double t_load0 = now_s();
            QASR_CHECK_CUBLAS(cublasCreate(&cublas_));
            QASR_CHECK_CUDA(cudaStreamCreate(&stream_));
            arena_.alloc(cfg_.arena_bytes);
            asr_.load(cfg_.asr_llm_gguf, cfg_.asr_mmproj_gguf, PrecisionMode::W8A8,
                      cublas_, stream_, arena_, cfg_.max_batch, cfg_.max_seq_len);
            double t_asr = now_s();
            aligner_.load(cfg_.aligner_llm_gguf, cfg_.aligner_mmproj_gguf, cublas_, stream_, arena_);
            double t_end = now_s();
            fprintf(stdout, "[qasr] models loaded in %.2fs (asr=%.2fs, aligner=%.2fs)\n",
                    t_end - t_load0, t_asr - t_load0, t_end - t_asr);
            fflush(stdout);
            loaded_.store(true, std::memory_order_release);
            return;
        } catch (const std::exception& ex) {
            last_err = ex.what();
            aligner_.unload();
            asr_.unload();
            arena_.free();
            if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
            if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
            if (now_s() >= deadline) {
                throw std::runtime_error("models unavailable: " + last_err);
            }
            std::this_thread::sleep_for(std::chrono::seconds(2));
        }
    }
}

void EngineRuntime::ensure_loaded() {
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();
}

void EngineRuntime::unload() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!loaded_.load(std::memory_order_relaxed) && !cublas_) return;
    loaded_.store(false, std::memory_order_release);
    aligner_.unload();
    asr_.unload();
    arena_.free();
    if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
    cudaDeviceReset();
}

Transcript EngineRuntime::transcribe_samples(
    const float* samples, int64_t n_samples, const PipelineOptions& opts,
    const std::function<void(double)>& on_progress
) {
    double t0 = now_s();
    std::lock_guard<std::mutex> lk(mu_);
    ensure_loaded_locked();

    std::vector<ChunkResult> chunks;
    TranscribeStats st;
    if (on_progress) on_progress(0.05);
    const double asr_hi = opts.words ? 0.58 : 0.98;
    asr_.transcribe(samples, n_samples, opts.context, opts.language, chunks, st,
                    on_progress ? std::function<void(double)>([&](double p) {
                        on_progress(0.05 + (asr_hi - 0.05) * p);
                    }) : nullptr);
    if (on_progress) on_progress(opts.words ? 0.60 : 0.98);

    std::vector<std::vector<Word>> words_per_chunk;
    std::vector<bool> aligned_per_chunk;
    double align_s = 0.0;
    if (opts.words && !chunks.empty()) {
        std::vector<Chunk> raw_chunks;
        std::vector<std::string> texts;
        raw_chunks.reserve(chunks.size());
        texts.reserve(chunks.size());
        for (const auto& c : chunks) {
            raw_chunks.push_back({c.start, c.end, c.lead});
            texts.push_back(c.text);
        }
        aligner_.align_batch(samples, raw_chunks, texts, words_per_chunk, aligned_per_chunk, align_s,
                             on_progress ? std::function<void(double)>([&](double p) {
                                 on_progress(0.60 + 0.38 * p);
                             }) : nullptr);
        if (on_progress) on_progress(0.99);
    }

    Transcript tr = assemble_transcript(
        chunks, words_per_chunk, aligned_per_chunk, double(n_samples) / double(AUDIO_RATE), opts.words);
    tr.encode_s = st.encode_s;
    tr.prefill_s = st.prefill_s;
    tr.decode_s = st.decode_s;
    tr.align_s = align_s;
    tr.total_s = now_s() - t0;
    return tr;
}

Transcript EngineRuntime::transcribe_file(
    const std::string& audio_path, const PipelineOptions& opts, double max_audio_s,
    const std::function<void(double)>& on_progress
) {
    auto wav = decode_audio_ffmpeg(audio_path, max_audio_s);
    return transcribe_samples(wav.data(), int64_t(wav.size()), opts, on_progress);
}

} // namespace qasr
