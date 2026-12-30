#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace qasr {

constexpr int AUDIO_RATE = 16000;

struct Chunk {
    int64_t start = 0; // sample index
    int64_t end   = 0;
    int64_t lead  = 0; // overlap samples repeated from end of previous chunk
};

// Decode any media file via ffmpeg to 16 kHz mono float32 in [-1, 1].
std::vector<float> decode_audio_ffmpeg(const std::string& path, double max_s = 21600.0);

// Exact C++ port of qasr/chunking.py
std::vector<float> rms_levels_db(const float* samples, int64_t n_samples);
std::vector<Chunk> plan_chunks(const float* samples, int64_t n_samples,
                               double max_s = 30.0, double min_s = 12.0, double overlap_s = 2.0);
std::pair<Chunk, Chunk> split_half(const float* samples, int64_t n_samples, const Chunk& chunk);

// Exact port of qasr/text.py repetition detector & seam joiner
bool is_looping(const std::string& text);
std::string parse_asr_output(const std::string& raw, std::string& out_lang, const std::string& forced_lang = "");

// The joined text is left[0, keep) + sep + right[drop, end).
struct SeamResult {
    size_t keep = 0;
    size_t drop = 0;
    std::string sep;
};
// `overlapped`: right's audio starts with the last ~2 s of left's (Chunk::lead > 0), so the shared words
// appear in both. They are dropped from one side only where the end of left and the start of right agree
// on more than the cut would delete; otherwise nothing is deleted and up to 2 s of words stay repeated.
SeamResult compute_seam(const std::string& left, const std::string& right, bool overlapped);

} // namespace qasr
