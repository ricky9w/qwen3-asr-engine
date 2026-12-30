#include "audio.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace qasr {

namespace {

constexpr int FRAME = AUDIO_RATE / 50; // 320 samples = 20 ms
constexpr int SMOOTH_FRAMES = 15;      // 300 ms
constexpr int PAUSE_FRAMES = 10;       // 200 ms
constexpr float QUIET_BELOW_SPEECH_DB = 15.0f;
constexpr float SILENT_BELOW_SPEECH_DB = 35.0f;
constexpr float FLOOR_DB = -60.0f;
constexpr int64_t PAD = AUDIO_RATE / 5; // 200 ms
constexpr double MIN_TAIL_S = 2.0;

std::vector<float> convolve_box(const std::vector<float>& x, int win) {
    const int n = int(x.size());
    std::vector<float> out(n, 0.0f);
    if (n == 0) return out;
    int half = win / 2;
    std::vector<double> ps(n + 1, 0.0);
    for (int i = 0; i < n; ++i) ps[i + 1] = ps[i] + x[i];
    for (int i = 0; i < n; ++i) {
        int lo = std::max(0, i - half);
        int hi = std::min(n, i - half + win);
        out[i] = float((ps[hi] - ps[lo]) / double(win));
    }
    return out;
}

std::pair<int, bool> find_cut(const std::vector<float>& db, const std::vector<float>& smooth,
                              int low, int high, float quiet) {
    int at = high - 1;
    const int n = int(db.size());
    while (at >= low) {
        if (db[at] > quiet) { --at; continue; }
        int first = at, last = at;
        while (first > 0 && db[first - 1] <= quiet) --first;
        while (last + 1 < n && db[last + 1] <= quiet) ++last;
        int middle = (first + last) / 2;
        if (last - first + 1 >= PAUSE_FRAMES && low <= middle && middle < high) {
            return {middle, true};
        }
        at = first - 1;
    }
    int half = (low + high) / 2;
    int best = half;
    for (int i = half + 1; i < high; ++i) {
        if (smooth[i] < smooth[best]) best = i;
    }
    return {best, false};
}

bool is_audible(const std::vector<float>& db, const Chunk& c, float thresh) {
    int a = int(c.start / FRAME);
    int b = std::max(a + 1, int(c.end / FRAME));
    b = std::min(b, int(db.size()));
    for (int i = a; i < b; ++i) {
        if (db[i] > thresh) return true;
    }
    return false;
}

uint32_t utf8_next_cp(const std::string& s, size_t& pos) {
    uint8_t c0 = uint8_t(s[pos]);
    if (c0 < 0x80) { ++pos; return c0; }
    if ((c0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        uint32_t cp = ((c0 & 0x1F) << 6) | (uint8_t(s[pos + 1]) & 0x3F); pos += 2; return cp;
    }
    if ((c0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        uint32_t cp = ((c0 & 0x0F) << 12) | ((uint8_t(s[pos + 1]) & 0x3F) << 6) | (uint8_t(s[pos + 2]) & 0x3F);
        pos += 3; return cp;
    }
    if ((c0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        uint32_t cp = ((c0 & 0x07) << 18) | ((uint8_t(s[pos + 1]) & 0x3F) << 12) |
                      ((uint8_t(s[pos + 2]) & 0x3F) << 6) | (uint8_t(s[pos + 3]) & 0x3F);
        pos += 4; return cp;
    }
    ++pos; return c0;
}

bool is_cjk_cp(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) ||
           (c >= 0x20000 && c <= 0x2CEAF) || (c >= 0xF900 && c <= 0xFAFF) ||
           (c >= 0x3040 && c <= 0x30FF) || (c >= 0xAC00 && c <= 0xD7AF);
}

bool is_alnum_cp(uint32_t c) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '\'') return true;
    // Accented Latin, Greek, Cyrillic, Arabic, Hindi, Thai...: compute_seam must see these letters to
    // know how much text a cut would delete. Excluded: Arabic and Devanagari punctuation.
    if (c >= 0xC0 && c < 0x2000) {
        return c != 0xD7 && c != 0xF7 && c != 0x60C && c != 0x61B && c != 0x61F && c != 0x6D4 &&
               c != 0x964 && c != 0x965;
    }
    return is_cjk_cp(c);
}

// `end` is the byte offset just past the unit. `weight` approximates speaking time: 1 per CJK
// character, 2 per word, more for words of 12+ letters (Thai writes whole phrases without spaces).
struct SeamUnit { std::string lower; size_t end; int weight; };

std::vector<SeamUnit> split_seam_units(const std::string& s) {
    std::vector<SeamUnit> out;
    size_t pos = 0;
    size_t word_start = std::string::npos;
    std::string word_low;
    int word_len = 0;
    while (pos < s.size()) {
        size_t cur = pos;
        uint32_t cp = utf8_next_cp(s, pos);
        bool kept = is_alnum_cp(cp);
        bool cjk = is_cjk_cp(cp);
        if (kept && !cjk) {
            if (word_start == std::string::npos) { word_start = cur; word_low.clear(); word_len = 0; }
            ++word_len;
            if (cp < 128) word_low.push_back(char(std::tolower(int(cp))));
            else word_low.append(s, cur, pos - cur);
            continue;
        }
        if (word_start != std::string::npos) {
            out.push_back({word_low, cur, std::max(2, word_len / 4)});
            word_start = std::string::npos;
        }
        if (kept) out.push_back({s.substr(cur, pos - cur), pos, 1});
    }
    if (word_start != std::string::npos) out.push_back({word_low, s.size(), std::max(2, word_len / 4)});
    return out;
}

// Seam scoring, in quarters of a CJK character. See find_seam().
constexpr int SEAM_UNIT = 4;     // per unit of weight: gained when matched, lost when not
constexpr int SEAM_FRAGMENT = 1; // lost instead for the unit each chunk was cut in the middle of
constexpr int SEAM_MIN_SCORE = 2 * SEAM_UNIT - 2 * SEAM_FRAGMENT; // two CJK characters or one word
// The most that fits in the 2 s overlap: 12 CJK characters or 6 words per second. Longer overlaps
// still match, on the part inside the budget.
constexpr int SEAM_MAX_WEIGHT = 24;

// `a` is the end of the left text and `b` the start of the right one. Overlapped chunks heard the
// same audio there, so some suffix of `a` and some prefix of `b` spell the same speech, give or take
// recognition errors. Find the best such alignment, charging for every unit it leaves unmatched: that
// is text the seam would delete, so a match pays only for a cut smaller than itself, and a phrase
// that merely recurs further away loses. On success, i and j are the units to join after: the end of
// the longest matched run.
bool find_seam(const std::vector<SeamUnit>& a, const std::vector<SeamUnit>& b, size_t& i, size_t& j) {
    const size_t n = a.size(), m = b.size();
    if (n == 0 || m == 0) return false;
    // The cut usually falls inside a word, so the last left unit and first right unit are often wrong.
    auto cost = [](const SeamUnit& u, bool at_cut) {
        return at_cut ? SEAM_FRAGMENT + SEAM_UNIT * std::max(0, u.weight - 2) : SEAM_UNIT * u.weight;
    };
    auto cost_a = [&](size_t x) { return cost(a[x - 1], x == n); };
    auto cost_b = [&](size_t y) { return cost(b[y - 1], y == 1); };
    auto pair = [&](size_t x, size_t y) {
        if (a[x - 1].lower == b[y - 1].lower) return SEAM_UNIT * a[x - 1].weight;
        return -std::max(cost_a(x), cost_b(y));
    };

    // score[x][y]: best alignment of some suffix of a[0, x) with all of b[0, y)
    std::vector<std::vector<int>> score(n + 1, std::vector<int>(m + 1, 0));
    for (size_t y = 1; y <= m; ++y) score[0][y] = score[0][y - 1] - cost_b(y);
    for (size_t x = 1; x <= n; ++x) {
        for (size_t y = 1; y <= m; ++y) {
            score[x][y] = std::max({score[x - 1][y - 1] + pair(x, y),
                                    score[x - 1][y] - cost_a(x), score[x][y - 1] - cost_b(y)});
        }
    }
    size_t x = n, y = 0;
    for (size_t k = 1; k <= m; ++k) if (score[n][k] > score[n][y]) y = k;
    if (score[n][y] < SEAM_MIN_SCORE) return false;

    int best = 0, run = 0;
    size_t run_x = 0, run_y = 0;
    while (x > 0 && y > 0) {
        if (score[x][y] == score[x - 1][y - 1] + pair(x, y)) {
            if (a[x - 1].lower == b[y - 1].lower) {
                if (run == 0) { run_x = x; run_y = y; }
                run += a[x - 1].weight;
                if (run >= best) { best = run; i = run_x; j = run_y; }
            } else {
                run = 0;
            }
            --x; --y;
        } else {
            run = 0;
            if (score[x][y] == score[x - 1][y] - cost_a(x)) --x; else --y;
        }
    }
    return best > 0;
}

std::string shell_escape(const std::string& s) {
    std::string r = "'";
    for (char c : s) {
        if (c == '\'') r += "'\\''";
        else r.push_back(c);
    }
    r.push_back('\'');
    return r;
}

} // namespace

std::vector<float> decode_audio_ffmpeg(const std::string& path, double max_s) {
    std::string cmd = "ffmpeg -v error -nostdin -i " + shell_escape(path) +
                      " -vn -ac 1 -ar 16000 -t " + std::to_string(max_s + 1.0) +
                      " -f s16le -";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) throw std::runtime_error("popen ffmpeg failed");

    std::vector<int16_t> pcm;
    pcm.reserve(size_t(AUDIO_RATE * 60));
    int16_t buf[16384];
    size_t n;
    while ((n = fread(buf, sizeof(int16_t), 16384, pipe)) > 0) {
        pcm.insert(pcm.end(), buf, buf + n);
    }
    int rc = pclose(pipe);
    if (rc != 0 || pcm.empty()) throw std::runtime_error("ffmpeg decode failed for: " + path);
    if (double(pcm.size()) > max_s * AUDIO_RATE) {
        throw std::runtime_error("audio longer than max duration");
    }
    std::vector<float> samples(pcm.size());
    constexpr float kScale = 1.0f / 32768.0f;
    for (size_t i = 0; i < pcm.size(); ++i) samples[i] = float(pcm[i]) * kScale;
    return samples;
}

std::vector<float> rms_levels_db(const float* samples, int64_t n_samples) {
    int64_t nf = n_samples / FRAME;
    std::vector<float> db(size_t(nf), FLOOR_DB);
    for (int64_t i = 0; i < nf; ++i) {
        double sum2 = 0.0;
        const float* f = samples + i * FRAME;
        for (int j = 0; j < FRAME; ++j) sum2 += double(f[j]) * double(f[j]);
        double rms = std::sqrt(sum2 / double(FRAME));
        db[size_t(i)] = float(20.0 * std::log10(std::max(rms, 1e-6)));
    }
    return db;
}

std::vector<Chunk> plan_chunks(const float* samples, int64_t n_samples,
                               double max_s, double min_s, double overlap_s) {
    auto db = rms_levels_db(samples, n_samples);
    if (db.empty()) return {};

    // 90th percentile speech level
    std::vector<float> sorted = db;
    size_t p90_idx = size_t(double(sorted.size() - 1) * 0.90);
    std::nth_element(sorted.begin(), sorted.begin() + long(p90_idx), sorted.end());
    float speech = sorted[p90_idx];
    float aud_thresh = std::max(speech - SILENT_BELOW_SPEECH_DB, FLOOR_DB);

    int64_t first_aud = -1, last_aud = -1;
    for (size_t i = 0; i < db.size(); ++i) {
        if (db[i] > aud_thresh) {
            if (first_aud < 0) first_aud = int64_t(i);
            last_aud = int64_t(i);
        }
    }
    if (first_aud < 0) return {};

    int64_t begin = std::max<int64_t>(0, first_aud * FRAME - PAD);
    int64_t end   = std::min<int64_t>(n_samples, (last_aud + 1) * FRAME + PAD);

    auto smooth = convolve_box(db, SMOOTH_FRAMES);
    float quiet = speech - QUIET_BELOW_SPEECH_DB;
    int64_t max_n = int64_t(max_s * AUDIO_RATE);
    int64_t min_n = int64_t(std::min(min_s, max_s * 0.5) * AUDIO_RATE);
    int64_t overlap = int64_t(overlap_s * AUDIO_RATE);
    int64_t min_tail = int64_t(MIN_TAIL_S * AUDIO_RATE);

    std::vector<Chunk> chunks;
    int64_t start = begin, lead = 0;
    while (end - start > max_n) {
        int low = int((start + min_n) / FRAME);
        int high = std::max(low + 1, int(std::min(start + max_n, end - min_tail) / FRAME));
        high = std::min(high, int(db.size()));
        auto [frame, paused] = find_cut(db, smooth, low, high, quiet);
        int64_t cut = int64_t(frame) * FRAME + FRAME / 2;
        chunks.push_back({start, cut, lead});
        lead = paused ? 0 : std::min(overlap, cut - start);
        start = cut - lead;
    }
    chunks.push_back({start, end, lead});

    std::vector<Chunk> out;
    for (const auto& c : chunks) {
        if (is_audible(db, c, aud_thresh)) out.push_back(c);
    }
    return out;
}

std::pair<Chunk, Chunk> split_half(const float* samples, int64_t n_samples, const Chunk& chunk) {
    int64_t len = std::max<int64_t>(0, std::min(chunk.end, n_samples) - chunk.start);
    auto db = convolve_box(rms_levels_db(samples + chunk.start, len), SMOOTH_FRAMES);
    int low = int(db.size()) / 4;
    int high = std::max(low + 1, int(db.size()) * 3 / 4);
    int best = low;
    for (int i = low + 1; i < high; ++i) {
        if (db[i] < db[best]) best = i;
    }
    int64_t cut = chunk.start + int64_t(best) * FRAME + FRAME / 2;
    return {{chunk.start, cut, chunk.lead}, {cut, chunk.end, 0}};
}

bool is_looping(const std::string& text) {
    if (text.size() < 40) return false;
    // Detect any substring of length 1..48 bytes repeated >= 8 times consecutively
    const size_t n = text.size();
    for (size_t period = 1; period <= 48 && period * 8 <= n; ++period) {
        size_t run = 1;
        for (size_t i = period; i + period <= n; ) {
            if (text.compare(i, period, text, i - period, period) == 0) {
                ++run;
                if (run >= 8) return true;
                i += period;
            } else {
                run = 1;
                ++i;
            }
        }
    }
    return false;
}

std::string parse_asr_output(const std::string& raw, std::string& out_lang, const std::string& forced_lang) {
    if (!forced_lang.empty()) {
        out_lang = forced_lang;
        size_t a = raw.find_first_not_of(" \t\r\n");
        size_t b = raw.find_last_not_of(" \t\r\n");
        return (a == std::string::npos) ? "" : raw.substr(a, b - a + 1);
    }
    const std::string tag = "<asr_text>";
    size_t pos = raw.find(tag);
    if (pos == std::string::npos) { out_lang.clear(); return ""; }
    std::string head = raw.substr(0, pos);
    std::string body = raw.substr(pos + tag.size());
    size_t lpos = head.find("language");
    if (lpos != std::string::npos) {
        std::string l = head.substr(lpos + 8);
        size_t a = l.find_first_not_of(" \t\r\n");
        size_t b = l.find_last_not_of(" \t\r\n");
        l = (a == std::string::npos) ? "" : l.substr(a, b - a + 1);
        out_lang = (l == "None") ? "" : l;
    } else {
        out_lang.clear();
    }
    size_t a = body.find_first_not_of(" \t\r\n");
    size_t b = body.find_last_not_of(" \t\r\n");
    return (a == std::string::npos) ? "" : body.substr(a, b - a + 1);
}

SeamResult compute_seam(const std::string& left, const std::string& right, bool overlapped) {
    size_t keep = left.size(), drop = 0;
    if (overlapped && !left.empty() && !right.empty()) {
        // `left` is the whole transcript so far; its last 256 bytes amply cover SEAM_MAX_WEIGHT.
        size_t l_off = left.size() > 256 ? left.size() - 256 : 0;
        while (l_off < left.size() && (uint8_t(left[l_off]) & 0xC0) == 0x80) ++l_off;

        auto a = split_seam_units(left.substr(l_off));
        auto b = split_seam_units(right);
        size_t a_begin = a.size(), b_end = 0;
        for (int w = 0; a_begin > 0 && (w += a[a_begin - 1].weight) <= SEAM_MAX_WEIGHT; ) --a_begin;
        for (int w = 0; b_end < b.size() && (w += b[b_end].weight) <= SEAM_MAX_WEIGHT; ) ++b_end;
        a.erase(a.begin(), a.begin() + long(a_begin));
        b.resize(b_end);

        size_t i = 0, j = 0;
        if (find_seam(a, b, i, j)) {
            keep = l_off + a[i - 1].end;
            drop = b[j - 1].end;
        }
    }
    std::string sep;
    if (keep > 0 && drop < right.size()) {
        unsigned char bc = unsigned(uint8_t(left[keep - 1]));
        unsigned char ac = unsigned(uint8_t(right[drop]));
        bool before_ok = (bc < 128) && (std::isalnum(bc) || std::string(",.!?;:").find(char(bc)) != std::string::npos);
        bool after_ok  = (ac < 128) && std::isalnum(ac);
        if (before_ok && after_ok) sep = " ";
    }
    return {keep, drop, sep};
}

} // namespace qasr
