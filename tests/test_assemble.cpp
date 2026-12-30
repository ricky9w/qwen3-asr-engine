// CPU-only regression test for assemble_transcript(): needs no model files and no GPU.
//
// Each chunk's text is located by a byte offset recorded when the chunk is appended. A later seam
// may cut the text back past offsets recorded earlier; segments and the majority language must
// follow the cut (https://github.com/ricky9w/qwen3-asr-engine/issues/2).
#include "pipeline.h"

#include "json.hpp"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <utility>
#include <vector>

using namespace qasr;
using json = nlohmann::json;

namespace {

int g_failures = 0;

// Not assert(): Release builds define NDEBUG.
#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "  %s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

void check_eq(const std::string& got, const std::string& want, const char* what, int line) {
    if (got == want) return;
    fprintf(stderr, "  %s:%d: %s\n    got:  \"%s\"\n    want: \"%s\"\n", __FILE__, line, what, got.c_str(), want.c_str());
    ++g_failures;
}
#define CHECK_EQ(got, want) check_eq((got), (want), #got, __LINE__)

// Chunk i covers [10i, 10i + 10] s, so a segment's start identifies the chunk it came from.
ChunkResult chunk(int i, const std::string& text, const std::string& lang = "Chinese", bool overlapped = true) {
    ChunkResult c;
    c.start = int64_t(i) * 10 * AUDIO_RATE;
    c.end = c.start + 10 * AUDIO_RATE;
    c.lead = (overlapped && i > 0) ? 2 * AUDIO_RATE : 0;
    c.text = text;
    c.language = lang;
    c.finish_reason = "eos";
    return c;
}

std::string strip_spaces(const std::string& s) {
    std::string r;
    for (char c : s) if (c != ' ') r.push_back(c);
    return r;
}

// Holds for every transcript whose segments come from chunks: verbose_json serializes under nlohmann's
// strict UTF-8 handler, and the segments cover the text exactly once, in order.
void check_chunk_segments(const Transcript& tr) {
    json out = json::parse(render_transcript(tr, "verbose_json"));
    CHECK_EQ(out["text"].get<std::string>(), tr.text);
    CHECK(out["segments"].size() == tr.segments.size());
    std::string joined;
    for (const auto& s : out["segments"]) joined += s["text"].get<std::string>();
    CHECK_EQ(strip_spaces(joined), strip_spaces(tr.text));
}

void check_segments(const Transcript& tr, const std::vector<std::pair<int, std::string>>& want) {
    CHECK(tr.segments.size() == want.size());
    for (size_t i = 0; i < tr.segments.size() && i < want.size(); ++i) {
        CHECK(tr.segments[i].start == want[i].first * 10.0);
        CHECK_EQ(tr.segments[i].text, want[i].second);
    }
}

// Chunk 2 repeats the end of chunk 0, so its seam erases chunk 1 and the full stop before it.
const std::string LONG = "今天我们聊聊产品设计.";
const std::string LONG_KEPT = "今天我们聊聊产品设计";

// Guards the fixtures: if seam matching changes so that they no longer roll back, fail here
// rather than let the tests below pass without exercising anything.
void check_rolls_back(const std::string& left, const std::string& right, size_t recorded_start) {
    CHECK(compute_seam(left, right, true).keep < recorded_start);
}

void test_no_rollback() {
    auto tr = assemble_transcript({chunk(0, "第一段。"), chunk(1, "第二句", "Chinese", false)}, {}, {}, 20.0, false);
    CHECK_EQ(tr.text, "第一段。第二句");
    check_segments(tr, {{0, "第一段。"}, {1, "第二句"}});
    check_chunk_segments(tr);
}

// The stale offset lands inside "我": type_error.316 before the fix.
void test_rollback_splits_cjk_char() {
    check_rolls_back(LONG + "嗯", "聊聊产品设计我们继续往下看", LONG.size());
    auto tr = assemble_transcript(
        {chunk(0, LONG), chunk(1, "嗯"), chunk(2, "聊聊产品设计我们继续往下看")}, {}, {}, 30.0, false);
    CHECK_EQ(tr.text, LONG_KEPT + "我们继续往下看");
    check_segments(tr, {{0, LONG_KEPT}, {2, "我们继续往下看"}});
    check_chunk_segments(tr);
    CHECK(tr.chunks.size() == 3); // the erased chunk is still reported
}

// The stale offset lies past the end of the final text: std::out_of_range before the fix.
void test_rollback_leaves_text_shorter_than_offset() {
    check_rolls_back(LONG + "嗯", "聊聊产品设计", LONG.size());
    auto tr = assemble_transcript(
        {chunk(0, LONG), chunk(1, "嗯"), chunk(2, "聊聊产品设计")}, {}, {}, 30.0, false);
    CHECK_EQ(tr.text, LONG_KEPT);
    check_segments(tr, {{0, LONG_KEPT}});
    check_chunk_segments(tr);
}

void test_rollback_past_several_chunks() {
    check_rolls_back(LONG + "嗯啊", "聊聊产品设计我们继续往下看", LONG.size());
    auto tr = assemble_transcript(
        {chunk(0, LONG), chunk(1, "嗯"), chunk(2, "啊"), chunk(3, "聊聊产品设计我们继续往下看"),
         chunk(4, "最后一段", "Chinese", false)}, {}, {}, 50.0, false);
    CHECK_EQ(tr.text, LONG_KEPT + "我们继续往下看最后一段");
    check_segments(tr, {{0, LONG_KEPT}, {3, "我们继续往下看"}, {4, "最后一段"}});
    check_chunk_segments(tr);
}

// A cut inside the preceding chunk leaves every recorded offset where it was.
void test_rollback_within_previous_chunk() {
    auto tr = assemble_transcript(
        {chunk(0, "第一段。"), chunk(1, "然后介绍一下新的功能.", "Chinese", false), chunk(2, "一下新的功能我们继续")},
        {}, {}, 30.0, false);
    CHECK_EQ(tr.text, "第一段。然后介绍一下新的功能我们继续");
    check_segments(tr, {{0, "第一段。"}, {1, "然后介绍一下新的功能"}, {2, "我们继续"}});
    check_chunk_segments(tr);
}

// The erased chunk's length underflowed to ~2^64 and won the vote before the fix.
void test_language_ignores_erased_chunk() {
    auto tr = assemble_transcript(
        {chunk(0, LONG), chunk(1, "Uh", "English"), chunk(2, "聊聊产品设计我们继续往下看")}, {}, {}, 30.0, false);
    CHECK_EQ(tr.language, "Chinese");
    check_chunk_segments(tr);
    CHECK_EQ(json::parse(render_transcript(tr, "verbose_json"))["language"].get<std::string>(), "Chinese");
}

std::vector<Word> words_of(const std::string& text) {
    std::vector<Word> out;
    double t = 0.0;
    for (const auto& u : split_units(text)) {
        out.push_back({u.text, t, t + 0.1, u.start, u.end});
        t += 0.1;
    }
    return out;
}

// With words requested, one chunk the aligner skipped sends segments through the same chunk offsets.
void test_words() {
    std::vector<ChunkResult> chunks = {chunk(0, LONG), chunk(1, "嗯"), chunk(2, "聊聊产品设计我们继续往下看")};
    std::vector<std::vector<Word>> words;
    for (const auto& c : chunks) words.push_back(words_of(c.text));

    auto aligned = assemble_transcript(chunks, words, {true, true, true}, 30.0, true);
    CHECK_EQ(aligned.text, LONG_KEPT + "我们继续往下看");
    CHECK(aligned.words.size() == split_units(aligned.text).size());
    for (const auto& w : aligned.words) {
        CHECK_EQ(aligned.text.substr(w.span_start, w.span_end - w.span_start), w.text);
    }
    check_chunk_segments(aligned);

    words[1].clear();
    auto partial = assemble_transcript(chunks, words, {true, false, true}, 30.0, true);
    check_segments(partial, {{0, LONG_KEPT}, {2, "我们继续往下看"}});
    check_chunk_segments(partial);
}

// Many short chunks over a tiny vocabulary: seams match, and roll back, all the time.
void test_random_sequences() {
    const std::vector<std::string> vocab = {"我们", "产品", "设计", "嗯", "é", "😀", "。", ".", " ", "GPU ", "ok ", "3"};
    uint32_t state = 1;
    auto next = [&](uint32_t n) {
        state = state * 1664525u + 1013904223u;
        return (state >> 16) % n;
    };
    for (int round = 0; round < 5000 && g_failures == 0; ++round) {
        std::vector<ChunkResult> chunks;
        const int n = 1 + int(next(8));
        for (int i = 0; i < n; ++i) {
            std::string text;
            for (uint32_t k = next(8); k > 0; --k) text += vocab[next(uint32_t(vocab.size()))];
            chunks.push_back(chunk(i, text, next(2) ? "Chinese" : "English", next(4) != 0));
        }
        check_chunk_segments(assemble_transcript(chunks, {}, {}, n * 10.0, false));
    }
}

} // namespace

int main() {
    const std::vector<std::pair<const char*, void (*)()>> tests = {
        {"no_rollback", test_no_rollback},
        {"rollback_splits_cjk_char", test_rollback_splits_cjk_char},
        {"rollback_leaves_text_shorter_than_offset", test_rollback_leaves_text_shorter_than_offset},
        {"rollback_past_several_chunks", test_rollback_past_several_chunks},
        {"rollback_within_previous_chunk", test_rollback_within_previous_chunk},
        {"language_ignores_erased_chunk", test_language_ignores_erased_chunk},
        {"words", test_words},
        {"random_sequences", test_random_sequences},
    };
    int failed = 0;
    for (const auto& [name, fn] : tests) {
        g_failures = 0;
        try {
            fn();
        } catch (const std::exception& ex) {
            fprintf(stderr, "  threw: %s\n", ex.what());
            ++g_failures;
        }
        printf("[%s] %s\n", g_failures ? "FAIL" : "PASS", name);
        if (g_failures) ++failed;
    }
    return failed ? 1 : 0;
}
