// CPU-only regression test for compute_seam(): needs no model files, no GPU and no CUDA toolkit.
//   g++ -std=c++20 -Isrc tests/test_seam.cpp src/audio.cpp -o test_seam && ./test_seam
//
// Overlapped chunks share ~2 s of audio, so the end of the left text and the start of the right text
// spell the same words. The seam must drop that repetition and nothing else: a phrase that merely
// recurs nearby is not the seam (https://github.com/ricky9w/qwen3-asr-engine/issues/3).
#include "audio.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using namespace qasr;

namespace {

int g_failures = 0;

std::string join(const std::string& left, const std::string& right, bool overlapped = true) {
    auto s = compute_seam(left, right, overlapped);
    return left.substr(0, s.keep) + s.sep + right.substr(s.drop);
}

// Not assert(): Release builds define NDEBUG.
void check_join(const std::string& left, const std::string& right, const std::string& want, int line,
                bool overlapped = true) {
    std::string got = join(left, right, overlapped);
    if (got == want) return;
    fprintf(stderr, "  line %d\n    left:  \"%s\"\n    right: \"%s\"\n    got:   \"%s\"\n    want:  \"%s\"\n",
            line, left.c_str(), right.c_str(), got.c_str(), want.c_str());
    ++g_failures;
}
#define JOINS(left, right, want) check_join(left, right, want, __LINE__)
#define KEEPS_BOTH(left, right) check_join(left, right, std::string(left) + (right), __LINE__)

void test_true_overlap() {
    // CJK
    JOINS("今天我们来聊聊这个产品的价格", "这个产品的价格其实不高", "今天我们来聊聊这个产品的价格其实不高");
    JOINS("先看一下市场", "市场的情况", "先看一下市场的情况");
    JOINS("今日はいい天気ですね", "天気ですね、散歩に行きましょう", "今日はいい天気ですね、散歩に行きましょう");
    JOINS("오늘은 날씨가 좋네요", "날씨가 좋네요 산책하러 가요", "오늘은 날씨가 좋네요 산책하러 가요");
    // English: one shared word at the cut is enough
    JOINS("and that is why we moved to the new", "moved to the new office last year",
          "and that is why we moved to the new office last year");
    JOINS("we are going to Berlin", "Berlin next week", "we are going to Berlin next week");
    // Mixed
    JOINS("我们用 CUDA 重写了整个 decoder 的部分", "整个 decoder 的部分，速度快了五倍",
          "我们用 CUDA 重写了整个 decoder 的部分，速度快了五倍");
    JOINS("这个模型叫 Qwen3", "模型叫 Qwen3 ASR", "这个模型叫 Qwen3 ASR");
    // The whole right text is overlap
    JOINS("今天就讲到这里谢谢大家", "谢谢大家", "今天就讲到这里谢谢大家");
    // Longer than the matching budget
    JOINS("一二三四五六七八九十甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未", "五六七八九十甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉",
          "一二三四五六七八九十甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉");
}

void test_punctuation_and_case() {
    JOINS("我们来看这个产品的价格。", "这个产品，的价格，其实不高", "我们来看这个产品的价格，其实不高");
    JOINS("Then we looked at the GPU Kernels.", "the gpu kernels, and found a bug.",
          "Then we looked at the GPU Kernels, and found a bug.");
    JOINS("我们用的是 Cuda 和 GGUF。", "cuda 和 gguf 格式", "我们用的是 Cuda 和 GGUF 格式");
}

// Each cut falls mid-word, and the two passes over the overlap may disagree inside it too.
void test_boundary_drift() {
    // Left's last word, right's first word, both
    JOINS("我们来看这个产品的价个", "这个产品的价格其实不高", "我们来看这个产品的价格其实不高");
    JOINS("我们来看这个产品的价格", "着个产品的价格其实不高", "我们来看这个产品的价格其实不高");
    JOINS("我们来看这个产品的价个", "着个产品的价格其实不高", "我们来看这个产品的价格其实不高");
    JOINS("we should use the compute unif", "the compute unified memory", "we should use the compute unified memory");
    JOINS("大家都知道考虑", "要考虑清楚", "大家都知道考虑清楚");
    JOINS("比较一下产品加", "产品价格", "比较一下产品价格");
    // Left stops a few characters after the last agreement
    JOINS("今天来讨论一下这个产品的加个是", "讨论一下这个产品的价格是多少", "今天来讨论一下这个产品的价格是多少");
    // An error in the middle splits the match into runs too short to stand alone
    JOINS("今天来说一下他的产品和她的价格", "说一下她的产品和他的价格吧", "今天来说一下他的产品和他的价格吧");
    // A word only one side heard
    JOINS("我们把这个嗯产品做好", "把这个产品做好以后", "我们把这个嗯产品做好以后");
}

// The bug: a short phrase recurring within ~60 characters deleted everything between.
void test_recurring_phrase_is_not_the_seam() {
    // Recurs far back in left, at the start of right
    KEEPS_BOTH("我们先看一下市场的情况，去年整体增长了百分之二十，其中海外部分贡献最大，然后是曲道", "我们后面再讲");
    // At the end of left, deep in right
    KEEPS_BOTH("今天的主题是产品", "首先感谢各位来到现场，在正式开始之前先介绍一下产品");
    // Interior on both sides
    KEEPS_BOTH("我们先看一下市场的情况，去年整体增长了百分之二十，其中海外部分贡献最大，然后是曲道",
               "渠到的调整，这一块我们后面再讲");
    KEEPS_BOTH("这个广告就是投给年轻人看的内容", "效果好不好就是另外一回事了");
    // Only a few characters from the cut, but the cut would still delete more than it matches
    KEEPS_BOTH("我觉得可以试试看", "价格方面可以谈");
    // English, one word: used to be enough anywhere
    JOINS("Now the budget for next year is flat but hiring stays open", "at least in the Berlin office",
          "Now the budget for next year is flat but hiring stays open at least in the Berlin office");
    JOINS("the model is good and the data is clean", "so we ship it and go home",
          "the model is good and the data is clean so we ship it and go home");
    // Longer phrases recur too
    KEEPS_BOTH("这个产品的价格不高，但是质量非常好，用户的评价也不错", "所以综合来看我认为这个产品的前景很好");
    // One shared character is no evidence
    KEEPS_BOTH("这是我的", "的确如此");
}

void test_true_seam_beats_recurrence() {
    // The same two characters at the seam and further back
    JOINS("我们先看市场，然后再告诉我们", "我们怎么做", "我们先看市场，然后再告诉我们怎么做");
    // A longer phrase recurs than the overlap itself: longest-match-wins picked the wrong one
    JOINS("这个产品的价格不高，关键是质量", "质量，这个产品的价格以后再说", "这个产品的价格不高，关键是质量，这个产品的价格以后再说");
    JOINS("I want to go", "go to the store", "I want to go to the store");
    // Repetition inside the overlap
    JOINS("好的对对对", "对对对对我觉得", "好的对对对对我觉得");
    JOINS("说我们", "我们说我们要", "说我们说我们要");
    JOINS("很好很好", "很好很好，谢谢", "很好很好，谢谢");
}

// Letters outside ASCII and CJK used to be invisible, so any shared digit or name joined across them.
void test_other_scripts() {
    JOINS("В 2024 году компания открыла новый офис в столице", "и 2024 человека пришли на работу",
          "В 2024 году компания открыла новый офис в столицеи 2024 человека пришли на работу");
    JOINS("мы открыли новый офис", "новый офис в столице", "мы открыли новый офис в столице");
    JOINS("nous avons passé l'été", "passé l'été à Paris", "nous avons passé l'été à Paris");
    JOINS("हम आज दिल्ली में।", "दिल्ली में मिलेंगे।", "हम आज दिल्ली में मिलेंगे।");
    // Thai has no spaces: a whole phrase is one word, and must not count as one cut-off fragment
    KEEPS_BOTH("GPU วันนี้เราจะมาพูดถึงเรื่องราคาของสินค้าใหม่", "GPU มีราคาแพง");
}

void test_not_overlapped() {
    check_join("今天讲产品设计", "产品设计很重要", "今天讲产品设计产品设计很重要", __LINE__, false);
    check_join("we moved to Berlin", "Berlin is great", "we moved to Berlin Berlin is great", __LINE__, false);
    check_join("It works.", "Then we ship", "It works. Then we ship", __LINE__, false);
    check_join("你好。", "Hello", "你好。Hello", __LINE__, false);
}

void test_empty() {
    for (bool overlapped : {false, true}) {
        check_join("", "", "", __LINE__, overlapped);
        check_join("", "你好", "你好", __LINE__, overlapped);
        check_join("你好", "", "你好", __LINE__, overlapped);
        check_join("你好", "。，！", "你好。，！", __LINE__, overlapped);
    }
}

struct Rng {
    uint32_t state = 1;
    uint32_t operator()(uint32_t n) {
        state = state * 1664525u + 1013904223u;
        return (state >> 16) % n;
    }
};

std::string concat(const std::vector<std::string>& v, size_t from, size_t to) {
    std::string s;
    for (size_t i = from; i < to; ++i) s += v[i];
    return s;
}

// Speech that never repeats a character, cut anywhere with an exact overlap, is restored exactly.
void test_exact_overlap_is_restored() {
    Rng rnd;
    for (int round = 0; round < 5000 && g_failures == 0; ++round) {
        std::vector<std::string> speech;
        for (uint32_t k = 0; k < 80; ++k) {
            uint32_t cp = 0x4E00 + k * 64 + rnd(64);
            speech.push_back({char(0xE0 | (cp >> 12)), char(0x80 | ((cp >> 6) & 0x3F)), char(0x80 | (cp & 0x3F))});
        }
        size_t overlap = 2 + rnd(23), cut = overlap + rnd(uint32_t(81 - overlap));
        JOINS(concat(speech, 0, cut), concat(speech, cut - overlap, 80), concat(speech, 0, 80));
    }
}

// Arbitrary text over a tiny vocabulary, where everything recurs: whatever compute_seam decides, it cuts
// between characters, and removes no more than the overlap could hold.
void test_deletion_is_bounded() {
    const std::vector<std::string> vocab = {"我们", "产品", "的", "就是", ",", "GPU ", "ok ", "é", "😀", "3", " "};
    Rng rnd;
    for (int round = 0; round < 20000 && g_failures == 0; ++round) {
        std::string text[2];
        for (auto& t : text) for (uint32_t k = rnd(120); k > 0; --k) t += vocab[rnd(uint32_t(vocab.size()))];
        auto s = compute_seam(text[0], text[1], true);
        auto at_char = [](const std::string& t, size_t p) {
            return p == t.size() || (p < t.size() && (uint8_t(t[p]) & 0xC0) != 0x80);
        };
        auto cjk = [](const std::string& t) { // no other 3-byte characters in vocab
            return std::count_if(t.begin(), t.end(), [](char c) { return (uint8_t(c) & 0xF0) == 0xE0; });
        };
        bool ok = at_char(text[0], s.keep) && at_char(text[1], s.drop);
        ok = ok && cjk(text[0].substr(s.keep)) <= 24 && cjk(text[1].substr(0, s.drop)) <= 24;
        if (!ok) {
            fprintf(stderr, "  keep=%zu drop=%zu\n    left:  \"%s\"\n    right: \"%s\"\n", s.keep, s.drop,
                    text[0].c_str(), text[1].c_str());
            ++g_failures;
        }
    }
}

} // namespace

int main() {
    const std::vector<std::pair<const char*, void (*)()>> tests = {
        {"true_overlap", test_true_overlap},
        {"punctuation_and_case", test_punctuation_and_case},
        {"boundary_drift", test_boundary_drift},
        {"recurring_phrase_is_not_the_seam", test_recurring_phrase_is_not_the_seam},
        {"true_seam_beats_recurrence", test_true_seam_beats_recurrence},
        {"other_scripts", test_other_scripts},
        {"not_overlapped", test_not_overlapped},
        {"empty", test_empty},
        {"exact_overlap_is_restored", test_exact_overlap_is_restored},
        {"deletion_is_bounded", test_deletion_is_bounded},
    };
    int failed = 0;
    for (const auto& [name, fn] : tests) {
        g_failures = 0;
        fn();
        printf("[%s] %s\n", g_failures ? "FAIL" : "PASS", name);
        if (g_failures) ++failed;
    }
    return failed ? 1 : 0;
}
