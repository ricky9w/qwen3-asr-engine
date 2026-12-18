#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace qasr {

struct Unit {
    std::string text;
    size_t start = 0; // byte offset in source text
    size_t end = 0;
};

struct Word {
    std::string text;
    double start = 0.0;
    double end = 0.0;
    size_t span_start = 0;
    size_t span_end = 0;
};

struct SentenceSpan {
    size_t start = 0;
    size_t end = 0;
};

// Map ISO code or name (e.g. "zh", "Chinese", "en", "auto") -> model name or "" for auto.
// Throws std::invalid_argument on unsupported language.
std::string language_name(const std::string& value);

// Exact port of qasr/text.py:units() (CJK chars alone, other scripts by word).
std::vector<Unit> split_units(const std::string& text);

// O(n log n) binary-search LIS monotonic timestamp repair matching qasr/align.py:monotonic().
std::vector<int> repair_monotonic(const std::vector<int>& values);

// Exact port of qasr/text.py:sentences(text, max_chars=42) (UTF-8 character count!).
std::vector<SentenceSpan> split_sentences(const std::string& text, int max_chars = 42);

} // namespace qasr
