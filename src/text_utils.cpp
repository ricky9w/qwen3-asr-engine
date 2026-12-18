#include "text_utils.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <unordered_map>

namespace qasr {

namespace {

uint32_t utf8_next(const std::string& s, size_t& pos) {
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

bool is_cjk(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) ||
           (c >= 0x20000 && c <= 0x2CEAF) || (c >= 0xF900 && c <= 0xFAFF) ||
           (c >= 0x3040 && c <= 0x30FF) || (c >= 0xAC00 && c <= 0xD7AF);
}

// Unicode category L or N (or apostrophe) for aligner unit splitting
bool is_kept(uint32_t c) {
    if (c == '\'' || (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
    if (is_cjk(c)) return true;
    if (c >= 0x00C0 && c <= 0x02AF && c != 0x00D7 && c != 0x00F7) return true;
    if (c >= 0x0370 && c <= 0x052F) return true;
    if (c >= 0x0590 && c <= 0x06FF) return true;
    if (c >= 0x0900 && c <= 0x0EFF) return true;
    if (c >= 0x1100 && c <= 0x11FF) return true;
    if (c >= 0x1E00 && c <= 0x1FFF) return true;
    if (c >= 0x3100 && c <= 0x318F) return true;
    if (c >= 0x30000 && c <= 0x3134F) return true;
    return false;
}

bool is_sentence_end(uint32_t c) {
    return c == 0x3002 || c == 0xFF01 || c == 0xFF1F || c == '!' || c == '?' || c == 0x2026; // 。！？!?…
}

bool is_clause_end(uint32_t c) {
    return c == 0xFF0C || c == ',' || c == 0xFF1B || c == ';' || c == 0x3001 || c == 0xFF1A || c == ':'; // ，,；;、：:
}

bool is_trailing_punct(uint32_t c) {
    return is_sentence_end(c) || is_clause_end(c) || c == '.' || c == 0x201D || c == 0x2019 ||
           c == '"' || c == '\'' || c == ')' || c == 0xFF09 || c == 0x300D || c == 0x300F; // .”’"')）」』
}

bool is_ws(uint32_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 0x3000 || c == 0x00A0;
}

} // namespace

std::string language_name(const std::string& value) {
    static const std::unordered_map<std::string, std::string> kIso = {
        {"zh","Chinese"},{"en","English"},{"yue","Cantonese"},{"ar","Arabic"},{"de","German"},
        {"fr","French"},{"es","Spanish"},{"pt","Portuguese"},{"id","Indonesian"},{"it","Italian"},
        {"ko","Korean"},{"ru","Russian"},{"th","Thai"},{"vi","Vietnamese"},{"ja","Japanese"},
        {"tr","Turkish"},{"hi","Hindi"},{"ms","Malay"},{"nl","Dutch"},{"sv","Swedish"},
        {"da","Danish"},{"fi","Finnish"},{"pl","Polish"},{"cs","Czech"},{"fil","Filipino"},
        {"fa","Persian"},{"el","Greek"},{"hu","Hungarian"},{"mk","Macedonian"},{"ro","Romanian"}
    };
    std::string k;
    size_t a = value.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = value.find_last_not_of(" \t\r\n");
    for (size_t i = a; i <= b; ++i) k.push_back(char(std::tolower(uint8_t(value[i]))));
    if (k.empty() || k == "auto") return "";
    if (auto it = kIso.find(k); it != kIso.end()) return it->second;
    for (const auto& [code, name] : kIso) {
        std::string nl; nl.reserve(name.size());
        for (char c : name) nl.push_back(char(std::tolower(uint8_t(c))));
        if (k == nl) return name;
    }
    size_t dash = k.find('-');
    if (dash != std::string::npos) {
        if (auto it = kIso.find(k.substr(0, dash)); it != kIso.end()) return it->second;
    }
    throw std::invalid_argument("unsupported language: " + value);
}

std::vector<Unit> split_units(const std::string& text) {
    std::vector<Unit> out;
    size_t pos = 0;
    size_t word_start = std::string::npos;
    while (pos < text.size()) {
        size_t cur = pos;
        uint32_t cp = utf8_next(text, pos);
        bool kept = is_kept(cp);
        bool cjk = is_cjk(cp);
        if (kept && !cjk) {
            if (word_start == std::string::npos) word_start = cur;
            continue;
        }
        if (word_start != std::string::npos) {
            out.push_back({text.substr(word_start, cur - word_start), word_start, cur});
            word_start = std::string::npos;
        }
        if (kept) out.push_back({text.substr(cur, pos - cur), cur, pos});
    }
    if (word_start != std::string::npos) {
        out.push_back({text.substr(word_start), word_start, text.size()});
    }
    return out;
}

std::vector<int> repair_monotonic(const std::vector<int>& values) {
    const int n = int(values.size());
    if (n < 2) return values;

    // O(n log n) longest non-decreasing subsequence (upper_bound for non-decreasing!)
    std::vector<int> tails_val, tails_idx;
    std::vector<int> parent(n, -1);
    tails_val.reserve(n);
    tails_idx.reserve(n);
    for (int i = 0; i < n; ++i) {
        auto it = std::upper_bound(tails_val.begin(), tails_val.end(), values[i]);
        int k = int(it - tails_val.begin());
        if (k > 0) parent[i] = tails_idx[k - 1];
        if (it == tails_val.end()) {
            tails_val.push_back(values[i]);
            tails_idx.push_back(i);
        } else {
            *it = values[i];
            tails_idx[k] = i;
        }
    }

    std::vector<uint8_t> trusted(n, 0);
    int at = tails_idx.back();
    while (at != -1) {
        trusted[at] = 1;
        at = parent[at];
    }

    std::vector<double> out(n);
    for (int i = 0; i < n; ++i) out[i] = double(values[i]);

    int i = 0;
    while (i < n) {
        if (trusted[i]) { ++i; continue; }
        int j = i;
        while (j < n && !trusted[j]) ++j;
        bool has_l = (i > 0), has_r = (j < n);
        double left = has_l ? out[i - 1] : 0.0;
        double right = has_r ? out[j] : 0.0;
        for (int k = i; k < j; ++k) {
            if (!has_l) out[k] = right;
            else if (!has_r) out[k] = left;
            else if (j - i <= 2) out[k] = ((k - (i - 1)) <= (j - k)) ? left : right;
            else out[k] = left + (right - left) / double(j - i + 1) * double(k - i + 1);
        }
        i = j;
    }
    std::vector<int> res(n);
    for (int k = 0; k < n; ++k) res[k] = int(out[k]);
    return res;
}

std::vector<SentenceSpan> split_sentences(const std::string& text, int max_chars) {
    // Decode UTF-8 codepoints with byte offsets
    std::vector<uint32_t> cps;
    std::vector<size_t> offs;
    cps.reserve(text.size());
    offs.reserve(text.size() + 1);
    size_t p = 0;
    while (p < text.size()) {
        offs.push_back(p);
        cps.push_back(utf8_next(text, p));
    }
    offs.push_back(text.size());
    const int n = int(cps.size());

    std::vector<SentenceSpan> spans;
    int start = 0, last_clause = -1;
    for (int i = 0; i < n; ++i) {
        uint32_t ch = cps[i];
        bool ends = is_sentence_end(ch) || (ch == '.' && (i + 1 == n || is_ws(cps[i + 1])));
        if (is_clause_end(ch)) last_clause = i;
        if (ends || (i - start >= max_chars && last_clause >= start)) {
            int stop = ends ? i : last_clause;
            while (stop + 1 < n && is_trailing_punct(cps[stop + 1])) ++stop;
            int a = start;
            while (a <= stop && is_ws(cps[a])) ++a;
            if (a <= stop) spans.push_back({offs[a], offs[stop + 1]});
            start = stop + 1;
            i = stop;
        }
    }
    int a = start;
    while (a < n && is_ws(cps[a])) ++a;
    if (a < n) spans.push_back({offs[a], offs[n]});
    return spans;
}

} // namespace qasr
