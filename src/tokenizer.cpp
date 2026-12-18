#include "tokenizer.h"

#include <algorithm>
#include <cctype>
#include <limits>
#include <stdexcept>

namespace qasr {

namespace {

std::string utf8_encode(uint32_t cp) {
    std::string s;
    if (cp <= 0x7F) {
        s.push_back(char(cp));
    } else if (cp <= 0x7FF) {
        s.push_back(char(0xC0 | (cp >> 6)));
        s.push_back(char(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        s.push_back(char(0xE0 | (cp >> 12)));
        s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(char(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(char(0xF0 | (cp >> 18)));
        s.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(char(0x80 | (cp & 0x3F)));
    }
    return s;
}

uint32_t utf8_next(const std::string& s, size_t& pos) {
    uint8_t c0 = uint8_t(s[pos]);
    if (c0 < 0x80) { ++pos; return c0; }
    if ((c0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        uint32_t cp = ((c0 & 0x1F) << 6) | (uint8_t(s[pos + 1]) & 0x3F);
        pos += 2; return cp;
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
    ++pos;
    return c0;
}

bool is_ws(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
           cp == 0x00A0 || cp == 0x3000 || cp == 0x2009 || cp == 0x200A || cp == 0x200B;
}

bool is_nl(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

bool is_number(uint32_t cp) {
    return (cp >= '0' && cp <= '9');
}

// Broad Unicode Letter predicate matching Python/llama.cpp \p{L} for Latin/CJK/Kana/Hangul/Greek/Cyrillic/etc.
bool is_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80) return false;
    if (cp >= 0x00C0 && cp <= 0x02AF && cp != 0x00D7 && cp != 0x00F7) return true; // Latin-1..Ext/IPA
    if (cp >= 0x0370 && cp <= 0x052F) return true; // Greek, Cyrillic
    if (cp >= 0x0590 && cp <= 0x06FF) return true; // Hebrew, Arabic
    if (cp >= 0x0900 && cp <= 0x0EFF) return true; // Indic, Thai, Lao
    if (cp >= 0x1100 && cp <= 0x11FF) return true; // Hangul Jamo
    if (cp >= 0x1E00 && cp <= 0x1FFF) return true; // Latin Ext Add / Greek Ext
    if (cp >= 0x3040 && cp <= 0x309F) return true; // Hiragana
    if (cp >= 0x30A0 && cp <= 0x30FF) return true; // Katakana
    if (cp >= 0x3100 && cp <= 0x318F) return true; // Bopomofo, Hangul Compat
    if (cp >= 0x3400 && cp <= 0x4DBF) return true; // CJK Ext A
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true; // CJK Unified
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true; // Hangul Syllables
    if (cp >= 0xF900 && cp <= 0xFAFF) return true; // CJK Compat Ideographs
    if (cp >= 0x20000 && cp <= 0x2CEAF) return true; // CJK Ext B..E
    if (cp >= 0x30000 && cp <= 0x3134F) return true; // CJK Ext G
    return false;
}

bool match_contraction(const std::string& s, size_t pos, size_t& len) {
    if (pos >= s.size() || s[pos] != '\'') return false;
    if (pos + 1 >= s.size()) return false;
    char c1 = char(std::tolower(uint8_t(s[pos + 1])));
    if (pos + 2 < s.size()) {
        char c2 = char(std::tolower(uint8_t(s[pos + 2])));
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            len = 3;
            return true;
        }
    }
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        len = 2;
        return true;
    }
    return false;
}

std::string merge_key(const std::string& a, const std::string& b) {
    std::string k;
    k.reserve(a.size() + 1 + b.size());
    k.append(a);
    k.push_back('\x01');
    k.append(b);
    return k;
}

} // namespace

void Tokenizer::init_byte_encoder() {
    bool is_direct[256] = {};
    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? uint32_t(b) : uint32_t(256 + extra++);
        std::string u = utf8_encode(cp);
        byte_to_utf8_[b] = u;
        utf8_to_byte_[u] = uint8_t(b);
    }
}

Tokenizer::Tokenizer(const GgufFile& gguf) {
    init_byte_encoder();

    const auto* toks_kv = gguf.get_kv("tokenizer.ggml.tokens");
    if (!toks_kv || !toks_kv->as_string_array()) {
        throw std::runtime_error("GGUF missing tokenizer.ggml.tokens");
    }
    id_to_token_ = *toks_kv->as_string_array();
    token_to_id_.reserve(id_to_token_.size() * 2);
    for (int32_t i = 0; i < int32_t(id_to_token_.size()); ++i) {
        token_to_id_[id_to_token_[i]] = i;
    }

    if (const auto* tt_kv = gguf.get_kv("tokenizer.ggml.token_type"); tt_kv && tt_kv->as_int_array()) {
        const auto& arr = *tt_kv->as_int_array();
        token_type_.resize(arr.size());
        for (size_t i = 0; i < arr.size(); ++i) token_type_[i] = int32_t(arr[i]);
    } else {
        token_type_.assign(id_to_token_.size(), 1);
    }

    const auto* merges_kv = gguf.get_kv("tokenizer.ggml.merges");
    if (!merges_kv || !merges_kv->as_string_array()) {
        throw std::runtime_error("GGUF missing tokenizer.ggml.merges");
    }
    const auto& merges = *merges_kv->as_string_array();
    merge_ranks_.reserve(merges.size() * 2);
    for (int32_t rank = 0; rank < int32_t(merges.size()); ++rank) {
        const std::string& m = merges[rank];
        size_t sp = m.find(' ');
        if (sp == std::string::npos) continue;
        std::string a = m.substr(0, sp);
        std::string b = m.substr(sp + 1);
        merge_ranks_.emplace(merge_key(a, b), rank);
    }

    // Collect special tokens (control=3 or user_defined=4) + known Qwen3-ASR specials
    for (int32_t i = 0; i < int32_t(id_to_token_.size()); ++i) {
        if (i < int32_t(token_type_.size()) && (token_type_[i] == 3 || token_type_[i] == 4)) {
            if (!id_to_token_[i].empty()) special_tokens_.emplace_back(id_to_token_[i], i);
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    auto opt_id = [&](const char* name, int32_t def) {
        auto it = token_to_id_.find(name);
        return it == token_to_id_.end() ? def : it->second;
    };
    endoftext_id_   = opt_id("<|endoftext|>", endoftext_id_);
    im_start_id_    = opt_id("<|im_start|>", im_start_id_);
    im_end_id_      = opt_id("<|im_end|>", im_end_id_);
    audio_start_id_ = opt_id("<|audio_start|>", audio_start_id_);
    audio_end_id_   = opt_id("<|audio_end|>", audio_end_id_);
    audio_pad_id_   = opt_id("<|audio_pad|>", audio_pad_id_);
    asr_text_id_    = opt_id("<asr_text>", asr_text_id_);
    timestamp_id_   = opt_id("<timestamp>", timestamp_id_);
    if (const auto* eos_kv = gguf.get_kv("tokenizer.ggml.eos_token_id")) {
        eos_id_ = int32_t(eos_kv->as_uint(uint64_t(im_end_id_)));
    } else {
        eos_id_ = im_end_id_;
    }
}

int32_t Tokenizer::token_id(const std::string& tok) const {
    auto it = token_to_id_.find(tok);
    return it == token_to_id_.end() ? -1 : it->second;
}

void Tokenizer::encode_chunk_bpe(const std::string& raw, std::vector<int32_t>& out) const {
    if (raw.empty()) return;
    // Byte-encode into GPT-2 unicode symbols
    std::string mapped;
    mapped.reserve(raw.size() * 2);
    for (unsigned char b : raw) mapped.append(byte_to_utf8_[b]);

    // Fast path: whole mapped string is a single vocab token
    if (auto it = token_to_id_.find(mapped); it != token_to_id_.end()) {
        out.push_back(it->second);
        return;
    }

    // Split mapped into individual unicode symbols
    std::vector<std::string> syms;
    syms.reserve(raw.size());
    size_t pos = 0;
    while (pos < mapped.size()) {
        size_t start = pos;
        utf8_next(mapped, pos);
        syms.push_back(mapped.substr(start, pos - start));
    }

    while (syms.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_i = 0;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            auto it = merge_ranks_.find(merge_key(syms[i], syms[i + 1]));
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_i = i;
            }
        }
        if (best_rank == std::numeric_limits<int32_t>::max()) break;
        syms[best_i].append(syms[best_i + 1]);
        syms.erase(syms.begin() + long(best_i + 1));
    }

    for (const auto& s : syms) {
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) out.push_back(it->second);
    }
}

void Tokenizer::pretokenize_and_encode(const std::string& text, std::vector<int32_t>& out) const {
    // Exact Qwen2 regex equivalent:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    const size_t n = text.size();
    size_t i = 0;
    auto peek_cp = [&](size_t p, size_t& next_p) -> uint32_t {
        next_p = p;
        return utf8_next(text, next_p);
    };

    while (i < n) {
        size_t start = i;
        size_t c_len = 0;
        // 1. Contractions
        if (match_contraction(text, i, c_len)) {
            encode_chunk_bpe(text.substr(start, c_len), out);
            i += c_len;
            continue;
        }
        size_t p1 = i;
        uint32_t cp1 = peek_cp(i, p1);

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if (is_letter(cp1)) {
            i = p1;
            while (i < n) {
                size_t pn; uint32_t cpn = peek_cp(i, pn);
                if (!is_letter(cpn)) break;
                i = pn;
            }
            encode_chunk_bpe(text.substr(start, i - start), out);
            continue;
        }
        if (!is_nl(cp1) && !is_number(cp1) && p1 < n) {
            size_t p2;
            uint32_t cp2 = peek_cp(p1, p2);
            if (is_letter(cp2)) {
                i = p2;
                while (i < n) {
                    size_t pn; uint32_t cpn = peek_cp(i, pn);
                    if (!is_letter(cpn)) break;
                    i = pn;
                }
                encode_chunk_bpe(text.substr(start, i - start), out);
                continue;
            }
        }
        // 3. \p{N} (single digit in Qwen2!)
        if (is_number(cp1)) {
            encode_chunk_bpe(text.substr(start, p1 - start), out);
            i = p1;
            continue;
        }
        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        {
            size_t q = i;
            bool ok = false;
            if (cp1 == ' ' && p1 < n) {
                size_t p2; uint32_t cp2 = peek_cp(p1, p2);
                if (!is_ws(cp2) && !is_letter(cp2) && !is_number(cp2)) {
                    q = p2; ok = true;
                }
            } else if (!is_ws(cp1) && !is_letter(cp1) && !is_number(cp1)) {
                q = p1; ok = true;
            }
            if (ok) {
                while (q < n) {
                    size_t pn; uint32_t cpn = peek_cp(q, pn);
                    if (is_ws(cpn) || is_letter(cpn) || is_number(cpn)) break;
                    q = pn;
                }
                while (q < n) {
                    size_t pn; uint32_t cpn = peek_cp(q, pn);
                    if (!is_nl(cpn)) break;
                    q = pn;
                }
                encode_chunk_bpe(text.substr(start, q - start), out);
                i = q;
                continue;
            }
        }
        // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_ws(cp1)) {
            size_t q = p1;
            size_t last_nl_end = 0;
            bool has_nl = is_nl(cp1);
            if (has_nl) last_nl_end = p1;
            while (q < n) {
                size_t pn; uint32_t cpn = peek_cp(q, pn);
                if (!is_ws(cpn)) break;
                if (is_nl(cpn)) { has_nl = true; last_nl_end = pn; }
                q = pn;
            }
            if (has_nl) {
                i = last_nl_end;
            } else if (q == n) {
                i = q; // \s+ at end
            } else {
                // \s+(?!\S): keep trailing whitespace before non-ws if run length > 1
                size_t before_last = start;
                size_t cur = start;
                while (cur < q) {
                    size_t pn; peek_cp(cur, pn);
                    if (pn == q) { before_last = cur; break; }
                    cur = pn;
                }
                i = (before_last > start) ? before_last : q;
            }
            encode_chunk_bpe(text.substr(start, i - start), out);
            continue;
        }
        // Fallback single codepoint
        encode_chunk_bpe(text.substr(start, p1 - start), out);
        i = p1;
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> out;
    if (!parse_special) {
        pretokenize_and_encode(text, out);
        return out;
    }
    size_t pos = 0, last = 0;
    while (pos < text.size()) {
        int32_t matched_id = -1;
        size_t matched_len = 0;
        if (text[pos] == '<') {
            for (const auto& [tok, id] : special_tokens_) {
                if (pos + tok.size() <= text.size() && text.compare(pos, tok.size(), tok) == 0) {
                    matched_id = id;
                    matched_len = tok.size();
                    break;
                }
            }
        }
        if (matched_id >= 0) {
            if (pos > last) pretokenize_and_encode(text.substr(last, pos - last), out);
            out.push_back(matched_id);
            pos += matched_len;
            last = pos;
        } else {
            ++pos;
        }
    }
    if (last < text.size()) pretokenize_and_encode(text.substr(last), out);
    return out;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || id >= int32_t(id_to_token_.size())) return "";
    const std::string& tok = id_to_token_[id];
    if (id < int32_t(token_type_.size()) && (token_type_[id] == 3 || token_type_[id] == 4)) {
        return tok;
    }
    std::string bytes;
    bytes.reserve(tok.size());
    size_t pos = 0;
    while (pos < tok.size()) {
        size_t start = pos;
        utf8_next(tok, pos);
        std::string sym = tok.substr(start, pos - start);
        auto it = utf8_to_byte_.find(sym);
        if (it != utf8_to_byte_.end()) bytes.push_back(char(it->second));
        else bytes.append(sym);
    }
    return bytes;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) {
        if (skip_special && id >= 0 && id < int32_t(token_type_.size()) &&
            (token_type_[id] == 3 || token_type_[id] == 4)) {
            continue;
        }
        out.append(decode_token(id));
    }
    return out;
}

} // namespace qasr
