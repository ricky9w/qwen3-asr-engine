#pragma once

#include "gguf.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qasr {

class Tokenizer {
public:
    explicit Tokenizer(const GgufFile& gguf);

    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string decode_token(int32_t id) const;

    int32_t token_id(const std::string& tok) const;
    int32_t vocab_size() const { return int32_t(id_to_token_.size()); }

    int32_t eos_id() const { return eos_id_; }
    int32_t im_start_id() const { return im_start_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t audio_start_id() const { return audio_start_id_; }
    int32_t audio_end_id() const { return audio_end_id_; }
    int32_t audio_pad_id() const { return audio_pad_id_; }
    int32_t asr_text_id() const { return asr_text_id_; }
    int32_t timestamp_id() const { return timestamp_id_; }
    int32_t endoftext_id() const { return endoftext_id_; }

private:
    std::vector<std::string> id_to_token_;
    std::vector<int32_t> token_type_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    // merge key: "<piece_a>\x01<piece_b>" -> rank
    std::unordered_map<std::string, int32_t> merge_ranks_;
    // special tokens sorted by descending length for greedy match
    std::vector<std::pair<std::string, int32_t>> special_tokens_;

    // GPT-2 byte <-> unicode codepoint mapping (UTF-8 encoded strings)
    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;

    int32_t endoftext_id_   = 151643;
    int32_t im_start_id_    = 151644;
    int32_t im_end_id_      = 151645;
    int32_t audio_start_id_ = 151669;
    int32_t audio_end_id_   = 151670;
    int32_t audio_pad_id_   = 151676;
    int32_t asr_text_id_    = 151704;
    int32_t timestamp_id_   = 151705;
    int32_t eos_id_         = 151645;

    void init_byte_encoder();
    void encode_chunk_bpe(const std::string& raw, std::vector<int32_t>& out) const;
    void pretokenize_and_encode(const std::string& text, std::vector<int32_t>& out) const;
};

} // namespace qasr
