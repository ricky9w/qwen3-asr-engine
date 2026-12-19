#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace qasr {

enum class GgmlType : uint32_t {
    F32  = 0,
    F16  = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    BF16 = 30,
};

struct GgufTensor {
    std::string name;
    std::vector<int64_t> ne; // GGUF order: ne[0] is fastest-changing dim
    GgmlType type = GgmlType::F32;
    uint64_t offset = 0;     // relative to data section start
    const uint8_t* data = nullptr;
    size_t n_bytes = 0;

    int64_t numel() const {
        int64_t p = 1;
        for (int64_t d : ne) p *= d;
        return p;
    }
};

struct GgufValue {
    using Scalar = std::variant<uint64_t, int64_t, double, bool, std::string>;
    using Array  = std::variant<
        std::vector<uint64_t>,
        std::vector<int64_t>,
        std::vector<double>,
        std::vector<bool>,
        std::vector<std::string>
    >;
    bool is_array = false;
    Scalar scalar;
    Array array;

    std::string as_string(const std::string& def = "") const;
    int64_t as_int(int64_t def = 0) const;
    uint64_t as_uint(uint64_t def = 0) const;
    double as_double(double def = 0.0) const;
    bool as_bool(bool def = false) const;
    const std::vector<std::string>* as_string_array() const;
    const std::vector<int64_t>* as_int_array() const;
};

class GgufFile {
public:
    GgufFile() = default;
    ~GgufFile();
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    static std::unique_ptr<GgufFile> open(const std::string& path);

    bool has_kv(const std::string& key) const { return kv_.count(key) > 0; }
    const GgufValue* get_kv(const std::string& key) const;
    const std::unordered_map<std::string, GgufValue>& kvs() const { return kv_; }

    bool has_tensor(const std::string& name) const { return tensors_.count(name) > 0; }
    const GgufTensor& tensor(const std::string& name) const;
    const GgufTensor* find_tensor(const std::string& name) const;
    const std::unordered_map<std::string, GgufTensor>& tensors() const { return tensors_; }

    const std::string& path() const { return path_; }

private:
    std::string path_;
    int fd_ = -1;
    uint8_t* map_ = nullptr;
    size_t map_size_ = 0;
    uint32_t alignment_ = 32;
    const uint8_t* data_base_ = nullptr;
    std::unordered_map<std::string, GgufValue> kv_;
    std::unordered_map<std::string, GgufTensor> tensors_;
};

// Conversion helpers
float fp16_to_f32(uint16_t h);
uint16_t f32_to_fp16(float f);
float bf16_to_f32(uint16_t b);

// Dequantize tensor contents into out (size must be >= t.numel())
void dequant_to_f32(const GgufTensor& t, float* out);
void dequant_to_f16(const GgufTensor& t, uint16_t* out);

// Symmetric per-row INT8 quantization: src [rows, cols] -> dst_q [rows, cols], dst_s [rows]
void quantize_rows_f32_to_i8(const float* src, int64_t rows, int64_t cols, int8_t* dst_q, float* dst_s);

// Direct helper: load tensor as row-major [rows, cols] quantized INT8 + FP32 row scale.
// For Q8_0 tensors we dequantize cleanly to F32 first, then per-row symmetric INT8 quantize
// (single global scale per output channel avoids inner-block scale mismatch with cublasGemmEx INT8).
void tensor_to_row_i8_into(const GgufTensor& t, int64_t rows, int64_t cols,
                           int8_t* dst_q, float* dst_s);
void tensor_to_row_i8(const GgufTensor& t, int64_t rows, int64_t cols,
                      std::vector<int8_t>& out_q, std::vector<float>& out_s);

// Transpose GGUF tensor [rows, cols] -> [cols, rows] if needed (not normally needed for row-major Linear weights).
void tensor_to_f16(const GgufTensor& t, std::vector<uint16_t>& out);
void tensor_to_f32(const GgufTensor& t, std::vector<float>& out);

} // namespace qasr
