#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace qasr {

namespace {

enum class GgufKvType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct Reader {
    const uint8_t* ptr;
    const uint8_t* end;

    void need(size_t n) const {
        if (ptr + n > end) throw std::runtime_error("GGUF truncated");
    }
    template <typename T>
    T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, ptr, sizeof(T));
        ptr += sizeof(T);
        return v;
    }
    std::string read_string() {
        uint64_t len = read<uint64_t>();
        need(len);
        std::string s(reinterpret_cast<const char*>(ptr), len);
        ptr += len;
        return s;
    }
};

GgufValue read_kv_value(Reader& r, GgufKvType type) {
    GgufValue val;
    switch (type) {
        case GgufKvType::UINT8:   val.scalar = uint64_t(r.read<uint8_t>()); break;
        case GgufKvType::INT8:    val.scalar = int64_t(r.read<int8_t>()); break;
        case GgufKvType::UINT16:  val.scalar = uint64_t(r.read<uint16_t>()); break;
        case GgufKvType::INT16:   val.scalar = int64_t(r.read<int16_t>()); break;
        case GgufKvType::UINT32:  val.scalar = uint64_t(r.read<uint32_t>()); break;
        case GgufKvType::INT32:   val.scalar = int64_t(r.read<int32_t>()); break;
        case GgufKvType::UINT64:  val.scalar = r.read<uint64_t>(); break;
        case GgufKvType::INT64:   val.scalar = r.read<int64_t>(); break;
        case GgufKvType::FLOAT32: val.scalar = double(r.read<float>()); break;
        case GgufKvType::FLOAT64: val.scalar = r.read<double>(); break;
        case GgufKvType::BOOL:    val.scalar = (r.read<uint8_t>() != 0); break;
        case GgufKvType::STRING:  val.scalar = r.read_string(); break;
        case GgufKvType::ARRAY: {
            val.is_array = true;
            auto etype = static_cast<GgufKvType>(r.read<uint32_t>());
            uint64_t n = r.read<uint64_t>();
            switch (etype) {
                case GgufKvType::STRING: {
                    std::vector<std::string> a;
                    a.reserve(n);
                    for (uint64_t i = 0; i < n; ++i) a.push_back(r.read_string());
                    val.array = std::move(a);
                    break;
                }
                case GgufKvType::INT8: {
                    std::vector<int64_t> a(n);
                    for (uint64_t i = 0; i < n; ++i) a[i] = r.read<int8_t>();
                    val.array = std::move(a);
                    break;
                }
                case GgufKvType::INT16: {
                    std::vector<int64_t> a(n);
                    for (uint64_t i = 0; i < n; ++i) a[i] = r.read<int16_t>();
                    val.array = std::move(a);
                    break;
                }
                case GgufKvType::INT32: {
                    std::vector<int64_t> a(n);
                    for (uint64_t i = 0; i < n; ++i) a[i] = r.read<int32_t>();
                    val.array = std::move(a);
                    break;
                }
                case GgufKvType::INT64: {
                    std::vector<int64_t> a(n);
                    for (uint64_t i = 0; i < n; ++i) a[i] = r.read<int64_t>();
                    val.array = std::move(a);
                    break;
                }
                case GgufKvType::UINT8: {
                    std::vector<uint64_t> a(n);
                    for (uint64_t i = 0; i < n; ++i) a[i] = r.read<uint8_t>();
                    val.array = std::move(a);
                    break;
                }
                case GgufKvType::UINT16: {
                    std::vector<uint64_t> a(n);
                    for (uint64_t i = 0; i < n; ++i) a[i] = r.read<uint16_t>();
                    val.array = std::move(a);
                    break;
                }
                case GgufKvType::UINT32: {
                    std::vector<uint64_t> a(n);
                    for (uint64_t i = 0; i < n; ++i) a[i] = r.read<uint32_t>();
                    val.array = std::move(a);
                    break;
                }
                case GgufKvType::UINT64: {
                    std::vector<uint64_t> a(n);
                    for (uint64_t i = 0; i < n; ++i) a[i] = r.read<uint64_t>();
                    val.array = std::move(a);
                    break;
                }
                case GgufKvType::FLOAT32: {
                    std::vector<double> a(n);
                    for (uint64_t i = 0; i < n; ++i) a[i] = r.read<float>();
                    val.array = std::move(a);
                    break;
                }
                case GgufKvType::FLOAT64: {
                    std::vector<double> a(n);
                    for (uint64_t i = 0; i < n; ++i) a[i] = r.read<double>();
                    val.array = std::move(a);
                    break;
                }
                case GgufKvType::BOOL: {
                    std::vector<bool> a(n);
                    for (uint64_t i = 0; i < n; ++i) a[i] = (r.read<uint8_t>() != 0);
                    val.array = std::move(a);
                    break;
                }
                default:
                    throw std::runtime_error("Unsupported GGUF array element type: " + std::to_string(uint32_t(etype)));
            }
            break;
        }
        default:
            throw std::runtime_error("Unsupported GGUF KV type: " + std::to_string(uint32_t(type)));
    }
    return val;
}

size_t ggml_type_bytes(GgmlType t, int64_t numel) {
    switch (t) {
        case GgmlType::F32:  return size_t(numel) * 4;
        case GgmlType::F16:  return size_t(numel) * 2;
        case GgmlType::BF16: return size_t(numel) * 2;
        case GgmlType::Q8_0: {
            if (numel % 32 != 0) throw std::runtime_error("Q8_0 numel not divisible by 32");
            return size_t(numel / 32) * 34; // fp16 d (2) + int8 qs[32] (32)
        }
        default:
            throw std::runtime_error("Unsupported GGML tensor type: " + std::to_string(uint32_t(t)));
    }
}

} // namespace

std::string GgufValue::as_string(const std::string& def) const {
    if (is_array) return def;
    if (auto p = std::get_if<std::string>(&scalar)) return *p;
    return def;
}

int64_t GgufValue::as_int(int64_t def) const {
    if (is_array) return def;
    if (auto p = std::get_if<int64_t>(&scalar)) return *p;
    if (auto p = std::get_if<uint64_t>(&scalar)) return int64_t(*p);
    return def;
}

uint64_t GgufValue::as_uint(uint64_t def) const {
    if (is_array) return def;
    if (auto p = std::get_if<uint64_t>(&scalar)) return *p;
    if (auto p = std::get_if<int64_t>(&scalar)) return uint64_t(*p);
    return def;
}

double GgufValue::as_double(double def) const {
    if (is_array) return def;
    if (auto p = std::get_if<double>(&scalar)) return *p;
    if (auto p = std::get_if<int64_t>(&scalar)) return double(*p);
    if (auto p = std::get_if<uint64_t>(&scalar)) return double(*p);
    return def;
}

bool GgufValue::as_bool(bool def) const {
    if (is_array) return def;
    if (auto p = std::get_if<bool>(&scalar)) return *p;
    return def;
}

const std::vector<std::string>* GgufValue::as_string_array() const {
    if (!is_array) return nullptr;
    return std::get_if<std::vector<std::string>>(&array);
}

const std::vector<int64_t>* GgufValue::as_int_array() const {
    if (!is_array) return nullptr;
    return std::get_if<std::vector<int64_t>>(&array);
}

GgufFile::~GgufFile() {
    if (map_ && map_ != MAP_FAILED) munmap(map_, map_size_);
    if (fd_ >= 0) close(fd_);
}

std::unique_ptr<GgufFile> GgufFile::open(const std::string& path) {
    auto f = std::unique_ptr<GgufFile>(new GgufFile());
    f->path_ = path;
    f->fd_ = ::open(path.c_str(), O_RDONLY);
    if (f->fd_ < 0) throw std::runtime_error("Cannot open GGUF: " + path);

    struct stat st{};
    if (fstat(f->fd_, &st) != 0) throw std::runtime_error("fstat failed: " + path);
    f->map_size_ = size_t(st.st_size);
    void* p = mmap(nullptr, f->map_size_, PROT_READ, MAP_PRIVATE, f->fd_, 0);
    if (p == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
    f->map_ = static_cast<uint8_t*>(p);

    Reader r{f->map_, f->map_ + f->map_size_};
    uint32_t magic = r.read<uint32_t>();
    if (magic != 0x46554747u) throw std::runtime_error("Invalid GGUF magic: " + path);
    uint32_t version = r.read<uint32_t>();
    if (version < 2 || version > 3) throw std::runtime_error("Unsupported GGUF version: " + std::to_string(version));
    uint64_t n_tensors = r.read<uint64_t>();
    uint64_t n_kv = r.read<uint64_t>();

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = r.read_string();
        auto vtype = static_cast<GgufKvType>(r.read<uint32_t>());
        f->kv_.emplace(std::move(key), read_kv_value(r, vtype));
    }

    if (auto kv = f->get_kv("general.alignment")) {
        f->alignment_ = uint32_t(kv->as_uint(32));
    }

    std::vector<GgufTensor> list;
    list.reserve(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor t;
        t.name = r.read_string();
        uint32_t ndims = r.read<uint32_t>();
        t.ne.resize(ndims);
        for (uint32_t d = 0; d < ndims; ++d) t.ne[d] = int64_t(r.read<uint64_t>());
        t.type = static_cast<GgmlType>(r.read<uint32_t>());
        t.offset = r.read<uint64_t>();
        t.n_bytes = ggml_type_bytes(t.type, t.numel());
        list.push_back(std::move(t));
    }

    size_t header_end = size_t(r.ptr - f->map_);
    size_t align = f->alignment_;
    size_t data_off = (header_end + align - 1) / align * align;
    f->data_base_ = f->map_ + data_off;

    for (auto& t : list) {
        if (data_off + t.offset + t.n_bytes > f->map_size_) {
            throw std::runtime_error("GGUF tensor out of bounds: " + t.name);
        }
        t.data = f->data_base_ + t.offset;
        f->tensors_.emplace(t.name, std::move(t));
    }
    return f;
}

const GgufValue* GgufFile::get_kv(const std::string& key) const {
    auto it = kv_.find(key);
    return it == kv_.end() ? nullptr : &it->second;
}

const GgufTensor& GgufFile::tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("Missing tensor in " + path_ + ": " + name);
    return it->second;
}

const GgufTensor* GgufFile::find_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

// IEEE-754 half <-> float
float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

uint16_t f32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x00800000u;
        uint32_t shift = uint32_t(14 - exp);
        uint32_t r = (mant >> shift) + ((mant >> (shift - 1)) & 1u);
        return uint16_t(sign | r);
    } else if (exp >= 31) {
        return uint16_t(sign | 0x7BFFu); // clamp to max finite fp16
    }
    uint32_t r = (mant + 0x00001000u);
    if (r & 0x00800000u) { r = 0; ++exp; if (exp >= 31) return uint16_t(sign | 0x7BFFu); }
    return uint16_t(sign | (uint32_t(exp) << 10) | (r >> 13));
}

float bf16_to_f32(uint16_t b) {
    uint32_t bits = uint32_t(b) << 16;
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

void dequant_to_f32(const GgufTensor& t, float* out) {
    const int64_t n = t.numel();
    switch (t.type) {
        case GgmlType::F32:
            std::memcpy(out, t.data, size_t(n) * 4);
            break;
        case GgmlType::F16: {
            const auto* src = reinterpret_cast<const uint16_t*>(t.data);
            for (int64_t i = 0; i < n; ++i) out[i] = fp16_to_f32(src[i]);
            break;
        }
        case GgmlType::BF16: {
            const auto* src = reinterpret_cast<const uint16_t*>(t.data);
            for (int64_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
            break;
        }
        case GgmlType::Q8_0: {
            const int64_t nb = n / 32;
            const uint8_t* p = t.data;
            for (int64_t b = 0; b < nb; ++b) {
                uint16_t d_bits;
                std::memcpy(&d_bits, p, 2);
                const float d = fp16_to_f32(d_bits);
                const auto* qs = reinterpret_cast<const int8_t*>(p + 2);
                float* dst = out + b * 32;
                for (int j = 0; j < 32; ++j) dst[j] = float(qs[j]) * d;
                p += 34;
            }
            break;
        }
        default:
            throw std::runtime_error("dequant_to_f32 unsupported type: " + t.name);
    }
}

void dequant_to_f16(const GgufTensor& t, uint16_t* out) {
    const int64_t n = t.numel();
    if (t.type == GgmlType::F16) {
        std::memcpy(out, t.data, size_t(n) * 2);
        return;
    }
    std::vector<float> tmp(n);
    dequant_to_f32(t, tmp.data());
    for (int64_t i = 0; i < n; ++i) out[i] = f32_to_fp16(tmp[i]);
}

void quantize_rows_f32_to_i8(const float* src, int64_t rows, int64_t cols, int8_t* dst_q, float* dst_s) {
    for (int64_t r = 0; r < rows; ++r) {
        const float* row = src + r * cols;
        float mx = 0.0f;
        for (int64_t c = 0; c < cols; ++c) {
            float a = std::fabs(row[c]);
            if (a > mx) mx = a;
        }
        float scale = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
        float inv = 1.0f / scale;
        dst_s[r] = scale;
        int8_t* qrow = dst_q + r * cols;
        for (int64_t c = 0; c < cols; ++c) {
            int v = int(std::lrintf(row[c] * inv));
            v = std::max(-127, std::min(127, v));
            qrow[c] = int8_t(v);
        }
    }
}

void tensor_to_row_i8(const GgufTensor& t, int64_t rows, int64_t cols,
                      std::vector<int8_t>& out_q, std::vector<float>& out_s) {
    if (t.numel() != rows * cols) {
        throw std::runtime_error("tensor_to_row_i8 shape mismatch: " + t.name);
    }
    std::vector<float> f32(rows * cols);
    dequant_to_f32(t, f32.data());
    out_q.resize(size_t(rows * cols));
    out_s.resize(size_t(rows));
    quantize_rows_f32_to_i8(f32.data(), rows, cols, out_q.data(), out_s.data());
}

void tensor_to_f16(const GgufTensor& t, std::vector<uint16_t>& out) {
    out.resize(size_t(t.numel()));
    dequant_to_f16(t, out.data());
}

void tensor_to_f32(const GgufTensor& t, std::vector<float>& out) {
    out.resize(size_t(t.numel()));
    dequant_to_f32(t, out.data());
}

} // namespace qasr
