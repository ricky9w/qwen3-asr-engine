#include "gguf.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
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
    madvise(f->map_, f->map_size_, MADV_SEQUENTIAL);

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

namespace {

const std::array<float, 65536>& fp16_lut() {
    static const std::array<float, 65536> lut = [] {
        std::array<float, 65536> a{};
        for (uint32_t h = 0; h < 65536u; ++h) a[h] = fp16_to_f32(static_cast<uint16_t>(h));
        return a;
    }();
    return lut;
}

class LoadPool {
public:
    LoadPool() {
        unsigned hc = std::thread::hardware_concurrency();
        unsigned n = std::min(12u, std::max(1u, hc));
        workers_.reserve(n > 1 ? n - 1 : 0);
        for (unsigned i = 1; i < n; ++i) {
            workers_.emplace_back([this] { worker_main(); });
        }
    }
    ~LoadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    template <typename Fn>
    void parallel_for(int64_t total, int64_t grain, Fn&& fn) {
        if (total <= 0) return;
        if (workers_.empty() || total <= grain) {
            fn(0, total);
            return;
        }
        std::lock_guard<std::mutex> run_lk(run_mu_);
        std::atomic<int64_t> next{0};
        std::atomic<int64_t> remaining{int64_t(workers_.size()) + 1};
        std::mutex done_mu;
        std::condition_variable done_cv;
        std::function<void()> task = [&] {
            while (true) {
                int64_t a = next.fetch_add(grain, std::memory_order_relaxed);
                if (a >= total) break;
                int64_t b = std::min(total, a + grain);
                fn(a, b);
            }
            if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> dlk(done_mu);
                done_cv.notify_one();
            }
        };
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_ = &task;
            ++gen_;
        }
        cv_.notify_all();
        task(); // calling thread participates too
        std::unique_lock<std::mutex> dlk(done_mu);
        done_cv.wait(dlk, [&] { return remaining.load(std::memory_order_acquire) == 0; });
        std::lock_guard<std::mutex> lk(mu_);
        task_ = nullptr;
    }

private:
    void worker_main() {
        uint64_t my_gen = 0;
        while (true) {
            std::function<void()>* fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || gen_ != my_gen; });
                if (stop_) return;
                my_gen = gen_;
                fn = task_;
            }
            if (fn) (*fn)();
        }
    }

    std::mutex run_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::thread> workers_;
    std::function<void()>* task_ = nullptr;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

LoadPool& load_pool() {
    static LoadPool pool;
    return pool;
}

} // namespace

void dequant_to_f32(const GgufTensor& t, float* out) {
    const int64_t n = t.numel();
    const auto& lut = fp16_lut();
    switch (t.type) {
        case GgmlType::F32:
            std::memcpy(out, t.data, size_t(n) * 4);
            break;
        case GgmlType::F16: {
            const auto* src = reinterpret_cast<const uint16_t*>(t.data);
            load_pool().parallel_for(n, 65536, [&](int64_t a, int64_t b) {
                for (int64_t i = a; i < b; ++i) out[i] = lut[src[i]];
            });
            break;
        }
        case GgmlType::BF16: {
            const auto* src = reinterpret_cast<const uint16_t*>(t.data);
            load_pool().parallel_for(n, 65536, [&](int64_t a, int64_t b) {
                for (int64_t i = a; i < b; ++i) out[i] = bf16_to_f32(src[i]);
            });
            break;
        }
        case GgmlType::Q8_0: {
            const int64_t nb = n / 32;
            load_pool().parallel_for(nb, 2048, [&](int64_t a, int64_t b) {
                for (int64_t blk = a; blk < b; ++blk) {
                    const uint8_t* p = t.data + blk * 34;
                    uint16_t d_bits;
                    std::memcpy(&d_bits, p, 2);
                    const float d = lut[d_bits];
                    const auto* qs = reinterpret_cast<const int8_t*>(p + 2);
                    float* dst = out + blk * 32;
                    for (int j = 0; j < 32; ++j) dst[j] = float(qs[j]) * d;
                }
            });
            break;
        }
        default:
            throw std::runtime_error("dequant_to_f32 unsupported type: " + t.name);
    }
}

void dequant_to_f16(const GgufTensor& t, uint16_t* out) {
    const int64_t n = t.numel();
    switch (t.type) {
        case GgmlType::F16:
            std::memcpy(out, t.data, size_t(n) * 2);
            break;
        case GgmlType::F32: {
            const auto* src = reinterpret_cast<const float*>(t.data);
            load_pool().parallel_for(n, 65536, [&](int64_t a, int64_t b) {
                for (int64_t i = a; i < b; ++i) out[i] = f32_to_fp16(src[i]);
            });
            break;
        }
        case GgmlType::BF16: {
            const auto* src = reinterpret_cast<const uint16_t*>(t.data);
            load_pool().parallel_for(n, 65536, [&](int64_t a, int64_t b) {
                for (int64_t i = a; i < b; ++i) out[i] = f32_to_fp16(bf16_to_f32(src[i]));
            });
            break;
        }
        case GgmlType::Q8_0: {
            const auto& lut = fp16_lut();
            const int64_t nb = n / 32;
            load_pool().parallel_for(nb, 2048, [&](int64_t a, int64_t b) {
                for (int64_t blk = a; blk < b; ++blk) {
                    const uint8_t* p = t.data + blk * 34;
                    uint16_t d_bits;
                    std::memcpy(&d_bits, p, 2);
                    const float d = lut[d_bits];
                    const auto* qs = reinterpret_cast<const int8_t*>(p + 2);
                    uint16_t* dst = out + blk * 32;
                    for (int j = 0; j < 32; ++j) dst[j] = f32_to_fp16(float(qs[j]) * d);
                }
            });
            break;
        }
        default:
            throw std::runtime_error("dequant_to_f16 unsupported type: " + t.name);
    }
}

void quantize_rows_f32_to_i8(const float* src, int64_t rows, int64_t cols, int8_t* dst_q, float* dst_s) {
    load_pool().parallel_for(rows, 64, [&](int64_t ra, int64_t rb) {
        for (int64_t r = ra; r < rb; ++r) {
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
    });
}

void tensor_to_row_i8_into(const GgufTensor& t, int64_t rows, int64_t cols, int8_t* dst_q, float* dst_s) {
    if (t.numel() != rows * cols) {
        throw std::runtime_error("tensor_to_row_i8 shape mismatch: " + t.name);
    }
    const auto& lut = fp16_lut();
    if (t.type == GgmlType::Q8_0 && (cols % 32) == 0) {
        const int64_t nb_row = cols / 32;
        const size_t row_bytes = size_t(nb_row) * 34;
        load_pool().parallel_for(rows, 64, [&](int64_t ra, int64_t rb) {
            std::vector<float> row_buf(static_cast<size_t>(cols));
            for (int64_t r = ra; r < rb; ++r) {
                const uint8_t* p = t.data + size_t(r) * row_bytes;
                float mx = 0.0f;
                for (int64_t b = 0; b < nb_row; ++b) {
                    uint16_t d_bits;
                    std::memcpy(&d_bits, p, 2);
                    const float d = lut[d_bits];
                    const auto* qs = reinterpret_cast<const int8_t*>(p + 2);
                    float* dst = row_buf.data() + b * 32;
                    for (int j = 0; j < 32; ++j) {
                        float v = float(qs[j]) * d;
                        dst[j] = v;
                        float a = std::fabs(v);
                        if (a > mx) mx = a;
                    }
                    p += 34;
                }
                const float scale = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
                const float inv = 1.0f / scale;
                dst_s[r] = scale;
                int8_t* qrow = dst_q + r * cols;
                for (int64_t c = 0; c < cols; ++c) {
                    int v = int(std::lrintf(row_buf[c] * inv));
                    if (v > 127) v = 127;
                    else if (v < -127) v = -127;
                    qrow[c] = int8_t(v);
                }
            }
        });
        return;
    }
    if (t.type == GgmlType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(t.data);
        load_pool().parallel_for(rows, 64, [&](int64_t ra, int64_t rb) {
            std::vector<float> row_buf(static_cast<size_t>(cols));
            for (int64_t r = ra; r < rb; ++r) {
                const uint16_t* srow = src + r * cols;
                float mx = 0.0f;
                for (int64_t c = 0; c < cols; ++c) {
                    float v = bf16_to_f32(srow[c]);
                    row_buf[c] = v;
                    float a = std::fabs(v);
                    if (a > mx) mx = a;
                }
                const float scale = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
                const float inv = 1.0f / scale;
                dst_s[r] = scale;
                int8_t* qrow = dst_q + r * cols;
                for (int64_t c = 0; c < cols; ++c) {
                    int v = int(std::lrintf(row_buf[c] * inv));
                    if (v > 127) v = 127;
                    else if (v < -127) v = -127;
                    qrow[c] = int8_t(v);
                }
            }
        });
        return;
    }
    if (t.type == GgmlType::F16) {
        const auto* src = reinterpret_cast<const uint16_t*>(t.data);
        load_pool().parallel_for(rows, 64, [&](int64_t ra, int64_t rb) {
            std::vector<float> row_buf(static_cast<size_t>(cols));
            for (int64_t r = ra; r < rb; ++r) {
                const uint16_t* srow = src + r * cols;
                float mx = 0.0f;
                for (int64_t c = 0; c < cols; ++c) {
                    float v = lut[srow[c]];
                    row_buf[c] = v;
                    float a = std::fabs(v);
                    if (a > mx) mx = a;
                }
                const float scale = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
                const float inv = 1.0f / scale;
                dst_s[r] = scale;
                int8_t* qrow = dst_q + r * cols;
                for (int64_t c = 0; c < cols; ++c) {
                    int v = int(std::lrintf(row_buf[c] * inv));
                    if (v > 127) v = 127;
                    else if (v < -127) v = -127;
                    qrow[c] = int8_t(v);
                }
            }
        });
        return;
    }
    if (t.type == GgmlType::F32) {
        quantize_rows_f32_to_i8(reinterpret_cast<const float*>(t.data), rows, cols, dst_q, dst_s);
        return;
    }
    std::vector<float> f32(static_cast<size_t>(rows * cols));
    dequant_to_f32(t, f32.data());
    quantize_rows_f32_to_i8(f32.data(), rows, cols, dst_q, dst_s);
}

void tensor_to_row_i8(const GgufTensor& t, int64_t rows, int64_t cols,
                      std::vector<int8_t>& out_q, std::vector<float>& out_s) {
    out_q.resize(static_cast<size_t>(rows * cols));
    out_s.resize(static_cast<size_t>(rows));
    tensor_to_row_i8_into(t, rows, cols, out_q.data(), out_s.data());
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
