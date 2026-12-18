#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace qasr {

// Single contiguous GPU scratch workspace shared across AudioEncoder, AsrEngine, and AlignerEngine.
// Only one phase runs at a time, so every phase slices from offset 0 with zero wasted VRAM!
class SharedArena {
public:
    SharedArena() = default;
    ~SharedArena() { free(); }
    SharedArena(const SharedArena&) = delete;
    SharedArena& operator=(const SharedArena&) = delete;

    void alloc(size_t bytes) {
        if (ptr_ && bytes <= cap_) return;
        free();
        cudaError_t e = cudaMalloc(&ptr_, bytes);
        if (e != cudaSuccess) {
            throw std::runtime_error(std::string("SharedArena cudaMalloc(") + std::to_string(bytes / (1024 * 1024)) + " MB) failed: " + cudaGetErrorString(e));
        }
        cap_ = bytes;
    }

    void free() {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            cap_ = 0;
        }
    }

    size_t capacity() const { return cap_; }
    uint8_t* base() const { return ptr_; }

    // Simple bump allocator cursor for carving non-overlapping aligned slices within a phase.
    struct Cursor {
        uint8_t* base = nullptr;
        size_t cap = 0;
        size_t off = 0;

        template <typename T>
        T* take(size_t count) {
            size_t align = 256;
            size_t aligned_off = (off + align - 1) / align * align;
            size_t need = count * sizeof(T);
            if (aligned_off + need > cap) {
                throw std::runtime_error(
                    "SharedArena overflow: need " + std::to_string((aligned_off + need) / (1024 * 1024)) +
                    " MB > cap " + std::to_string(cap / (1024 * 1024)) + " MB");
            }
            T* p = reinterpret_cast<T*>(base + aligned_off);
            off = aligned_off + need;
            return p;
        }
    };

    Cursor cursor() const { return {ptr_, cap_, 0}; }

private:
    uint8_t* ptr_ = nullptr;
    size_t cap_ = 0;
};

} // namespace qasr
