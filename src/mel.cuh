#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace qasr {

// Exact GPU port of WhisperFeatureExtractor / mtmd_audio_preprocessor_qwen3a
//   sr=16000, n_fft=400, hop=160, n_mels=128, Slaney area-norm mel scale,
//   reflection pad 200 on both ends, periodic Hann window, log10(max(e, 1e-10)),
//   drop last STFT frame (n_eff = max(1, min(mel_n_len-1, n_samples/160))),
//   clamp to (max - 8.0), scale (x + 4.0) / 4.0.
class MelExtractor {
public:
    MelExtractor();
    ~MelExtractor();
    MelExtractor(const MelExtractor&) = delete;
    MelExtractor& operator=(const MelExtractor&) = delete;

    // Compute normalized log-mel for one waveform on GPU.
    // d_out receives [n_mels=128, n_eff] row-major float32 (mel-major, time-contiguous).
    // Returns n_eff (number of frames).
    int compute(const float* h_samples, int64_t n_samples, float* d_out, cudaStream_t stream = nullptr);

    // Same, given samples already on GPU.
    int compute_device(const float* d_samples, int64_t n_samples, float* d_out, cudaStream_t stream = nullptr);

    // Host convenience returning [128, n_eff] float32.
    std::vector<float> compute_host(const float* h_samples, int64_t n_samples, int& out_frames);

    static constexpr int N_FFT = 400;
    static constexpr int N_BINS = N_FFT / 2 + 1; // 201
    static constexpr int HOP = 160;
    static constexpr int N_MELS = 128;
    static constexpr int PAD = N_FFT / 2; // 200

private:
    float* d_hann_ = nullptr;    // [400]
    float* d_filters_ = nullptr; // [128, 201]
    float* d_cos_ = nullptr;     // [201, 400]
    float* d_sin_ = nullptr;     // [201, 400]
    float* d_samples_ = nullptr; // scratch waveform buffer
    size_t cap_samples_ = 0;
    float* d_max_ = nullptr;     // [1] float for reduction
};

// Exact Qwen3-ASR frame -> audio token count formula
inline int64_t qwen3a_tokens_for_frames(int64_t input_lengths) {
    int64_t leave = input_lengths % 100;
    int64_t out = (input_lengths / 100) * 13;
    if (leave > 0) {
        int64_t f = (leave - 1) / 2 + 1;
        out += ((f - 1) / 2 + 1 - 1) / 2 + 1;
    }
    return out;
}

} // namespace qasr
