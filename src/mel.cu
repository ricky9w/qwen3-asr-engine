#include "mel.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace qasr {

namespace {

void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
}

// Compute 201-bin power spectrum and project through 128 Slaney mel filters for each frame.
// 1 block per frame, 256 threads:
//   - threads 0..200 compute DFT bin k (real/imag dot product with Hann-windowed 400 samples in shared mem)
//   - threads 0..127 compute mel bin m = log10(max(sum_k power[k] * filter[m, k], 1e-10))
// Note: 3000 frames * 201 * 400 MACs = 241M FLOPs -> < 0.3 ms on GTX 1660 Ti!
__global__ void mel_stft_kernel(
    const float* __restrict__ samples,   // length n_samples
    int n_samples,
    int n_eff,                           // output frame count
    const float* __restrict__ hann,      // [400]
    const float* __restrict__ cos_tab,   // [201, 400]
    const float* __restrict__ sin_tab,   // [201, 400]
    const float* __restrict__ filters,   // [128, 201]
    float* __restrict__ out_mel          // [128, n_eff]
) {
    int t = blockIdx.x;
    if (t >= n_eff) return;

    __shared__ float s_win[400];
    __shared__ float s_pow[201];

    int base = t * 160 - 200; // center=True reflection pad of 200
    for (int j = threadIdx.x; j < 400; j += blockDim.x) {
        int idx = base + j;
        // Exact reflection matching mtmd-audio.cpp
        if (idx < 0) idx = -idx;
        else if (idx >= n_samples) idx = 2 * n_samples - 2 - idx;
        float val = (idx >= 0 && idx < n_samples) ? samples[idx] : 0.0f;
        s_win[j] = val * hann[j];
    }
    __syncthreads();

    // DFT for bins 0..200
    if (threadIdx.x < 201) {
        int k = threadIdx.x;
        const float* ct = cos_tab + k * 400;
        const float* st = sin_tab + k * 400;
        float re = 0.0f, im = 0.0f;
        #pragma unroll 4
        for (int j = 0; j < 400; ++j) {
            float x = s_win[j];
            re += x * ct[j];
            im += x * st[j];
        }
        s_pow[k] = re * re + im * im;
    }
    __syncthreads();

    // Mel filterbank + log10
    if (threadIdx.x < 128) {
        int m = threadIdx.x;
        const float* flt = filters + m * 201;
        float sum = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < 201; ++k) {
            sum += s_pow[k] * flt[k];
        }
        sum = fmaxf(sum, 1e-10f);
        out_mel[(size_t)m * n_eff + t] = log10f(sum);
    }
}

__global__ void mel_max_kernel(const float* __restrict__ x, int n, float* __restrict__ out_max) {
    float mx = -1e30f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        mx = fmaxf(mx, x[i]);
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        mx = (lane < (blockDim.x >> 5)) ? smem[lane] : -1e30f;
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        if (lane == 0) {
            // float atomicMax via int bitcast for all finite values
            int* addr = reinterpret_cast<int*>(out_max);
            int old = *addr, assumed;
            do {
                assumed = old;
                float old_f = __int_as_float(assumed);
                if (old_f >= mx) break;
                old = atomicCAS(addr, assumed, __float_as_int(mx));
            } while (assumed != old);
        }
    }
}

__global__ void mel_init_max(float* out_max) {
    if (threadIdx.x == 0) *out_max = -1e30f;
}

__global__ void mel_norm_kernel(float* __restrict__ x, int n, const float* __restrict__ gmax) {
    float floor_v = (*gmax) - 8.0f;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = fmaxf(x[i], floor_v);
        x[i] = (v + 4.0f) * 0.25f;
    }
}

} // namespace

MelExtractor::MelExtractor() {
    constexpr double kPi = 3.14159265358979323846;

    // Periodic Hann window of length 400 (matches mtmd-audio fill_hann_window(400, true))
    std::vector<float> hann(N_FFT);
    for (int i = 0; i < N_FFT; ++i) {
        hann[i] = float(0.5 * (1.0 - std::cos(2.0 * kPi * double(i) / double(N_FFT))));
    }

    // DFT cos/sin tables [201, 400] (negative sin for forward DFT)
    std::vector<float> cos_tab(N_BINS * N_FFT), sin_tab(N_BINS * N_FFT);
    for (int k = 0; k < N_BINS; ++k) {
        for (int j = 0; j < N_FFT; ++j) {
            double ang = -2.0 * kPi * double(k) * double(j) / double(N_FFT);
            cos_tab[k * N_FFT + j] = float(std::cos(ang));
            sin_tab[k * N_FFT + j] = float(std::sin(ang));
        }
    }

    // Slaney mel filterbank [128, 201] (exact port of mtmd-audio.cpp)
    constexpr double min_log_hz = 1000.0;
    constexpr double lin_slope = 3.0 / 200.0;
    constexpr double min_log_mel = min_log_hz * lin_slope;
    const double log_step = std::log(6.4) / 27.0;
    auto hz_to_mel = [&](double f) {
        return (f < min_log_hz) ? f * lin_slope : min_log_mel + std::log(f / min_log_hz) / log_step;
    };
    auto mel_to_hz = [&](double m) {
        return (m < min_log_mel) ? m / lin_slope : min_log_hz * std::exp((m - min_log_mel) * log_step);
    };
    double m_lo = hz_to_mel(0.0);
    double m_hi = hz_to_mel(8000.0);
    std::vector<double> hz_pts(N_MELS + 2);
    for (int i = 0; i < N_MELS + 2; ++i) {
        double m = m_lo + (m_hi - m_lo) * (double(i) / double(N_MELS + 1));
        hz_pts[i] = mel_to_hz(m);
    }
    double bin_hz = 16000.0 / double(N_FFT);
    std::vector<float> filters(N_MELS * N_BINS, 0.0f);
    for (int m = 0; m < N_MELS; ++m) {
        double fl = hz_pts[m], fc = hz_pts[m + 1], fr = hz_pts[m + 2];
        double dl = std::max(1e-30, fc - fl);
        double dr = std::max(1e-30, fr - fc);
        double enorm = 2.0 / std::max(1e-30, fr - fl);
        for (int k = 0; k < N_BINS; ++k) {
            double f = k * bin_hz;
            double w = 0.0;
            if (f >= fl && f <= fc) w = (f - fl) / dl;
            else if (f > fc && f <= fr) w = (fr - f) / dr;
            filters[m * N_BINS + k] = float(w * enorm);
        }
    }

    ck(cudaMalloc(&d_hann_, hann.size() * 4), "malloc hann");
    ck(cudaMalloc(&d_cos_, cos_tab.size() * 4), "malloc cos");
    ck(cudaMalloc(&d_sin_, sin_tab.size() * 4), "malloc sin");
    ck(cudaMalloc(&d_filters_, filters.size() * 4), "malloc filters");
    ck(cudaMalloc(&d_max_, 4), "malloc d_max");
    ck(cudaMemcpy(d_hann_, hann.data(), hann.size() * 4, cudaMemcpyHostToDevice), "cpy hann");
    ck(cudaMemcpy(d_cos_, cos_tab.data(), cos_tab.size() * 4, cudaMemcpyHostToDevice), "cpy cos");
    ck(cudaMemcpy(d_sin_, sin_tab.data(), sin_tab.size() * 4, cudaMemcpyHostToDevice), "cpy sin");
    ck(cudaMemcpy(d_filters_, filters.data(), filters.size() * 4, cudaMemcpyHostToDevice), "cpy filters");
}

MelExtractor::~MelExtractor() {
    cudaFree(d_hann_);
    cudaFree(d_cos_);
    cudaFree(d_sin_);
    cudaFree(d_filters_);
    cudaFree(d_samples_);
    cudaFree(d_max_);
}

int MelExtractor::compute_device(const float* d_samples, int64_t n_samples, float* d_out, cudaStream_t stream) {
    if (n_samples <= 0) return 0;
    // Matches mtmd_audio_preprocessor_qwen3a: drop last frame -> n_samples / hop_length
    int64_t n_padded = n_samples + 2 * PAD;
    int64_t stft_len = (n_padded - N_FFT) / HOP + 1;
    int n_eff = int(std::max<int64_t>(1, std::min(stft_len - 1, n_samples / HOP)));

    mel_stft_kernel<<<n_eff, 256, 0, stream>>>(
        d_samples, int(n_samples), n_eff, d_hann_, d_cos_, d_sin_, d_filters_, d_out);

    int total = N_MELS * n_eff;
    mel_init_max<<<1, 1, 0, stream>>>(d_max_);
    int blk = 256, grd = std::min(128, (total + blk - 1) / blk);
    mel_max_kernel<<<grd, blk, 0, stream>>>(d_out, total, d_max_);
    mel_norm_kernel<<<(total + blk - 1) / blk, blk, 0, stream>>>(d_out, total, d_max_);
    return n_eff;
}

int MelExtractor::compute(const float* h_samples, int64_t n_samples, float* d_out, cudaStream_t stream) {
    if (size_t(n_samples) > cap_samples_) {
        cudaFree(d_samples_);
        cap_samples_ = std::max(size_t(n_samples), size_t(16000 * 35));
        ck(cudaMalloc(&d_samples_, cap_samples_ * 4), "malloc d_samples");
    }
    ck(cudaMemcpyAsync(d_samples_, h_samples, size_t(n_samples) * 4, cudaMemcpyHostToDevice, stream), "cpy samples");
    return compute_device(d_samples_, n_samples, d_out, stream);
}

std::vector<float> MelExtractor::compute_host(const float* h_samples, int64_t n_samples, int& out_frames) {
    int n_est = int(std::max<int64_t>(1, n_samples / HOP));
    float* d_out = nullptr;
    ck(cudaMalloc(&d_out, size_t(N_MELS) * n_est * 4), "malloc d_out");
    out_frames = compute(h_samples, n_samples, d_out, nullptr);
    std::vector<float> res(size_t(N_MELS) * out_frames);
    ck(cudaMemcpy(res.data(), d_out, res.size() * 4, cudaMemcpyDeviceToHost), "cpy mel d2h");
    cudaFree(d_out);
    return res;
}

} // namespace qasr
