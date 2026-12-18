#include "kernels.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace qasr {

void LinearWeight::free() {
    if (w_i8)  { cudaFree(w_i8);  w_i8 = nullptr; }
    if (s_w)   { cudaFree(s_w);   s_w = nullptr; }
    if (w_f16) { cudaFree(w_f16); w_f16 = nullptr; }
    if (bias)  { cudaFree(bias);  bias = nullptr; }
    N = K = 0;
}

void upload_linear(LinearWeight& dst, const GgufTensor& t, int64_t N, int64_t K,
                   bool as_i8, const GgufTensor* bias_t) {
    dst.free();
    dst.N = N;
    dst.K = K;
    dst.use_i8 = as_i8;
    if (as_i8) {
        if ((K & 3) != 0) throw std::runtime_error("INT8 linear K must be multiple of 4: " + t.name);
        std::vector<int8_t> hq;
        std::vector<float> hs;
        tensor_to_row_i8(t, N, K, hq, hs);
        QASR_CHECK_CUDA(cudaMalloc(&dst.w_i8, hq.size()));
        QASR_CHECK_CUDA(cudaMalloc(&dst.s_w, hs.size() * 4));
        QASR_CHECK_CUDA(cudaMemcpy(dst.w_i8, hq.data(), hq.size(), cudaMemcpyHostToDevice));
        QASR_CHECK_CUDA(cudaMemcpy(dst.s_w, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
    } else {
        std::vector<uint16_t> hh;
        tensor_to_f16(t, hh);
        if (int64_t(hh.size()) != N * K) throw std::runtime_error("FP16 linear shape mismatch: " + t.name);
        QASR_CHECK_CUDA(cudaMalloc(&dst.w_f16, hh.size() * 2));
        QASR_CHECK_CUDA(cudaMemcpy(dst.w_f16, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
    }
    if (bias_t) {
        std::vector<float> hb;
        tensor_to_f32(*bias_t, hb);
        if (int64_t(hb.size()) != N) throw std::runtime_error("Bias shape mismatch: " + bias_t->name);
        QASR_CHECK_CUDA(cudaMalloc(&dst.bias, hb.size() * 4));
        QASR_CHECK_CUDA(cudaMemcpy(dst.bias, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
    }
}

void upload_linear_concat(
    LinearWeight& dst,
    const std::vector<const GgufTensor*>& ws,
    const std::vector<int64_t>& Ns,
    int64_t K, bool as_i8,
    const std::vector<const GgufTensor*>& bs
) {
    dst.free();
    int64_t total_N = 0;
    for (int64_t n : Ns) total_N += n;
    dst.N = total_N;
    dst.K = K;
    dst.use_i8 = as_i8;
    if (as_i8) {
        if ((K & 3) != 0) throw std::runtime_error("INT8 concat linear K must be multiple of 4");
        std::vector<int8_t> hq;
        std::vector<float> hs;
        hq.reserve(static_cast<size_t>(total_N * K));
        hs.reserve(static_cast<size_t>(total_N));
        for (size_t i = 0; i < ws.size(); ++i) {
            std::vector<int8_t> q;
            std::vector<float> s;
            tensor_to_row_i8(*ws[i], Ns[i], K, q, s);
            hq.insert(hq.end(), q.begin(), q.end());
            hs.insert(hs.end(), s.begin(), s.end());
        }
        QASR_CHECK_CUDA(cudaMalloc(&dst.w_i8, hq.size()));
        QASR_CHECK_CUDA(cudaMalloc(&dst.s_w, hs.size() * 4));
        QASR_CHECK_CUDA(cudaMemcpy(dst.w_i8, hq.data(), hq.size(), cudaMemcpyHostToDevice));
        QASR_CHECK_CUDA(cudaMemcpy(dst.s_w, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
    } else {
        std::vector<uint16_t> hh;
        hh.reserve(static_cast<size_t>(total_N * K));
        for (size_t i = 0; i < ws.size(); ++i) {
            std::vector<uint16_t> h;
            tensor_to_f16(*ws[i], h);
            if (int64_t(h.size()) != Ns[i] * K) throw std::runtime_error("FP16 concat shape mismatch");
            hh.insert(hh.end(), h.begin(), h.end());
        }
        QASR_CHECK_CUDA(cudaMalloc(&dst.w_f16, hh.size() * 2));
        QASR_CHECK_CUDA(cudaMemcpy(dst.w_f16, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
    }
    if (!bs.empty() && bs[0] != nullptr) {
        std::vector<float> hb;
        hb.reserve(static_cast<size_t>(total_N));
        for (size_t i = 0; i < bs.size(); ++i) {
            std::vector<float> b;
            tensor_to_f32(*bs[i], b);
            hb.insert(hb.end(), b.begin(), b.end());
        }
        QASR_CHECK_CUDA(cudaMalloc(&dst.bias, hb.size() * 4));
        QASR_CHECK_CUDA(cudaMemcpy(dst.bias, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
    }
}

void upload_linear_raw(LinearWeight& dst, const float* w_f32, int64_t N, int64_t K,
                       bool as_i8, const float* bias_f32) {
    dst.free();
    dst.N = N;
    dst.K = K;
    dst.use_i8 = as_i8;
    if (as_i8) {
        if ((K & 3) != 0) throw std::runtime_error("INT8 linear_raw K must be multiple of 4");
        std::vector<int8_t> hq(static_cast<size_t>(N * K));
        std::vector<float> hs(static_cast<size_t>(N));
        quantize_rows_f32_to_i8(w_f32, N, K, hq.data(), hs.data());
        QASR_CHECK_CUDA(cudaMalloc(&dst.w_i8, hq.size()));
        QASR_CHECK_CUDA(cudaMalloc(&dst.s_w, hs.size() * 4));
        QASR_CHECK_CUDA(cudaMemcpy(dst.w_i8, hq.data(), hq.size(), cudaMemcpyHostToDevice));
        QASR_CHECK_CUDA(cudaMemcpy(dst.s_w, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
    } else {
        std::vector<uint16_t> hh(static_cast<size_t>(N * K));
        for (int64_t i = 0; i < N * K; ++i) hh[i] = f32_to_fp16(w_f32[i]);
        QASR_CHECK_CUDA(cudaMalloc(&dst.w_f16, hh.size() * 2));
        QASR_CHECK_CUDA(cudaMemcpy(dst.w_f16, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
    }
    if (bias_f32) {
        QASR_CHECK_CUDA(cudaMalloc(&dst.bias, size_t(N) * 4));
        QASR_CHECK_CUDA(cudaMemcpy(dst.bias, bias_f32, size_t(N) * 4, cudaMemcpyHostToDevice));
    }
}

namespace {

__device__ __forceinline__ float gelu_erf_f(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__global__ void quant_rows_f16_to_i8_k(const half* __restrict__ X, int8_t* __restrict__ Q, float* __restrict__ S, int M, int K) {
    int row = blockIdx.x;
    if (row >= M) return;
    const half* x = X + size_t(row) * K;
    int8_t* q = Q + size_t(row) * K;
    float mx = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        mx = fmaxf(mx, fabsf(__half2float(x[k])));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        mx = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        if (lane == 0) smem[0] = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
    }
    __syncthreads();
    float scale = smem[0];
    float inv = 1.0f / scale;
    if (threadIdx.x == 0) S[row] = scale;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        int v = __float2int_rn(__half2float(x[k]) * inv);
        q[k] = int8_t(max(-127, min(127, v)));
    }
}

__global__ void dequant_i32_to_f16_k(
    const int32_t* __restrict__ Y,
    const float* __restrict__ sx,
    const float* __restrict__ sw,
    const float* __restrict__ bias,
    half* __restrict__ O,
    int M, int N, bool gelu_erf, const half* __restrict__ residual
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(M) * N;
    if (idx >= total) return;
    int m = int(idx / N);
    int n = int(idx % N);
    float v = float(Y[idx]) * sx[m] * sw[n];
    if (bias) v += bias[n];
    if (gelu_erf) v = gelu_erf_f(v);
    if (residual) v += __half2float(residual[idx]);
    O[idx] = __float2half(v);
}

// Fused AuT fc1 epilogue: INT32 dequant + bias + GELU_ERF + dynamic INT8 quant (zero intermediate FP16!)
__global__ void dequant_gelu_quant_i8_k(
    const int32_t* __restrict__ Y,
    const float* __restrict__ sx,
    const float* __restrict__ sw,
    const float* __restrict__ bias,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_s,
    int M, int N
) {
    int m = blockIdx.x;
    if (m >= M) return;
    float s_x = sx[m];
    const int32_t* y_row = Y + size_t(m) * N;
    int8_t* q_row = out_q + size_t(m) * N;

    float mx = 0.0f;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        float v = float(y_row[n]) * s_x * sw[n];
        if (bias) v += bias[n];
        v = gelu_erf_f(v);
        mx = fmaxf(mx, fabsf(v));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        mx = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        if (lane == 0) smem[0] = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
    }
    __syncthreads();
    float scale = smem[0], inv = 1.0f / scale;
    if (threadIdx.x == 0) out_s[m] = scale;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        float v = float(y_row[n]) * s_x * sw[n];
        if (bias) v += bias[n];
        v = gelu_erf_f(v);
        q_row[n] = int8_t(max(-127, min(127, __float2int_rn(v * inv))));
    }
}

__global__ void split_qkv_dequant_f16_k(
    const int32_t* __restrict__ qkv, const float* __restrict__ sx,
    const float* __restrict__ sw, const float* __restrict__ bias,
    half* __restrict__ Q, half* __restrict__ K, half* __restrict__ V,
    int M, int q_dim, int kv_dim
) {
    int total_d = q_dim + 2 * kv_dim;
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(M) * total_d;
    if (idx >= tot) return;
    int m = int(idx / total_d);
    int d = int(idx % total_d);
    float val = float(qkv[idx]) * sx[m] * sw[d];
    if (bias) val += bias[d];
    half h = __float2half(val);
    if (d < q_dim) {
        Q[size_t(m) * q_dim + d] = h;
    } else if (d < q_dim + kv_dim) {
        K[size_t(m) * kv_dim + (d - q_dim)] = h;
    } else {
        V[size_t(m) * kv_dim + (d - q_dim - kv_dim)] = h;
    }
}

__global__ void add_bias_gelu_f16_k(
    half* __restrict__ Y, const float* __restrict__ bias,
    int M, int N, bool gelu_erf, const half* __restrict__ residual
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(M) * N;
    if (idx >= total) return;
    int n = int(idx % N);
    float v = __half2float(Y[idx]);
    if (bias) v += bias[n];
    if (gelu_erf) v = gelu_erf_f(v);
    if (residual) v += __half2float(residual[idx]);
    Y[idx] = __float2half(v);
}

// Fused SwiGLU reading directly from fused [M, 2*N] gate_up INT32!
__global__ void swiglu_fused_i32_to_i8_k(
    const int32_t* __restrict__ gate_up, const float* __restrict__ sw,
    const float* __restrict__ sx,
    int8_t* __restrict__ out_q, float* __restrict__ out_s,
    int M, int N
) {
    int m = blockIdx.x;
    if (m >= M) return;
    float s_x = sx[m];
    const int32_t* g_row = gate_up + size_t(m) * (2 * N);
    const int32_t* u_row = g_row + N;
    const float* sw_g = sw;
    const float* sw_u = sw + N;
    int8_t* q_row = out_q + size_t(m) * N;

    float mx = 0.0f;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        float g = float(g_row[n]) * s_x * sw_g[n];
        float u = float(u_row[n]) * s_x * sw_u[n];
        float v = silu_f(g) * u;
        mx = fmaxf(mx, fabsf(v));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        mx = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        if (lane == 0) smem[0] = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
    }
    __syncthreads();
    float scale = smem[0], inv = 1.0f / scale;
    if (threadIdx.x == 0) out_s[m] = scale;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        float g = float(g_row[n]) * s_x * sw_g[n];
        float u = float(u_row[n]) * s_x * sw_u[n];
        q_row[n] = int8_t(max(-127, min(127, __float2int_rn(silu_f(g) * u * inv))));
    }
}

__global__ void swiglu_i32_to_i8_k(
    const int32_t* __restrict__ gate, const float* __restrict__ sw_g,
    const int32_t* __restrict__ up,   const float* __restrict__ sw_u,
    const float* __restrict__ sx,
    int8_t* __restrict__ out_q, float* __restrict__ out_s,
    int M, int N
) {
    int m = blockIdx.x;
    if (m >= M) return;
    float s_x = sx[m];
    const int32_t* g_row = gate + size_t(m) * N;
    const int32_t* u_row = up   + size_t(m) * N;
    int8_t* q_row = out_q + size_t(m) * N;
    float mx = 0.0f;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        float v = silu_f(float(g_row[n]) * s_x * sw_g[n]) * (float(u_row[n]) * s_x * sw_u[n]);
        mx = fmaxf(mx, fabsf(v));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        mx = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        if (lane == 0) smem[0] = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
    }
    __syncthreads();
    float scale = smem[0], inv = 1.0f / scale;
    if (threadIdx.x == 0) out_s[m] = scale;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        float v = silu_f(float(g_row[n]) * s_x * sw_g[n]) * (float(u_row[n]) * s_x * sw_u[n]);
        q_row[n] = int8_t(max(-127, min(127, __float2int_rn(v * inv))));
    }
}

__global__ void swiglu_f16_k(const half* __restrict__ gate, const half* __restrict__ up, half* __restrict__ out, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = __float2half(silu_f(__half2float(gate[i])) * __half2float(up[i]));
}

__global__ void layernorm_f16_k(const half* __restrict__ X, const float* __restrict__ W, const float* __restrict__ B,
                                half* __restrict__ O, int M, int D, float eps) {
    int m = blockIdx.x;
    if (m >= M) return;
    const half* x = X + size_t(m) * D;
    half* o = O + size_t(m) * D;
    float sum = 0.0f, sum2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __half2float(x[d]); sum += v; sum2 += v * v;
    }
    for (int s = 16; s > 0; s >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, s);
        sum2 += __shfl_xor_sync(0xffffffff, sum2, s);
    }
    __shared__ float sm[32], sm2[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { sm[wid] = sum; sm2[wid] = sum2; }
    __syncthreads();
    if (wid == 0) {
        sum  = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        sum2 = (lane < (blockDim.x >> 5)) ? sm2[lane] : 0.0f;
        for (int s = 16; s > 0; s >>= 1) {
            sum += __shfl_xor_sync(0xffffffff, sum, s);
            sum2 += __shfl_xor_sync(0xffffffff, sum2, s);
        }
        if (lane == 0) {
            float mean = sum / float(D);
            sm[0] = mean;
            sm2[0] = rsqrtf(fmaxf(0.0f, sum2 / float(D) - mean * mean) + eps);
        }
    }
    __syncthreads();
    float mean = sm[0], rstd = sm2[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        o[d] = __float2half((__half2float(x[d]) - mean) * rstd * W[d] + B[d]);
    }
}

__global__ void layernorm_f16_to_i8_k(const half* __restrict__ X, const float* __restrict__ W, const float* __restrict__ B,
                                      int8_t* __restrict__ Oq, float* __restrict__ Os, int M, int D, float eps) {
    int m = blockIdx.x;
    if (m >= M) return;
    const half* x = X + size_t(m) * D;
    int8_t* oq = Oq + size_t(m) * D;
    float sum = 0.0f, sum2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __half2float(x[d]); sum += v; sum2 += v * v;
    }
    for (int s = 16; s > 0; s >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, s);
        sum2 += __shfl_xor_sync(0xffffffff, sum2, s);
    }
    __shared__ float sm[32], sm2[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { sm[wid] = sum; sm2[wid] = sum2; }
    __syncthreads();
    if (wid == 0) {
        sum  = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        sum2 = (lane < (blockDim.x >> 5)) ? sm2[lane] : 0.0f;
        for (int s = 16; s > 0; s >>= 1) {
            sum += __shfl_xor_sync(0xffffffff, sum, s);
            sum2 += __shfl_xor_sync(0xffffffff, sum2, s);
        }
        if (lane == 0) {
            float mean = sum / float(D);
            sm[0] = mean;
            sm2[0] = rsqrtf(fmaxf(0.0f, sum2 / float(D) - mean * mean) + eps);
        }
    }
    __syncthreads();
    float mean = sm[0], rstd = sm2[0];
    float mx = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        mx = fmaxf(mx, fabsf((__half2float(x[d]) - mean) * rstd * W[d] + B[d]));
    }
    for (int s = 16; s > 0; s >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, s));
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        mx = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int s = 16; s > 0; s >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, s));
        if (lane == 0) sm[0] = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
    }
    __syncthreads();
    float scale = sm[0], inv = 1.0f / scale;
    if (threadIdx.x == 0) Os[m] = scale;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = (__half2float(x[d]) - mean) * rstd * W[d] + B[d];
        oq[d] = int8_t(max(-127, min(127, __float2int_rn(v * inv))));
    }
}

__global__ void rmsnorm_f16_k(const half* __restrict__ X, const float* __restrict__ W, half* __restrict__ O, int M, int D, float eps) {
    int m = blockIdx.x;
    if (m >= M) return;
    const half* x = X + size_t(m) * D;
    half* o = O + size_t(m) * D;
    float sum2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __half2float(x[d]); sum2 += v * v;
    }
    for (int s = 16; s > 0; s >>= 1) sum2 += __shfl_xor_sync(0xffffffff, sum2, s);
    __shared__ float sm[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = sum2;
    __syncthreads();
    if (wid == 0) {
        sum2 = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int s = 16; s > 0; s >>= 1) sum2 += __shfl_xor_sync(0xffffffff, sum2, s);
        if (lane == 0) sm[0] = rsqrtf(sum2 / float(D) + eps);
    }
    __syncthreads();
    float rstd = sm[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) o[d] = __float2half(__half2float(x[d]) * rstd * W[d]);
}

__global__ void rmsnorm_f16_to_i8_k(const half* __restrict__ X, const float* __restrict__ W,
                                    int8_t* __restrict__ Oq, float* __restrict__ Os, int M, int D, float eps) {
    int m = blockIdx.x;
    if (m >= M) return;
    const half* x = X + size_t(m) * D;
    int8_t* oq = Oq + size_t(m) * D;
    float sum2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __half2float(x[d]); sum2 += v * v;
    }
    for (int s = 16; s > 0; s >>= 1) sum2 += __shfl_xor_sync(0xffffffff, sum2, s);
    __shared__ float sm[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = sum2;
    __syncthreads();
    if (wid == 0) {
        sum2 = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int s = 16; s > 0; s >>= 1) sum2 += __shfl_xor_sync(0xffffffff, sum2, s);
        if (lane == 0) sm[0] = rsqrtf(sum2 / float(D) + eps);
    }
    __syncthreads();
    float rstd = sm[0];
    float mx = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        mx = fmaxf(mx, fabsf(__half2float(x[d]) * rstd * W[d]));
    }
    for (int s = 16; s > 0; s >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, s));
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        mx = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int s = 16; s > 0; s >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, s));
        if (lane == 0) sm[0] = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
    }
    __syncthreads();
    float scale = sm[0], inv = 1.0f / scale;
    if (threadIdx.x == 0) Os[m] = scale;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        oq[d] = int8_t(max(-127, min(127, __float2int_rn(__half2float(x[d]) * rstd * W[d] * inv))));
    }
}

__global__ void im2col_nhwc_f16_k(const half* __restrict__ in, half* __restrict__ col,
                                  int batch, int C, int H, int W, int Ho, int Wo) {
    int total = batch * Ho * Wo;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int wo = idx % Wo; int tmp = idx / Wo; int ho = tmp % Ho; int n = tmp / Ho;
    int hb = ho * 2 - 1, wb = wo * 2 - 1;
    half* out_row = col + size_t(idx) * (9 * C);
    const half* in_n = in + size_t(n) * H * W * C;
    for (int kh = 0; kh < 3; ++kh) {
        int hi = hb + kh;
        for (int kw = 0; kw < 3; ++kw) {
            int wi = wb + kw;
            half* dst = out_row + (kh * 3 + kw) * C;
            if (hi >= 0 && hi < H && wi >= 0 && wi < W) {
                const half* src = in_n + (size_t(hi) * W + wi) * C;
                for (int c = 0; c < C; ++c) dst[c] = src[c];
            } else {
                for (int c = 0; c < C; ++c) dst[c] = __float2half(0.0f);
            }
        }
    }
}

__global__ void im2col_nhwc_i8_k(const int8_t* __restrict__ in, int8_t* __restrict__ col,
                                 int batch, int C, int H, int W, int Ho, int Wo) {
    int C16 = C / 16;
    int total_vec = batch * Ho * Wo * C16;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_vec) return;
    int c16 = tid % C16; int idx = tid / C16;
    int wo = idx % Wo; int tmp = idx / Wo; int ho = tmp % Ho; int n = tmp / Ho;
    int hb = ho * 2 - 1, wb = wo * 2 - 1;
    int8_t* out_row = col + size_t(idx) * (9 * C);
    const int4* in_n = reinterpret_cast<const int4*>(in + size_t(n) * H * W * C);
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        int hi = hb + kh;
        #pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            int wi = wb + kw;
            int4 v = make_int4(0, 0, 0, 0);
            if (hi >= 0 && hi < H && wi >= 0 && wi < W) {
                v = in_n[(size_t(hi) * W + wi) * C16 + c16];
            }
            reinterpret_cast<int4*>(out_row + (kh * 3 + kw) * C)[c16] = v;
        }
    }
}

__global__ void init_zero_f32(float* p) { if (threadIdx.x == 0) *p = 0.0f; }

__global__ void tensor_absmax_f16(const half* __restrict__ x, int64_t n, float* __restrict__ out_max) {
    float mx = 0.0f;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(blockDim.x) * gridDim.x) {
        mx = fmaxf(mx, fabsf(__half2float(x[i])));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        mx = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        if (lane == 0) {
            int* addr = reinterpret_cast<int*>(out_max);
            int old = *addr, assumed;
            do {
                assumed = old;
                if (__int_as_float(assumed) >= mx) break;
                old = atomicCAS(addr, assumed, __float_as_int(mx));
            } while (assumed != old);
        }
    }
}

__global__ void finish_scale_div127(float* s) {
    if (threadIdx.x == 0) *s = (*s > 0.0f) ? (*s / 127.0f) : 1.0f;
}

__global__ void quant_tensor_apply_f16_to_i8(const half* __restrict__ x, int8_t* __restrict__ q,
                                             const float* __restrict__ s, int64_t n) {
    float inv = 1.0f / (*s);
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) q[i] = int8_t(max(-127, min(127, __float2int_rn(__half2float(x[i]) * inv))));
}

__global__ void dequant_conv_i32_to_f16_k(const int32_t* __restrict__ y, const float* __restrict__ sx,
                                          const float* __restrict__ sw, const float* __restrict__ bias,
                                          half* __restrict__ out, int M, int Co, bool gelu_erf) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(M) * Co;
    if (idx >= total) return;
    int c = int(idx % Co);
    float v = float(y[idx]) * (*sx) * sw[c];
    if (bias) v += bias[c];
    if (gelu_erf) v = gelu_erf_f(v);
    out[idx] = __float2half(v);
}

__global__ void argmax_rows_i32_k(const int32_t* __restrict__ logits, const float* __restrict__ sw,
                                  int32_t* __restrict__ out_ids, int M, int N) {
    int m = blockIdx.x;
    if (m >= M) return;
    const int32_t* row = logits + size_t(m) * N;
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        float v = float(row[n]) * (sw ? sw[n] : 1.0f);
        if (v > best_v) { best_v = v; best_i = n; }
    }
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[threadIdx.x] = best_v; si[threadIdx.x] = best_i;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (sv[threadIdx.x + stride] > sv[threadIdx.x] ||
                (sv[threadIdx.x + stride] == sv[threadIdx.x] && si[threadIdx.x + stride] < si[threadIdx.x])) {
                sv[threadIdx.x] = sv[threadIdx.x + stride];
                si[threadIdx.x] = si[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out_ids[m] = si[0];
}

__global__ void argmax_rows_f16_k(const half* __restrict__ logits, int32_t* __restrict__ out_ids, int M, int N) {
    int m = blockIdx.x;
    if (m >= M) return;
    const half* row = logits + size_t(m) * N;
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        float v = __half2float(row[n]);
        if (v > best_v) { best_v = v; best_i = n; }
    }
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[threadIdx.x] = best_v; si[threadIdx.x] = best_i;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (sv[threadIdx.x + stride] > sv[threadIdx.x] ||
                (sv[threadIdx.x + stride] == sv[threadIdx.x] && si[threadIdx.x + stride] < si[threadIdx.x])) {
                sv[threadIdx.x] = sv[threadIdx.x + stride];
                si[threadIdx.x] = si[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out_ids[m] = si[0];
}

__global__ void window_attn_f16_k(
    const half* __restrict__ Q, const half* __restrict__ K, const half* __restrict__ V,
    half* __restrict__ O,
    const int* __restrict__ cu_seqlens,
    int n_windows, int n_heads, int head_dim, float scale
) {
    int win = blockIdx.x;
    int h = blockIdx.y;
    if (win >= n_windows || h >= n_heads) return;
    int start = cu_seqlens[win];
    int len = cu_seqlens[win + 1] - start;
    int stride = n_heads * head_dim;

    extern __shared__ half s_half[];
    half* sK = s_half;
    half* sV = sK + 104 * head_dim;

    for (int t = threadIdx.y; t < len; t += blockDim.y) {
        const half* kp = K + size_t(start + t) * stride + h * head_dim;
        const half* vp = V + size_t(start + t) * stride + h * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            sK[t * head_dim + d] = kp[d];
            sV[t * head_dim + d] = vp[d];
        }
    }
    __syncthreads();

    int lane = threadIdx.x;
    for (int qi = threadIdx.y; qi < len; qi += blockDim.y) {
        const half* qp = Q + size_t(start + qi) * stride + h * head_dim;
        float q0 = __half2float(qp[lane]) * scale;
        float q1 = __half2float(qp[lane + 32]) * scale;
        float m_i = -1e30f, l_i = 0.0f, o0 = 0.0f, o1 = 0.0f;
        for (int kj = 0; kj < len; ++kj) {
            const half* kp = sK + kj * head_dim;
            float dot = q0 * __half2float(kp[lane]) + q1 * __half2float(kp[lane + 32]);
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
            float m_new = fmaxf(m_i, dot);
            float alpha = __expf(m_i - m_new);
            float p = __expf(dot - m_new);
            const half* vp = sV + kj * head_dim;
            o0 = o0 * alpha + p * __half2float(vp[lane]);
            o1 = o1 * alpha + p * __half2float(vp[lane + 32]);
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
        float inv_l = 1.0f / l_i;
        half* op = O + size_t(start + qi) * stride + h * head_dim;
        op[lane] = __float2half(o0 * inv_l);
        op[lane + 32] = __float2half(o1 * inv_l);
    }
}

__global__ void qk_norm_rope_f16_k(
    half* __restrict__ Q, half* __restrict__ K,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const int* __restrict__ positions,
    int total_tokens, int n_heads_q, int n_heads_kv, int head_dim,
    float eps, float rope_theta
) {
    int tok = blockIdx.x;
    int h = blockIdx.y;
    if (tok >= total_tokens || h >= n_heads_q + n_heads_kv) return;
    bool is_q = (h < n_heads_q);
    int hi = is_q ? h : (h - n_heads_q);
    int nh = is_q ? n_heads_q : n_heads_kv;
    half* vec = (is_q ? Q : K) + size_t(tok) * (nh * head_dim) + hi * head_dim;
    const float* nw = is_q ? q_norm_w : k_norm_w;

    int lane = threadIdx.x;
    float x0 = __half2float(vec[lane]);
    float x1 = __half2float(vec[lane + 32]);
    float y0 = __half2float(vec[lane + 64]);
    float y1 = __half2float(vec[lane + 96]);
    float sum2 = x0 * x0 + x1 * x1 + y0 * y0 + y1 * y1;
    for (int o = 16; o > 0; o >>= 1) sum2 += __shfl_xor_sync(0xffffffff, sum2, o);
    float rstd = rsqrtf(sum2 / float(head_dim) + eps);
    x0 = x0 * rstd * nw[lane];      x1 = x1 * rstd * nw[lane + 32];
    y0 = y0 * rstd * nw[lane + 64]; y1 = y1 * rstd * nw[lane + 96];

    float pos = float(positions[tok]);
    float c0, s0, c1, s1;
    __sincosf(pos * powf(rope_theta, -float(2 * lane) / float(head_dim)), &s0, &c0);
    __sincosf(pos * powf(rope_theta, -float(2 * (lane + 32)) / float(head_dim)), &s1, &c1);
    vec[lane]      = __float2half(x0 * c0 - y0 * s0);
    vec[lane + 32] = __float2half(x1 * c1 - y1 * s1);
    vec[lane + 64] = __float2half(y0 * c0 + x0 * s0);
    vec[lane + 96] = __float2half(y1 * c1 + x1 * s1);
}

__global__ void embed_lookup_i8_k(const int8_t* __restrict__ emb, const float* __restrict__ s,
                                  const int32_t* __restrict__ ids, half* __restrict__ out, int M, int D) {
    int m = blockIdx.x;
    if (m >= M) return;
    int32_t id = ids[m];
    const int8_t* src = emb + size_t(id) * D;
    float sc = s[id];
    half* dst = out + size_t(m) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = __float2half(float(src[d]) * sc);
}

__global__ void embed_lookup_f16_k(const half* __restrict__ emb, const int32_t* __restrict__ ids,
                                   half* __restrict__ out, int M, int D) {
    int m = blockIdx.x;
    if (m >= M) return;
    const half* src = emb + size_t(ids[m]) * D;
    half* dst = out + size_t(m) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}

__global__ void copy_rows_f16_k(const half* __restrict__ src, half* __restrict__ dst, int rows, int D) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(rows) * D;
    if (i < tot) dst[i] = src[i];
}

__global__ void gather_rows_f16_k(const half* __restrict__ src, const int* __restrict__ indices,
                                  half* __restrict__ dst, int count, int D) {
    int m = blockIdx.x;
    if (m >= count) return;
    const half* sp = src + size_t(indices[m]) * D;
    half* dp = dst + size_t(m) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dp[d] = sp[d];
}

__global__ void kv_write_paged_i8_k(
    const half* __restrict__ K, const half* __restrict__ V,
    int8_t* __restrict__ k_cache, half* __restrict__ k_scale,
    int8_t* __restrict__ v_cache, half* __restrict__ v_scale,
    const int* __restrict__ slot_pages, const int* __restrict__ slot_offsets,
    int num_tokens, int page_size, int H_kv, int D
) {
    int tok = blockIdx.x, h = blockIdx.y;
    if (tok >= num_tokens || h >= H_kv) return;
    int pg = slot_pages[tok], off = slot_offsets[tok];
    int lane = threadIdx.x;
    size_t src_base = size_t(tok) * (H_kv * D) + h * D;
    size_t dst_idx = (size_t(pg) * page_size + off) * H_kv + h;
    size_t dst_base = dst_idx * D;

    auto write_vec = [&](const half* src, int8_t* dst, half* sc_out) {
        float v0 = __half2float(src[lane]);
        float v1 = __half2float(src[lane + 32]);
        float v2 = __half2float(src[lane + 64]);
        float v3 = __half2float(src[lane + 96]);
        float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        for (int s = 16; s > 0; s >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, s));
        float sc = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
        float inv = 1.0f / sc;
        if (lane == 0) sc_out[dst_idx] = __float2half(sc);
        dst[lane]      = int8_t(max(-127, min(127, __float2int_rn(v0 * inv))));
        dst[lane + 32] = int8_t(max(-127, min(127, __float2int_rn(v1 * inv))));
        dst[lane + 64] = int8_t(max(-127, min(127, __float2int_rn(v2 * inv))));
        dst[lane + 96] = int8_t(max(-127, min(127, __float2int_rn(v3 * inv))));
    };
    write_vec(K + src_base, k_cache + dst_base, k_scale);
    write_vec(V + src_base, v_cache + dst_base, v_scale);
}

// Tiled shared-memory causal FlashAttention over paged INT8 KV cache.
// Br=8 warps (8 queries per block) share Bc=16 KV tile loaded once into shared mem!
// Cuts KV global memory reads by up to 8x vs non-tiled!
constexpr int FA_BR = 8;
constexpr int FA_BC = 16;

__global__ void prefill_attn_paged_i8_tiled_k(
    const half* __restrict__ Q,
    const int8_t* __restrict__ k_cache, const half* __restrict__ k_scale,
    const int8_t* __restrict__ v_cache, const half* __restrict__ v_scale,
    const int* __restrict__ page_table, int max_pages_per_seq,
    const int* __restrict__ cu_q, const int* __restrict__ seq_lens,
    half* __restrict__ O,
    int B, int page_size, int H_q, int H_kv, int D, float scale
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int q_tile_start = blockIdx.z * FA_BR;
    if (b >= B || h >= H_q) return;

    int q_start = cu_q[b];
    int q_len = cu_q[b + 1] - q_start;
    if (q_tile_start >= q_len) return;

    int total_len = seq_lens[b];
    int prefix_len = total_len - q_len;
    int h_kv = h / (H_q / H_kv);
    int lane = threadIdx.x; // 0..31
    int wid  = threadIdx.y; // 0..FA_BR-1
    int qi = q_tile_start + wid;
    bool valid_q = (qi < q_len);
    int my_limit = valid_q ? (prefix_len + qi + 1) : 0;
    int max_limit = min(total_len, prefix_len + q_tile_start + FA_BR);

    float q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    if (valid_q) {
        const half* qp = Q + size_t(q_start + qi) * (H_q * D) + h * D;
        q0 = __half2float(qp[lane]) * scale;
        q1 = __half2float(qp[lane + 32]) * scale;
        q2 = __half2float(qp[lane + 64]) * scale;
        q3 = __half2float(qp[lane + 96]) * scale;
    }

    float m_i = -1e30f, l_i = 0.0f;
    float o0 = 0, o1 = 0, o2 = 0, o3 = 0;

    // Shared memory: sK[FA_BC][128] int8 (2KB), sV[FA_BC][128] int8 (2KB), sKs[FA_BC] float, sVs[FA_BC] float
    __shared__ int8_t sK[FA_BC][128];
    __shared__ int8_t sV[FA_BC][128];
    __shared__ float  sKs[FA_BC];
    __shared__ float  sVs[FA_BC];

    const int* pt = page_table + size_t(b) * max_pages_per_seq;
    for (int t0 = 0; t0 < max_limit; t0 += FA_BC) {
        int tile_len = min(FA_BC, max_limit - t0);
        // Cooperatively load KV tile (8 warps load 16 rows -> 2 rows/warp)
        for (int r = wid; r < tile_len; r += FA_BR) {
            int t = t0 + r;
            int pg = pt[t / page_size];
            int off = t % page_size;
            size_t kv_idx = (size_t(pg) * page_size + off) * H_kv + h_kv;
            size_t kv_base = kv_idx * D;
            sK[r][lane]      = k_cache[kv_base + lane];
            sK[r][lane + 32] = k_cache[kv_base + lane + 32];
            sK[r][lane + 64] = k_cache[kv_base + lane + 64];
            sK[r][lane + 96] = k_cache[kv_base + lane + 96];
            sV[r][lane]      = v_cache[kv_base + lane];
            sV[r][lane + 32] = v_cache[kv_base + lane + 32];
            sV[r][lane + 64] = v_cache[kv_base + lane + 64];
            sV[r][lane + 96] = v_cache[kv_base + lane + 96];
            if (lane == 0) {
                sKs[r] = __half2float(k_scale[kv_idx]);
                sVs[r] = __half2float(v_scale[kv_idx]);
            }
        }
        __syncthreads();

        if (valid_q && t0 < my_limit) {
            int r_end = min(tile_len, my_limit - t0);
            for (int r = 0; r < r_end; ++r) {
                float dot = (q0 * float(sK[r][lane]) + q1 * float(sK[r][lane + 32]) +
                             q2 * float(sK[r][lane + 64]) + q3 * float(sK[r][lane + 96])) * sKs[r];
                for (int s = 16; s > 0; s >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, s);
                float m_new = fmaxf(m_i, dot);
                float alpha = __expf(m_i - m_new);
                float p = __expf(dot - m_new);
                float pvs = p * sVs[r];
                o0 = o0 * alpha + pvs * float(sV[r][lane]);
                o1 = o1 * alpha + pvs * float(sV[r][lane + 32]);
                o2 = o2 * alpha + pvs * float(sV[r][lane + 64]);
                o3 = o3 * alpha + pvs * float(sV[r][lane + 96]);
                l_i = l_i * alpha + p;
                m_i = m_new;
            }
        }
        __syncthreads();
    }
    if (valid_q) {
        float inv_l = 1.0f / l_i;
        half* op = O + size_t(q_start + qi) * (H_q * D) + h * D;
        op[lane]      = __float2half(o0 * inv_l);
        op[lane + 32] = __float2half(o1 * inv_l);
        op[lane + 64] = __float2half(o2 * inv_l);
        op[lane + 96] = __float2half(o3 * inv_l);
    }
}

// Tiled causal FlashAttention over contiguous FP16 K/V (for non-autoregressive ForcedAligner!)
__global__ void causal_attn_contig_f16_tiled_k(
    const half* __restrict__ Q, const half* __restrict__ K, const half* __restrict__ V,
    half* __restrict__ O, const int* __restrict__ cu_q,
    int B, int H_q, int H_kv, int D, float scale
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int q_tile_start = blockIdx.z * FA_BR;
    if (b >= B || h >= H_q) return;

    int q_start = cu_q[b];
    int q_len = cu_q[b + 1] - q_start;
    if (q_tile_start >= q_len) return;

    int h_kv = h / (H_q / H_kv);
    int lane = threadIdx.x;
    int wid  = threadIdx.y;
    int qi = q_tile_start + wid;
    bool valid_q = (qi < q_len);
    int my_limit = valid_q ? (qi + 1) : 0;
    int max_limit = min(q_len, q_tile_start + FA_BR);

    float q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    if (valid_q) {
        const half* qp = Q + size_t(q_start + qi) * (H_q * D) + h * D;
        q0 = __half2float(qp[lane]) * scale;
        q1 = __half2float(qp[lane + 32]) * scale;
        q2 = __half2float(qp[lane + 64]) * scale;
        q3 = __half2float(qp[lane + 96]) * scale;
    }

    float m_i = -1e30f, l_i = 0.0f;
    float o0 = 0, o1 = 0, o2 = 0, o3 = 0;
    __shared__ half sK[FA_BC][128];
    __shared__ half sV[FA_BC][128];
    int kv_stride = H_kv * D;

    for (int t0 = 0; t0 < max_limit; t0 += FA_BC) {
        int tile_len = min(FA_BC, max_limit - t0);
        for (int r = wid; r < tile_len; r += FA_BR) {
            const half* kp = K + size_t(q_start + t0 + r) * kv_stride + h_kv * D;
            const half* vp = V + size_t(q_start + t0 + r) * kv_stride + h_kv * D;
            sK[r][lane]      = kp[lane];
            sK[r][lane + 32] = kp[lane + 32];
            sK[r][lane + 64] = kp[lane + 64];
            sK[r][lane + 96] = kp[lane + 96];
            sV[r][lane]      = vp[lane];
            sV[r][lane + 32] = vp[lane + 32];
            sV[r][lane + 64] = vp[lane + 64];
            sV[r][lane + 96] = vp[lane + 96];
        }
        __syncthreads();

        if (valid_q && t0 < my_limit) {
            int r_end = min(tile_len, my_limit - t0);
            for (int r = 0; r < r_end; ++r) {
                float dot = q0 * __half2float(sK[r][lane]) + q1 * __half2float(sK[r][lane + 32]) +
                            q2 * __half2float(sK[r][lane + 64]) + q3 * __half2float(sK[r][lane + 96]);
                for (int s = 16; s > 0; s >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, s);
                float m_new = fmaxf(m_i, dot);
                float alpha = __expf(m_i - m_new);
                float p = __expf(dot - m_new);
                o0 = o0 * alpha + p * __half2float(sV[r][lane]);
                o1 = o1 * alpha + p * __half2float(sV[r][lane + 32]);
                o2 = o2 * alpha + p * __half2float(sV[r][lane + 64]);
                o3 = o3 * alpha + p * __half2float(sV[r][lane + 96]);
                l_i = l_i * alpha + p;
                m_i = m_new;
            }
        }
        __syncthreads();
    }
    if (valid_q) {
        float inv_l = 1.0f / l_i;
        half* op = O + size_t(q_start + qi) * (H_q * D) + h * D;
        op[lane]      = __float2half(o0 * inv_l);
        op[lane + 32] = __float2half(o1 * inv_l);
        op[lane + 64] = __float2half(o2 * inv_l);
        op[lane + 96] = __float2half(o3 * inv_l);
    }
}

// GQA 2:1 Shared-KV decode attention: 1 warp per (batch b, kv_head h_kv) computes BOTH Q heads
// (2*h_kv and 2*h_kv+1) in a SINGLE pass over paged INT8 KV -> HALVES decode attention HBM bandwidth!
__global__ void decode_attn_paged_i8_gqa2_k(
    const half* __restrict__ Q,
    const int8_t* __restrict__ k_cache, const half* __restrict__ k_scale,
    const int8_t* __restrict__ v_cache, const half* __restrict__ v_scale,
    const int* __restrict__ page_table, int max_pages_per_seq,
    const int* __restrict__ seq_lens,
    half* __restrict__ O,
    int B, int page_size, int H_q, int H_kv, int D, float scale
) {
    int b = blockIdx.x;
    int h_kv = blockIdx.y;
    if (b >= B || h_kv >= H_kv) return;
    int kv_len = seq_lens[b];
    if (kv_len <= 0) return;

    int lane = threadIdx.x;
    const half* qa = Q + size_t(b) * (H_q * D) + (2 * h_kv) * D;
    const half* qb = qa + D;
    float qa0 = __half2float(qa[lane]) * scale, qa1 = __half2float(qa[lane + 32]) * scale;
    float qa2 = __half2float(qa[lane + 64]) * scale, qa3 = __half2float(qa[lane + 96]) * scale;
    float qb0 = __half2float(qb[lane]) * scale, qb1 = __half2float(qb[lane + 32]) * scale;
    float qb2 = __half2float(qb[lane + 64]) * scale, qb3 = __half2float(qb[lane + 96]) * scale;

    float ma = -1e30f, la = 0.0f, oa0 = 0, oa1 = 0, oa2 = 0, oa3 = 0;
    float mb = -1e30f, lb = 0.0f, ob0 = 0, ob1 = 0, ob2 = 0, ob3 = 0;
    const int* pt = page_table + size_t(b) * max_pages_per_seq;

    for (int t = 0; t < kv_len; ++t) {
        int pg = pt[t / page_size];
        int off = t % page_size;
        size_t kv_idx = (size_t(pg) * page_size + off) * H_kv + h_kv;
        size_t kv_base = kv_idx * D;
        float ks = __half2float(k_scale[kv_idx]);
        float vs = __half2float(v_scale[kv_idx]);
        const int8_t* kp = k_cache + kv_base;
        const int8_t* vp = v_cache + kv_base;
        float k0 = float(kp[lane]), k1 = float(kp[lane + 32]);
        float k2 = float(kp[lane + 64]), k3 = float(kp[lane + 96]);
        float v0 = float(vp[lane]) * vs, v1 = float(vp[lane + 32]) * vs;
        float v2 = float(vp[lane + 64]) * vs, v3 = float(vp[lane + 96]) * vs;

        float da = (qa0 * k0 + qa1 * k1 + qa2 * k2 + qa3 * k3) * ks;
        float db = (qb0 * k0 + qb1 * k1 + qb2 * k2 + qb3 * k3) * ks;
        for (int s = 16; s > 0; s >>= 1) {
            da += __shfl_xor_sync(0xffffffff, da, s);
            db += __shfl_xor_sync(0xffffffff, db, s);
        }
        float ma_n = fmaxf(ma, da), aa = __expf(ma - ma_n), pa = __expf(da - ma_n);
        oa0 = oa0 * aa + pa * v0; oa1 = oa1 * aa + pa * v1;
        oa2 = oa2 * aa + pa * v2; oa3 = oa3 * aa + pa * v3;
        la = la * aa + pa; ma = ma_n;

        float mb_n = fmaxf(mb, db), ab = __expf(mb - mb_n), pb = __expf(db - mb_n);
        ob0 = ob0 * ab + pb * v0; ob1 = ob1 * ab + pb * v1;
        ob2 = ob2 * ab + pb * v2; ob3 = ob3 * ab + pb * v3;
        lb = lb * ab + pb; mb = mb_n;
    }
    float ila = 1.0f / la, ilb = 1.0f / lb;
    half* oa = O + size_t(b) * (H_q * D) + (2 * h_kv) * D;
    half* ob = oa + D;
    oa[lane] = __float2half(oa0 * ila); oa[lane + 32] = __float2half(oa1 * ila);
    oa[lane + 64] = __float2half(oa2 * ila); oa[lane + 96] = __float2half(oa3 * ila);
    ob[lane] = __float2half(ob0 * ilb); ob[lane + 32] = __float2half(ob1 * ilb);
    ob[lane + 64] = __float2half(ob2 * ilb); ob[lane + 96] = __float2half(ob3 * ilb);
}

} // namespace

// ---- Host launchers ----

void launch_quant_rows_f16_to_i8(const half* x, int8_t* q, float* s, int M, int K, cudaStream_t stream) {
    if (M <= 0) return;
    quant_rows_f16_to_i8_k<<<M, 256, 0, stream>>>(x, q, s, M, K);
}
void launch_dequant_i32_to_f16(const int32_t* y, const float* sx, const float* sw, const float* bias,
                               half* out, int M, int N, bool gelu_erf, const half* residual, cudaStream_t stream) {
    size_t tot = size_t(M) * N;
    if (!tot) return;
    dequant_i32_to_f16_k<<<int((tot + 255) / 256), 256, 0, stream>>>(y, sx, sw, bias, out, M, N, gelu_erf, residual);
}
void launch_dequant_gelu_quant_i8(const int32_t* y, const float* sx, const float* sw, const float* bias,
                                  int8_t* out_q, float* out_s, int M, int N, cudaStream_t stream) {
    if (M <= 0) return;
    dequant_gelu_quant_i8_k<<<M, 256, 0, stream>>>(y, sx, sw, bias, out_q, out_s, M, N);
}
void launch_add_bias_gelu_f16(half* y, const float* bias, int M, int N, bool gelu_erf, const half* residual, cudaStream_t stream) {
    size_t tot = size_t(M) * N;
    if (!tot) return;
    add_bias_gelu_f16_k<<<int((tot + 255) / 256), 256, 0, stream>>>(y, bias, M, N, gelu_erf, residual);
}
void launch_split_qkv_dequant_f16(const int32_t* qkv_i32, const float* sx, const float* sw, const float* bias,
                                  half* Q, half* K, half* V, int M, int q_dim, int kv_dim, cudaStream_t stream) {
    size_t tot = size_t(M) * (q_dim + 2 * kv_dim);
    if (!tot) return;
    split_qkv_dequant_f16_k<<<int((tot + 255) / 256), 256, 0, stream>>>(qkv_i32, sx, sw, bias, Q, K, V, M, q_dim, kv_dim);
}
void launch_swiglu_fused_i32_to_i8(const int32_t* gate_up, const float* sw, const float* sx,
                                   int8_t* out_q, float* out_s, int M, int N, cudaStream_t stream) {
    if (M <= 0) return;
    swiglu_fused_i32_to_i8_k<<<M, 256, 0, stream>>>(gate_up, sw, sx, out_q, out_s, M, N);
}
void launch_swiglu_i32_to_i8(const int32_t* gate, const float* sw_g, const int32_t* up, const float* sw_u,
                             const float* sx, int8_t* out_q, float* out_s, int M, int N, cudaStream_t stream) {
    if (M <= 0) return;
    swiglu_i32_to_i8_k<<<M, 256, 0, stream>>>(gate, sw_g, up, sw_u, sx, out_q, out_s, M, N);
}
void launch_swiglu_f16(const half* gate, const half* up, half* out, int total, cudaStream_t stream) {
    if (total <= 0) return;
    swiglu_f16_k<<<(total + 255) / 256, 256, 0, stream>>>(gate, up, out, total);
}
void launch_layernorm_f16(const half* x, const float* w, const float* b, half* out, int M, int D, float eps, cudaStream_t stream) {
    if (M <= 0) return;
    layernorm_f16_k<<<M, 256, 0, stream>>>(x, w, b, out, M, D, eps);
}
void launch_layernorm_f16_to_i8(const half* x, const float* w, const float* b, int8_t* out_q, float* out_s, int M, int D, float eps, cudaStream_t stream) {
    if (M <= 0) return;
    layernorm_f16_to_i8_k<<<M, 256, 0, stream>>>(x, w, b, out_q, out_s, M, D, eps);
}
void launch_rmsnorm_f16(const half* x, const float* w, half* out, int M, int D, float eps, cudaStream_t stream) {
    if (M <= 0) return;
    rmsnorm_f16_k<<<M, 256, 0, stream>>>(x, w, out, M, D, eps);
}
void launch_rmsnorm_f16_to_i8(const half* x, const float* w, int8_t* out_q, float* out_s, int M, int D, float eps, cudaStream_t stream) {
    if (M <= 0) return;
    rmsnorm_f16_to_i8_k<<<M, 256, 0, stream>>>(x, w, out_q, out_s, M, D, eps);
}
void launch_im2col_nhwc_f16(const half* in, half* col, int batch, int C, int H, int W, int Ho, int Wo, cudaStream_t stream) {
    int total = batch * Ho * Wo;
    im2col_nhwc_f16_k<<<(total + 255) / 256, 256, 0, stream>>>(in, col, batch, C, H, W, Ho, Wo);
}
void launch_im2col_nhwc_i8(const int8_t* in, int8_t* col, int batch, int C, int H, int W, int Ho, int Wo, cudaStream_t stream) {
    int total_vec = batch * Ho * Wo * (C / 16);
    im2col_nhwc_i8_k<<<(total_vec + 255) / 256, 256, 0, stream>>>(in, col, batch, C, H, W, Ho, Wo);
}
void launch_quant_tensor_f16_to_i8(const half* x, int8_t* q, float* s_scalar, int64_t n, cudaStream_t stream) {
    init_zero_f32<<<1, 1, 0, stream>>>(s_scalar);
    tensor_absmax_f16<<<int(std::min<int64_t>(256, (n + 255) / 256)), 256, 0, stream>>>(x, n, s_scalar);
    finish_scale_div127<<<1, 1, 0, stream>>>(s_scalar);
    quant_tensor_apply_f16_to_i8<<<int((n + 255) / 256), 256, 0, stream>>>(x, q, s_scalar, n);
}
void launch_dequant_conv_i32_to_f16(const int32_t* y, const float* sx_scalar, const float* sw, const float* bias,
                                    half* out, int M, int Co, bool gelu_erf, cudaStream_t stream) {
    size_t tot = size_t(M) * Co;
    dequant_conv_i32_to_f16_k<<<int((tot + 255) / 256), 256, 0, stream>>>(y, sx_scalar, sw, bias, out, M, Co, gelu_erf);
}
void launch_argmax_rows_i32(const int32_t* logits, const float* sw, int32_t* out_ids, int M, int N, cudaStream_t stream) {
    if (M > 0) argmax_rows_i32_k<<<M, 256, 0, stream>>>(logits, sw, out_ids, M, N);
}
void launch_argmax_rows_f16(const half* logits, int32_t* out_ids, int M, int N, cudaStream_t stream) {
    if (M > 0) argmax_rows_f16_k<<<M, 256, 0, stream>>>(logits, out_ids, M, N);
}
void launch_window_attn_f16(const half* Q, const half* K, const half* V, half* O,
                            const int* cu_seqlens, int n_windows, int n_heads, int head_dim, float scale, cudaStream_t stream) {
    if (n_windows <= 0) return;
    dim3 block(32, 4), grid(n_windows, n_heads);
    size_t smem = size_t(2) * 104 * head_dim * sizeof(half);
    window_attn_f16_k<<<grid, block, smem, stream>>>(Q, K, V, O, cu_seqlens, n_windows, n_heads, head_dim, scale);
}
void launch_qk_norm_rope_f16(half* Q, half* K, const float* q_norm_w, const float* k_norm_w, const int* positions,
                             int total_tokens, int n_heads_q, int n_heads_kv, int head_dim, float eps, float rope_theta, cudaStream_t stream) {
    if (total_tokens <= 0) return;
    qk_norm_rope_f16_k<<<dim3(total_tokens, n_heads_q + n_heads_kv), 32, 0, stream>>>(
        Q, K, q_norm_w, k_norm_w, positions, total_tokens, n_heads_q, n_heads_kv, head_dim, eps, rope_theta);
}
void launch_embed_lookup_i8(const int8_t* emb_i8, const float* emb_s, const int32_t* ids, half* out, int M, int D, cudaStream_t stream) {
    if (M > 0) embed_lookup_i8_k<<<M, 256, 0, stream>>>(emb_i8, emb_s, ids, out, M, D);
}
void launch_embed_lookup_f16(const half* emb_f16, const int32_t* ids, half* out, int M, int D, cudaStream_t stream) {
    if (M > 0) embed_lookup_f16_k<<<M, 256, 0, stream>>>(emb_f16, ids, out, M, D);
}
void launch_copy_rows_f16(const half* src, half* dst, int rows, int D, cudaStream_t stream) {
    size_t tot = size_t(rows) * D;
    if (tot > 0) copy_rows_f16_k<<<int((tot + 255) / 256), 256, 0, stream>>>(src, dst, rows, D);
}
void launch_gather_rows_f16(const half* src, const int* indices, half* dst, int count, int D, cudaStream_t stream) {
    if (count > 0) gather_rows_f16_k<<<count, 256, 0, stream>>>(src, indices, dst, count, D);
}
void launch_kv_write_paged_i8(const half* K, const half* V, int8_t* k_cache, half* k_scale, int8_t* v_cache, half* v_scale,
                              const int* slot_pages, const int* slot_offsets, int num_tokens, int page_size, int H_kv, int D, cudaStream_t stream) {
    if (num_tokens > 0)
        kv_write_paged_i8_k<<<dim3(num_tokens, H_kv), 32, 0, stream>>>(K, V, k_cache, k_scale, v_cache, v_scale, slot_pages, slot_offsets, num_tokens, page_size, H_kv, D);
}
void launch_prefill_attn_paged_i8(const half* Q, const int8_t* k_cache, const half* k_scale, const int8_t* v_cache, const half* v_scale,
                                  const int* page_table, int max_pages_per_seq, const int* cu_q, const int* seq_lens,
                                  half* O, int B, int max_q, int page_size, int H_q, int H_kv, int D, float scale, cudaStream_t stream) {
    if (B <= 0 || max_q <= 0) return;
    dim3 block(32, FA_BR);
    dim3 grid(B, H_q, (max_q + FA_BR - 1) / FA_BR);
    prefill_attn_paged_i8_tiled_k<<<grid, block, 0, stream>>>(
        Q, k_cache, k_scale, v_cache, v_scale, page_table, max_pages_per_seq, cu_q, seq_lens, O, B, page_size, H_q, H_kv, D, scale);
}
void launch_causal_attn_contig_f16(const half* Q, const half* K, const half* V, half* O,
                                   const int* cu_q, int B, int max_q, int H_q, int H_kv, int D, float scale, cudaStream_t stream) {
    if (B <= 0 || max_q <= 0) return;
    dim3 block(32, FA_BR);
    dim3 grid(B, H_q, (max_q + FA_BR - 1) / FA_BR);
    causal_attn_contig_f16_tiled_k<<<grid, block, 0, stream>>>(Q, K, V, O, cu_q, B, H_q, H_kv, D, scale);
}
void launch_decode_attn_paged_i8(const half* Q, const int8_t* k_cache, const half* k_scale, const int8_t* v_cache, const half* v_scale,
                                 const int* page_table, int max_pages_per_seq, const int* seq_lens,
                                 half* O, int B, int page_size, int H_q, int H_kv, int D, float scale, cudaStream_t stream) {
    if (B <= 0) return;
    decode_attn_paged_i8_gqa2_k<<<dim3(B, H_kv), 32, 0, stream>>>(
        Q, k_cache, k_scale, v_cache, v_scale, page_table, max_pages_per_seq, seq_lens, O, B, page_size, H_q, H_kv, D, scale);
}

// ---- Linear GEMM wrappers ----

void linear_gemm_prequant_i32(cublasHandle_t cublas, cudaStream_t stream, const LinearWeight& w,
                              int M, const int8_t* x_i8, const float* /*s_x*/, int32_t* y_i32) {
    QASR_CHECK_CUBLAS(cublasSetStream(cublas, stream));
    int32_t alpha = 1, beta = 0;
    QASR_CHECK_CUBLAS(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        int(w.N), M, int(w.K),
        &alpha, w.w_i8, CUDA_R_8I, int(w.K),
        x_i8, CUDA_R_8I, int(w.K),
        &beta, y_i32, CUDA_R_32I, int(w.N),
        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
}

void linear_gemm_prequant(cublasHandle_t cublas, cudaStream_t stream, const LinearWeight& w,
                          int M, const int8_t* x_i8, const float* s_x,
                          int32_t* tmp_yi32, half* y_f16, bool gelu_erf, const half* residual) {
    linear_gemm_prequant_i32(cublas, stream, w, M, x_i8, s_x, tmp_yi32);
    launch_dequant_i32_to_f16(tmp_yi32, s_x, w.s_w, w.bias, y_f16, M, int(w.N), gelu_erf, residual, stream);
}

void linear_gemm_f16(cublasHandle_t cublas, cudaStream_t stream, const LinearWeight& w,
                     int M, const half* x_f16, half* y_f16,
                     int8_t* tmp_xi8, float* tmp_sx, int32_t* tmp_yi32,
                     bool gelu_erf, const half* residual) {
    if (w.use_i8) {
        launch_quant_rows_f16_to_i8(x_f16, tmp_xi8, tmp_sx, M, int(w.K), stream);
        linear_gemm_prequant(cublas, stream, w, M, tmp_xi8, tmp_sx, tmp_yi32, y_f16, gelu_erf, residual);
    } else {
        QASR_CHECK_CUBLAS(cublasSetStream(cublas, stream));
        half alpha = __float2half(1.0f), beta = __float2half(0.0f);
        QASR_CHECK_CUBLAS(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            int(w.N), M, int(w.K),
            &alpha, w.w_f16, CUDA_R_16F, int(w.K),
            x_f16, CUDA_R_16F, int(w.K),
            &beta, y_f16, CUDA_R_16F, int(w.N),
            CUBLAS_COMPUTE_16F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
        if (w.bias || gelu_erf || residual) {
            launch_add_bias_gelu_f16(y_f16, w.bias, M, int(w.N), gelu_erf, residual, stream);
        }
    }
}

} // namespace qasr
