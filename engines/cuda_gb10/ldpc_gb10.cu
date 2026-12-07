// ============================================================================
// NVIDIA DGX Spark (GB10 / sm_121) Native CUDA 13.0 AR4JA LDPC Decoder Engine
// engines/cuda_gb10/ldpc_gb10.cu
//
// CCSDS AR4JA Rate-1/2 (K=1024, N=2560, M=1536, P=512, Z=128)
// Algorithm: Row-Layered Gauss-Seidel Approximate-Min* (Dr. C. R. Jones, MILCOM 2003)
//   - 12 conflict-free Z=128 circulant layers (8 deg-6 + 4 deg-3)
//   - 128 threads (4 warps) per threadblock = 1 full circulant layer in parallel
//   - L_v (2,560 nodes) resident in Shared Memory (5-10 KB/block)
//   - R_{m,d} (60 edges/thread) resident 100% in thread-local registers
//   - Intrinsic check-message damping (default beta = 0.9375 = 15/16)
//   - Stateless counter-based Philox-4x32-10 + Box-Muller AWGN (O(1) cw_id replay)
//   - Three execution modes: bf16 (1 CW/blk), fp32 (1 CW/blk), fp16x2 (2 CW/blk SIMD)
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "ar4ja_circulant_table.h"

namespace fs = std::filesystem;
using namespace ar4ja_r12;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(err__));                 \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// ----------------------------------------------------------------------------
// Bit-exact IEEE Round-to-Nearest-Even (RNE) BF16 <-> FP32 helpers (host+dev)
// Matches QuietBox 2 round_bf16_rne verbatim
// ----------------------------------------------------------------------------
__host__ __device__ __forceinline__ uint32_t f32_to_u32(float f) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(f);
#else
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

__host__ __device__ __forceinline__ float u32_to_f32(uint32_t u) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

__host__ __device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = f32_to_u32(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += (0x7FFFu + lsb);
    return static_cast<uint16_t>(u >> 16);
}

__host__ __device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return u32_to_f32(static_cast<uint32_t>(b) << 16);
}

__host__ __device__ __forceinline__ float round_bf16_f32(float f) {
    return bf16_to_f32(f32_to_bf16_rne(f));
}

__host__ __device__ __forceinline__ uint32_t pack_bf16x2(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__host__ __device__ __forceinline__ uint16_t unpack_bf16_lo(uint32_t p) {
    return static_cast<uint16_t>(p & 0xFFFFu);
}

__host__ __device__ __forceinline__ uint16_t unpack_bf16_hi(uint32_t p) {
    return static_cast<uint16_t>(p >> 16);
}

// ----------------------------------------------------------------------------
// Stateless Counter-Based Philox-4x32-10 PRNG (Salmon et al., SC11)
// ----------------------------------------------------------------------------
struct Uint4x32 {
    uint32_t x, y, z, w;
};

__host__ __device__ __forceinline__ void mulhilo32(uint32_t a, uint32_t b,
                                                   uint32_t& hi, uint32_t& lo) {
    uint64_t prod = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    lo = static_cast<uint32_t>(prod);
    hi = static_cast<uint32_t>(prod >> 32);
}

__host__ __device__ __forceinline__ Uint4x32 philox4x32_10(uint32_t c0, uint32_t c1,
                                                           uint32_t c2, uint32_t c3,
                                                           uint32_t k0, uint32_t k1) {
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;

#ifdef __CUDA_ARCH__
    #pragma unroll
#endif
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0, lo0, hi1, lo1;
        mulhilo32(M0, c0, hi0, lo0);
        mulhilo32(M1, c2, hi1, lo1);
        uint32_t n0 = hi1 ^ c1 ^ k0;
        uint32_t n1 = lo1;
        uint32_t n2 = hi0 ^ c3 ^ k1;
        uint32_t n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += W0;
        k1 += W1;
    }
    return {c0, c1, c2, c3};
}

__host__ __device__ __forceinline__ float u32_to_uniform_angle01(uint32_t u) {
    // 24-bit open-interval uniform in (0, 1): delta_theta = 3.74e-7 rad
    return (static_cast<float>(u >> 8) + 0.5f) * 5.960464477539063e-8f; // 2^-24
}

__host__ __device__ __forceinline__ void box_muller_pair_64bit(
    uint32_t r0, uint32_t r1, uint32_t r2, float& g0, float& g1
) {
    // Combine 64 random bits into normalized IEEE FP32 in [2^-65, 1 - 2^-24].
    // Max radius = sqrt(-2 * ln(2^-65)) = 9.49 sigma with zero FP64 1:64 stalls.
    uint64_t u64 = (static_cast<uint64_t>(r0) << 32) | static_cast<uint64_t>(r1);
    float u1 = fminf((static_cast<float>(u64) + 0.5f) * 5.421010862427522e-20f, 0.99999994f);
    float u2 = u32_to_uniform_angle01(r2);
#ifdef __CUDA_ARCH__
    float rad = sqrtf(fmaxf(-2.0f * logf(u1), 0.0f));
    float s, c;
    sincosf(6.2831853071795864769f * u2, &s, &c);
    g0 = rad * c;
    g1 = rad * s;
#else
    float rad = std::sqrt(std::max(-2.0f * std::log(u1), 0.0f));
    float theta = 6.2831853071795864769f * u2;
    g0 = rad * std::cos(theta);
    g1 = rad * std::sin(theta);
#endif
}

// ----------------------------------------------------------------------------
// Tunable Check-Node Algorithms (Compile-Time Specialized for Zero Spills)
//   ALGO_AMIN2  = 0: Dr. Jones' 2-Region Approximate-Min* (MILCOM 2003)
//   ALGO_AMIN3  = 1: Enhanced 3-Piece Convex Hull Approximate-Min*
//   ALGO_MINSUM = 2: Normalized / Offset Min-Sum (g(diff) = 0)
//   ALGO_EXACT  = 3: Exact Jacobi Log-MAP (g(diff) = ln(1 + exp(-diff)))
// ----------------------------------------------------------------------------
enum CheckAlgo : int {
    ALGO_AMIN2  = 0,
    ALGO_AMIN3  = 1,
    ALGO_MINSUM = 2,
    ALGO_EXACT  = 3
};

template <int ALGO>
__host__ __device__ __forceinline__ float amin_star_f32_t(float a, float b, float offset) {
    float min_v = fminf(a, b);
    if constexpr (ALGO == ALGO_MINSUM) {
        return fmaxf(min_v - offset, 0.0f);
    }
    float max_v = fmaxf(a, b);
    float diff  = max_v - min_v;
    float corr  = 0.0f;
    if constexpr (ALGO == ALGO_AMIN2) {
        float line1 = 0.69315f - 0.4000f * diff;
        float line2 = 0.65715f - 0.3280f * diff;
        corr = fmaxf(fmaxf(line1, line2), 0.0f);
    } else if constexpr (ALGO == ALGO_AMIN3) {
        float line1 = 0.67862f - 0.39622f * diff;
        float line2 = 0.48710f - 0.18297f * diff;
        float line3 = 0.17614f - 0.04029f * diff;
        corr = fmaxf(fmaxf(fmaxf(line1, line2), line3), 0.0f);
    } else if constexpr (ALGO == ALGO_EXACT) {
#ifdef __CUDA_ARCH__
        corr = log1pf(__expf(-diff));
#else
        corr = std::log1p(std::exp(-diff));
#endif
    }
    return fmaxf(min_v - corr - offset, 0.0f);
}

__host__ __device__ __forceinline__ float amin_star_f32(float a, float b) {
    return amin_star_f32_t<ALGO_AMIN2>(a, b, 0.0f);
}

__host__ __device__ __forceinline__ float copysign_xor_f32(float mag, uint32_t sign_bits) {
    uint32_t m = f32_to_u32(mag) & 0x7FFFFFFFu;
    return u32_to_f32(m | (sign_bits & 0x80000000u));
}

// ----------------------------------------------------------------------------
// Native Blackwell __half2 2-CW SIMD Approximate-Min*
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t h2_to_u32(__half2 v) {
    return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) {
    return *reinterpret_cast<__half2*>(&u);
}

template <int ALGO>
__device__ __forceinline__ __half2 amin_star_h2_t(__half2 a, __half2 b, __half2 h_offset) {
    const __half2 zero = __float2half2_rn(0.0f);
    __half2 min_v = __hmin2(a, b);
    if constexpr (ALGO == ALGO_MINSUM) {
        return __hmax2(__hsub2(min_v, h_offset), zero);
    }
    __half2 max_v = __hmax2(a, b);
    __half2 diff  = __hsub2(max_v, min_v);
    __half2 corr  = zero;
    if constexpr (ALGO == ALGO_AMIN2) {
        const __half2 c1_i = __float2half2_rn(0.69315f);
        const __half2 c1_s = __float2half2_rn(-0.4000f);
        const __half2 c2_i = __float2half2_rn(0.65715f);
        const __half2 c2_s = __float2half2_rn(-0.3280f);
        __half2 line1 = __hfma2(c1_s, diff, c1_i);
        __half2 line2 = __hfma2(c2_s, diff, c2_i);
        corr = __hmax2(__hmax2(line1, line2), zero);
    } else if constexpr (ALGO == ALGO_AMIN3) {
        const __half2 c1_i = __float2half2_rn(0.67862f);
        const __half2 c1_s = __float2half2_rn(-0.39622f);
        const __half2 c2_i = __float2half2_rn(0.48710f);
        const __half2 c2_s = __float2half2_rn(-0.18297f);
        const __half2 c3_i = __float2half2_rn(0.17614f);
        const __half2 c3_s = __float2half2_rn(-0.04029f);
        __half2 line1 = __hfma2(c1_s, diff, c1_i);
        __half2 line2 = __hfma2(c2_s, diff, c2_i);
        __half2 line3 = __hfma2(c3_s, diff, c3_i);
        corr = __hmax2(__hmax2(__hmax2(line1, line2), line3), zero);
    } else if constexpr (ALGO == ALGO_EXACT) {
        float2 df = __half22float2(diff);
        corr = __floats2half2_rn(log1pf(__expf(-df.x)), log1pf(__expf(-df.y)));
    }
    return __hmax2(__hsub2(__hsub2(min_v, corr), h_offset), zero);
}

__device__ __forceinline__ __half2 copysign_xor_h2(__half2 mag, uint32_t sign_bits) {
    uint32_t m = h2_to_u32(mag) & 0x7FFF7FFFu;
    return u32_to_h2(m | (sign_bits & 0x80008000u));
}

// ----------------------------------------------------------------------------
// Device Telemetry Counters
// ----------------------------------------------------------------------------
struct SimCounters {
    unsigned long long blocks_claimed;
    unsigned long long blocks_done;
    unsigned long long total_fe;
    unsigned long long total_be;
    unsigned long long total_iters;
};

// ============================================================================
// KERNEL 1: BF16-RNE Storage (5.12 KB SMEM) + FP32 Compute (1 CW / Block)
// R_{m,d} packed as 30 x uint32_t in thread-local registers (0 spills)
// ============================================================================
template <int ALGO>
__global__ void __launch_bounds__(128, 5)
ldpc_ar4ja_bf16_kernel(
    float mu_llr,
    float sigma_llr,
    float damping,
    float offset,
    float ch_clip,
    uint32_t max_iter,
    uint64_t max_blocks,
    uint64_t min_fe,
    uint64_t global_seed,
    uint64_t cw_offset,
    SimCounters* __restrict__ counters,
    uint16_t* __restrict__ verify_llrs,
    uint32_t* __restrict__ verify_iters,
    uint32_t* __restrict__ verify_fe,
    uint32_t* __restrict__ verify_be
) {
    __shared__ uint16_t smem_L[N_VNODES];

    const int tid = threadIdx.x;
    const bool is_verify = (verify_llrs != nullptr);
    const uint32_t seed_lo = static_cast<uint32_t>(global_seed & 0xFFFFFFFFull);
    const uint32_t seed_hi = static_cast<uint32_t>(global_seed >> 32);

    while (true) {
        uint64_t cw_start = 0;
        uint64_t cw_end   = 0;

        if (is_verify) {
            cw_start = blockIdx.x;
            cw_end   = cw_start + 1;
        } else {
            __shared__ uint64_t s_cw_base;
            __shared__ int s_stop;
            if (tid == 0) {
                unsigned long long cur_fe = atomicAdd(&counters->total_fe, 0ull);
                if (cur_fe >= min_fe) {
                    s_stop = 1;
                } else {
                    constexpr unsigned long long CHUNK = 16ull;
                    unsigned long long base = atomicAdd(&counters->blocks_claimed, CHUNK);
                    if (base >= max_blocks) {
                        s_stop = 1;
                    } else {
                        s_cw_base = base;
                        s_stop = 0;
                    }
                }
            }
            __syncthreads();
            if (s_stop) return;
            cw_start = s_cw_base;
            cw_end   = (cw_start + 16ull < max_blocks) ? (cw_start + 16ull) : max_blocks;
        }

        uint32_t local_blocks = 0;
        uint32_t local_fe     = 0;
        uint32_t local_be     = 0;
        uint32_t local_iters  = 0;

        for (uint64_t cw_id = cw_start; cw_id < cw_end; ++cw_id) {
            if (!is_verify && (cw_id > cw_start)) {
                __shared__ int s_early_fe;
                if (tid == 0) {
                    s_early_fe = (atomicAdd(&counters->total_fe, 0ull) >= min_fe) ? 1 : 0;
                }
                __syncthreads();
                if (s_early_fe) break;
            }

            if (is_verify) {
                const uint16_t* src = verify_llrs + cw_id * N_VNODES;
                #pragma unroll
                for (int k = 0; k < 20; ++k) {
                    smem_L[k * 128 + tid] = src[k * 128 + tid];
                }
            } else {
                const uint64_t gid = cw_offset + cw_id;
                const uint32_t cw_lo = static_cast<uint32_t>(gid & 0xFFFFFFFFull);
                const uint32_t cw_hi = static_cast<uint32_t>(gid >> 32);
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    Uint4x32 rnd = philox4x32_10(cw_lo, cw_hi, static_cast<uint32_t>(tid),
                                                 static_cast<uint32_t>(b), seed_lo, seed_hi);
                    float g0, g1;
                    box_muller_pair_64bit(rnd.x, rnd.y, rnd.z, g0, g1);
                    float v0_ch = mu_llr + sigma_llr * g0;
                    float v1_ch = mu_llr + sigma_llr * g1;
                    if (ch_clip > 0.0f) {
                        v0_ch = fminf(fmaxf(v0_ch, -ch_clip), ch_clip);
                        v1_ch = fminf(fmaxf(v1_ch, -ch_clip), ch_clip);
                    }
                    smem_L[(b * 2 + 0) * 128 + tid] = f32_to_bf16_rne(v0_ch);
                    smem_L[(b * 2 + 1) * 128 + tid] = f32_to_bf16_rne(v1_ch);
                }
                #pragma unroll
                for (int p = 16; p < 20; ++p) {
                    smem_L[p * 128 + tid] = 0u;
                }
            }
            __syncthreads();

            uint32_t R6[NUM_DEG6_LAYERS][3];
            uint32_t R3[NUM_DEG3_LAYERS][2];

            uint32_t iters_used = max_iter;
            bool converged = false;

            for (uint32_t iter = 0; iter < max_iter; ++iter) {
                #pragma unroll
                for (int l = 0; l < NUM_DEG6_LAYERS; ++l) {
                    const int v0 = DEG6_LAYERS[l][0].col_base + ((tid + DEG6_LAYERS[l][0].shift) & 127);
                    const int v1 = DEG6_LAYERS[l][1].col_base + ((tid + DEG6_LAYERS[l][1].shift) & 127);
                    const int v2 = DEG6_LAYERS[l][2].col_base + ((tid + DEG6_LAYERS[l][2].shift) & 127);
                    const int v3 = DEG6_LAYERS[l][3].col_base + ((tid + DEG6_LAYERS[l][3].shift) & 127);
                    const int v4 = DEG6_LAYERS[l][4].col_base + ((tid + DEG6_LAYERS[l][4].shift) & 127);
                    const int v5 = DEG6_LAYERS[l][5].col_base + ((tid + DEG6_LAYERS[l][5].shift) & 127);

                    float q0 = bf16_to_f32(smem_L[v0]);
                    float q1 = bf16_to_f32(smem_L[v1]);
                    float q2 = bf16_to_f32(smem_L[v2]);
                    float q3 = bf16_to_f32(smem_L[v3]);
                    float q4 = bf16_to_f32(smem_L[v4]);
                    float q5 = bf16_to_f32(smem_L[v5]);

                    if (iter > 0) {
                        q0 = round_bf16_f32(q0 - bf16_to_f32(unpack_bf16_lo(R6[l][0])));
                        q1 = round_bf16_f32(q1 - bf16_to_f32(unpack_bf16_hi(R6[l][0])));
                        q2 = round_bf16_f32(q2 - bf16_to_f32(unpack_bf16_lo(R6[l][1])));
                        q3 = round_bf16_f32(q3 - bf16_to_f32(unpack_bf16_hi(R6[l][1])));
                        q4 = round_bf16_f32(q4 - bf16_to_f32(unpack_bf16_lo(R6[l][2])));
                        q5 = round_bf16_f32(q5 - bf16_to_f32(unpack_bf16_hi(R6[l][2])));
                    }

                    uint32_t s_tot = (f32_to_u32(q0) ^ f32_to_u32(q3))
                                   ^ (f32_to_u32(q1) ^ f32_to_u32(q4))
                                   ^ (f32_to_u32(q2) ^ f32_to_u32(q5));

                    float m03 = amin_star_f32_t<ALGO>(fabsf(q0), fabsf(q3), 0.0f);
                    float m14 = amin_star_f32_t<ALGO>(fabsf(q1), fabsf(q4), 0.0f);
                    float m25 = amin_star_f32_t<ALGO>(fabsf(q2), fabsf(q5), 0.0f);

                    float m_oth0 = amin_star_f32_t<ALGO>(m14, m25, 0.0f);
                    float r0_f = round_bf16_f32(copysign_xor_f32(amin_star_f32_t<ALGO>(m_oth0, fabsf(q3), offset) * damping, s_tot ^ f32_to_u32(q0)));
                    float r3_f = round_bf16_f32(copysign_xor_f32(amin_star_f32_t<ALGO>(m_oth0, fabsf(q0), offset) * damping, s_tot ^ f32_to_u32(q3)));

                    float m_oth1 = amin_star_f32_t<ALGO>(m03, m25, 0.0f);
                    float r1_f = round_bf16_f32(copysign_xor_f32(amin_star_f32_t<ALGO>(m_oth1, fabsf(q4), offset) * damping, s_tot ^ f32_to_u32(q1)));
                    float r4_f = round_bf16_f32(copysign_xor_f32(amin_star_f32_t<ALGO>(m_oth1, fabsf(q1), offset) * damping, s_tot ^ f32_to_u32(q4)));

                    float m_oth2 = amin_star_f32_t<ALGO>(m03, m14, 0.0f);
                    float r2_f = round_bf16_f32(copysign_xor_f32(amin_star_f32_t<ALGO>(m_oth2, fabsf(q5), offset) * damping, s_tot ^ f32_to_u32(q2)));
                    float r5_f = round_bf16_f32(copysign_xor_f32(amin_star_f32_t<ALGO>(m_oth2, fabsf(q2), offset) * damping, s_tot ^ f32_to_u32(q5)));

                    R6[l][0] = pack_bf16x2(f32_to_bf16_rne(r0_f), f32_to_bf16_rne(r1_f));
                    R6[l][1] = pack_bf16x2(f32_to_bf16_rne(r2_f), f32_to_bf16_rne(r3_f));
                    R6[l][2] = pack_bf16x2(f32_to_bf16_rne(r4_f), f32_to_bf16_rne(r5_f));

                    smem_L[v0] = f32_to_bf16_rne(q0 + r0_f);
                    smem_L[v1] = f32_to_bf16_rne(q1 + r1_f);
                    smem_L[v2] = f32_to_bf16_rne(q2 + r2_f);
                    smem_L[v3] = f32_to_bf16_rne(q3 + r3_f);
                    smem_L[v4] = f32_to_bf16_rne(q4 + r4_f);
                    smem_L[v5] = f32_to_bf16_rne(q5 + r5_f);
                    __syncthreads();
                }

                #pragma unroll
                for (int l = 0; l < NUM_DEG3_LAYERS; ++l) {
                    const int v0 = DEG3_LAYERS[l][0].col_base + ((tid + DEG3_LAYERS[l][0].shift) & 127);
                    const int v1 = DEG3_LAYERS[l][1].col_base + ((tid + DEG3_LAYERS[l][1].shift) & 127);
                    const int v2 = DEG3_LAYERS[l][2].col_base + ((tid + DEG3_LAYERS[l][2].shift) & 127);

                    float q0 = bf16_to_f32(smem_L[v0]);
                    float q1 = bf16_to_f32(smem_L[v1]);
                    float q2 = bf16_to_f32(smem_L[v2]);

                    if (iter > 0) {
                        q0 = round_bf16_f32(q0 - bf16_to_f32(unpack_bf16_lo(R3[l][0])));
                        q1 = round_bf16_f32(q1 - bf16_to_f32(unpack_bf16_hi(R3[l][0])));
                        q2 = round_bf16_f32(q2 - bf16_to_f32(unpack_bf16_lo(R3[l][1])));
                    }

                    uint32_t s_tot = f32_to_u32(q0) ^ f32_to_u32(q1) ^ f32_to_u32(q2);

                    float r0_f = round_bf16_f32(copysign_xor_f32(amin_star_f32_t<ALGO>(fabsf(q1), fabsf(q2), offset) * damping, s_tot ^ f32_to_u32(q0)));
                    float r1_f = round_bf16_f32(copysign_xor_f32(amin_star_f32_t<ALGO>(fabsf(q0), fabsf(q2), offset) * damping, s_tot ^ f32_to_u32(q1)));
                    float r2_f = round_bf16_f32(copysign_xor_f32(amin_star_f32_t<ALGO>(fabsf(q0), fabsf(q1), offset) * damping, s_tot ^ f32_to_u32(q2)));

                    R3[l][0] = pack_bf16x2(f32_to_bf16_rne(r0_f), f32_to_bf16_rne(r1_f));
                    R3[l][1] = static_cast<uint32_t>(f32_to_bf16_rne(r2_f));

                    smem_L[v0] = f32_to_bf16_rne(q0 + r0_f);
                    smem_L[v1] = f32_to_bf16_rne(q1 + r1_f);
                    smem_L[v2] = f32_to_bf16_rne(q2 + r2_f);
                    __syncthreads();
                }

                uint32_t unsat = 0u;
                #pragma unroll
                for (int l = 0; l < NUM_DEG6_LAYERS; ++l) {
                    uint16_t p = smem_L[DEG6_LAYERS[l][0].col_base + ((tid + DEG6_LAYERS[l][0].shift) & 127)]
                               ^ smem_L[DEG6_LAYERS[l][1].col_base + ((tid + DEG6_LAYERS[l][1].shift) & 127)]
                               ^ smem_L[DEG6_LAYERS[l][2].col_base + ((tid + DEG6_LAYERS[l][2].shift) & 127)]
                               ^ smem_L[DEG6_LAYERS[l][3].col_base + ((tid + DEG6_LAYERS[l][3].shift) & 127)]
                               ^ smem_L[DEG6_LAYERS[l][4].col_base + ((tid + DEG6_LAYERS[l][4].shift) & 127)]
                               ^ smem_L[DEG6_LAYERS[l][5].col_base + ((tid + DEG6_LAYERS[l][5].shift) & 127)];
                    unsat |= (p & 0x8000u);
                }
                #pragma unroll
                for (int l = 0; l < NUM_DEG3_LAYERS; ++l) {
                    uint16_t p = smem_L[DEG3_LAYERS[l][0].col_base + ((tid + DEG3_LAYERS[l][0].shift) & 127)]
                               ^ smem_L[DEG3_LAYERS[l][1].col_base + ((tid + DEG3_LAYERS[l][1].shift) & 127)]
                               ^ smem_L[DEG3_LAYERS[l][2].col_base + ((tid + DEG3_LAYERS[l][2].shift) & 127)];
                    unsat |= (p & 0x8000u);
                }

                if (__syncthreads_or(unsat != 0u) == 0) {
                    iters_used = iter + 1;
                    converged = true;
                    break;
                }
            }

            uint32_t my_be = 0u;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                my_be += (smem_L[k * 128 + tid] >> 15) & 1u;
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                my_be += __shfl_down_sync(0xFFFFFFFFu, my_be, offset);
            }
            __shared__ uint32_t s_warp_be[4];
            if ((tid & 31) == 0) s_warp_be[tid >> 5] = my_be;
            __syncthreads();

            if (is_verify) {
                uint16_t* dst = verify_llrs + cw_id * N_VNODES;
                #pragma unroll
                for (int k = 0; k < 20; ++k) {
                    dst[k * 128 + tid] = smem_L[k * 128 + tid];
                }
                if (tid == 0) {
                    uint32_t cw_be = s_warp_be[0] + s_warp_be[1] + s_warp_be[2] + s_warp_be[3];
                    verify_iters[cw_id] = iters_used;
                    verify_be[cw_id]    = cw_be;
                    verify_fe[cw_id]    = (!converged || cw_be > 0) ? 1u : 0u;
                }
                return;
            }

            if (tid == 0) {
                uint32_t cw_be = s_warp_be[0] + s_warp_be[1] + s_warp_be[2] + s_warp_be[3];
                local_blocks += 1;
                local_iters  += iters_used;
                if (!converged || cw_be > 0) {
                    local_fe += 1;
                    local_be += cw_be;
                }
            }
            __syncthreads();
        }

        if (tid == 0 && local_blocks > 0) {
            atomicAdd(&counters->blocks_done, static_cast<unsigned long long>(local_blocks));
            atomicAdd(&counters->total_iters, static_cast<unsigned long long>(local_iters));
            if (local_fe > 0) {
                atomicAdd(&counters->total_fe, static_cast<unsigned long long>(local_fe));
                atomicAdd(&counters->total_be, static_cast<unsigned long long>(local_be));
            }
        }
        if (is_verify) return;
    }
}

// ============================================================================
// KERNEL 2: Pure IEEE FP32 (10.24 KB SMEM + 60 float R regs, 1 CW / Block)
// ============================================================================
template <int ALGO>
__global__ void __launch_bounds__(128, 4)
ldpc_ar4ja_fp32_kernel(
    float mu_llr,
    float sigma_llr,
    float damping,
    float offset,
    float ch_clip,
    uint32_t max_iter,
    uint64_t max_blocks,
    uint64_t min_fe,
    uint64_t global_seed,
    uint64_t cw_offset,
    SimCounters* __restrict__ counters,
    float* __restrict__ verify_llrs,
    uint32_t* __restrict__ verify_iters,
    uint32_t* __restrict__ verify_fe,
    uint32_t* __restrict__ verify_be
) {
    __shared__ float smem_L[N_VNODES];

    const int tid = threadIdx.x;
    const bool is_verify = (verify_llrs != nullptr);
    const uint32_t seed_lo = static_cast<uint32_t>(global_seed & 0xFFFFFFFFull);
    const uint32_t seed_hi = static_cast<uint32_t>(global_seed >> 32);

    while (true) {
        uint64_t cw_start = 0;
        uint64_t cw_end   = 0;

        if (is_verify) {
            cw_start = blockIdx.x;
            cw_end   = cw_start + 1;
        } else {
            __shared__ uint64_t s_cw_base;
            __shared__ int s_stop;
            if (tid == 0) {
                unsigned long long cur_fe = atomicAdd(&counters->total_fe, 0ull);
                if (cur_fe >= min_fe) {
                    s_stop = 1;
                } else {
                    constexpr unsigned long long CHUNK = 16ull;
                    unsigned long long base = atomicAdd(&counters->blocks_claimed, CHUNK);
                    if (base >= max_blocks) {
                        s_stop = 1;
                    } else {
                        s_cw_base = base;
                        s_stop = 0;
                    }
                }
            }
            __syncthreads();
            if (s_stop) return;
            cw_start = s_cw_base;
            cw_end   = (cw_start + 16ull < max_blocks) ? (cw_start + 16ull) : max_blocks;
        }

        uint32_t local_blocks = 0;
        uint32_t local_fe     = 0;
        uint32_t local_be     = 0;
        uint32_t local_iters  = 0;

        for (uint64_t cw_id = cw_start; cw_id < cw_end; ++cw_id) {
            if (!is_verify && (cw_id > cw_start)) {
                __shared__ int s_early_fe;
                if (tid == 0) {
                    s_early_fe = (atomicAdd(&counters->total_fe, 0ull) >= min_fe) ? 1 : 0;
                }
                __syncthreads();
                if (s_early_fe) break;
            }

            if (is_verify) {
                const float* src = verify_llrs + cw_id * N_VNODES;
                #pragma unroll
                for (int k = 0; k < 20; ++k) {
                    smem_L[k * 128 + tid] = src[k * 128 + tid];
                }
            } else {
                const uint64_t gid = cw_offset + cw_id;
                const uint32_t cw_lo = static_cast<uint32_t>(gid & 0xFFFFFFFFull);
                const uint32_t cw_hi = static_cast<uint32_t>(gid >> 32);
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    Uint4x32 rnd = philox4x32_10(cw_lo, cw_hi, static_cast<uint32_t>(tid),
                                                 static_cast<uint32_t>(b), seed_lo, seed_hi);
                    float g0, g1;
                    box_muller_pair_64bit(rnd.x, rnd.y, rnd.z, g0, g1);
                    float v0_ch = mu_llr + sigma_llr * g0;
                    float v1_ch = mu_llr + sigma_llr * g1;
                    if (ch_clip > 0.0f) {
                        v0_ch = fminf(fmaxf(v0_ch, -ch_clip), ch_clip);
                        v1_ch = fminf(fmaxf(v1_ch, -ch_clip), ch_clip);
                    }
                    smem_L[(b * 2 + 0) * 128 + tid] = v0_ch;
                    smem_L[(b * 2 + 1) * 128 + tid] = v1_ch;
                }
                #pragma unroll
                for (int p = 16; p < 20; ++p) {
                    smem_L[p * 128 + tid] = 0.0f;
                }
            }
            __syncthreads();

            float R6[NUM_DEG6_LAYERS][6];
            float R3[NUM_DEG3_LAYERS][3];

            uint32_t iters_used = max_iter;
            bool converged = false;

            for (uint32_t iter = 0; iter < max_iter; ++iter) {
                #pragma unroll
                for (int l = 0; l < NUM_DEG6_LAYERS; ++l) {
                    const int v0 = DEG6_LAYERS[l][0].col_base + ((tid + DEG6_LAYERS[l][0].shift) & 127);
                    const int v1 = DEG6_LAYERS[l][1].col_base + ((tid + DEG6_LAYERS[l][1].shift) & 127);
                    const int v2 = DEG6_LAYERS[l][2].col_base + ((tid + DEG6_LAYERS[l][2].shift) & 127);
                    const int v3 = DEG6_LAYERS[l][3].col_base + ((tid + DEG6_LAYERS[l][3].shift) & 127);
                    const int v4 = DEG6_LAYERS[l][4].col_base + ((tid + DEG6_LAYERS[l][4].shift) & 127);
                    const int v5 = DEG6_LAYERS[l][5].col_base + ((tid + DEG6_LAYERS[l][5].shift) & 127);

                    float q0 = smem_L[v0];
                    float q1 = smem_L[v1];
                    float q2 = smem_L[v2];
                    float q3 = smem_L[v3];
                    float q4 = smem_L[v4];
                    float q5 = smem_L[v5];

                    if (iter > 0) {
                        q0 -= R6[l][0];
                        q1 -= R6[l][1];
                        q2 -= R6[l][2];
                        q3 -= R6[l][3];
                        q4 -= R6[l][4];
                        q5 -= R6[l][5];
                    }

                    uint32_t s_tot = (f32_to_u32(q0) ^ f32_to_u32(q3))
                                   ^ (f32_to_u32(q1) ^ f32_to_u32(q4))
                                   ^ (f32_to_u32(q2) ^ f32_to_u32(q5));

                    float m03 = amin_star_f32_t<ALGO>(fabsf(q0), fabsf(q3), 0.0f);
                    float m14 = amin_star_f32_t<ALGO>(fabsf(q1), fabsf(q4), 0.0f);
                    float m25 = amin_star_f32_t<ALGO>(fabsf(q2), fabsf(q5), 0.0f);

                    float m_oth0 = amin_star_f32_t<ALGO>(m14, m25, 0.0f);
                    float r0_f = copysign_xor_f32(amin_star_f32_t<ALGO>(m_oth0, fabsf(q3), offset) * damping, s_tot ^ f32_to_u32(q0));
                    float r3_f = copysign_xor_f32(amin_star_f32_t<ALGO>(m_oth0, fabsf(q0), offset) * damping, s_tot ^ f32_to_u32(q3));

                    float m_oth1 = amin_star_f32_t<ALGO>(m03, m25, 0.0f);
                    float r1_f = copysign_xor_f32(amin_star_f32_t<ALGO>(m_oth1, fabsf(q4), offset) * damping, s_tot ^ f32_to_u32(q1));
                    float r4_f = copysign_xor_f32(amin_star_f32_t<ALGO>(m_oth1, fabsf(q1), offset) * damping, s_tot ^ f32_to_u32(q4));

                    float m_oth2 = amin_star_f32_t<ALGO>(m03, m14, 0.0f);
                    float r2_f = copysign_xor_f32(amin_star_f32_t<ALGO>(m_oth2, fabsf(q5), offset) * damping, s_tot ^ f32_to_u32(q2));
                    float r5_f = copysign_xor_f32(amin_star_f32_t<ALGO>(m_oth2, fabsf(q2), offset) * damping, s_tot ^ f32_to_u32(q5));

                    R6[l][0] = r0_f; R6[l][1] = r1_f; R6[l][2] = r2_f;
                    R6[l][3] = r3_f; R6[l][4] = r4_f; R6[l][5] = r5_f;

                    smem_L[v0] = q0 + r0_f;
                    smem_L[v1] = q1 + r1_f;
                    smem_L[v2] = q2 + r2_f;
                    smem_L[v3] = q3 + r3_f;
                    smem_L[v4] = q4 + r4_f;
                    smem_L[v5] = q5 + r5_f;
                    __syncthreads();
                }

                #pragma unroll
                for (int l = 0; l < NUM_DEG3_LAYERS; ++l) {
                    const int v0 = DEG3_LAYERS[l][0].col_base + ((tid + DEG3_LAYERS[l][0].shift) & 127);
                    const int v1 = DEG3_LAYERS[l][1].col_base + ((tid + DEG3_LAYERS[l][1].shift) & 127);
                    const int v2 = DEG3_LAYERS[l][2].col_base + ((tid + DEG3_LAYERS[l][2].shift) & 127);

                    float q0 = smem_L[v0];
                    float q1 = smem_L[v1];
                    float q2 = smem_L[v2];

                    if (iter > 0) {
                        q0 -= R3[l][0];
                        q1 -= R3[l][1];
                        q2 -= R3[l][2];
                    }

                    uint32_t s_tot = f32_to_u32(q0) ^ f32_to_u32(q1) ^ f32_to_u32(q2);

                    float r0_f = copysign_xor_f32(amin_star_f32_t<ALGO>(fabsf(q1), fabsf(q2), offset) * damping, s_tot ^ f32_to_u32(q0));
                    float r1_f = copysign_xor_f32(amin_star_f32_t<ALGO>(fabsf(q0), fabsf(q2), offset) * damping, s_tot ^ f32_to_u32(q1));
                    float r2_f = copysign_xor_f32(amin_star_f32_t<ALGO>(fabsf(q0), fabsf(q1), offset) * damping, s_tot ^ f32_to_u32(q2));

                    R3[l][0] = r0_f; R3[l][1] = r1_f; R3[l][2] = r2_f;

                    smem_L[v0] = q0 + r0_f;
                    smem_L[v1] = q1 + r1_f;
                    smem_L[v2] = q2 + r2_f;
                    __syncthreads();
                }

                uint32_t unsat = 0u;
                #pragma unroll
                for (int l = 0; l < NUM_DEG6_LAYERS; ++l) {
                    uint32_t p = f32_to_u32(smem_L[DEG6_LAYERS[l][0].col_base + ((tid + DEG6_LAYERS[l][0].shift) & 127)])
                               ^ f32_to_u32(smem_L[DEG6_LAYERS[l][1].col_base + ((tid + DEG6_LAYERS[l][1].shift) & 127)])
                               ^ f32_to_u32(smem_L[DEG6_LAYERS[l][2].col_base + ((tid + DEG6_LAYERS[l][2].shift) & 127)])
                               ^ f32_to_u32(smem_L[DEG6_LAYERS[l][3].col_base + ((tid + DEG6_LAYERS[l][3].shift) & 127)])
                               ^ f32_to_u32(smem_L[DEG6_LAYERS[l][4].col_base + ((tid + DEG6_LAYERS[l][4].shift) & 127)])
                               ^ f32_to_u32(smem_L[DEG6_LAYERS[l][5].col_base + ((tid + DEG6_LAYERS[l][5].shift) & 127)]);
                    unsat |= (p & 0x80000000u);
                }
                #pragma unroll
                for (int l = 0; l < NUM_DEG3_LAYERS; ++l) {
                    uint32_t p = f32_to_u32(smem_L[DEG3_LAYERS[l][0].col_base + ((tid + DEG3_LAYERS[l][0].shift) & 127)])
                               ^ f32_to_u32(smem_L[DEG3_LAYERS[l][1].col_base + ((tid + DEG3_LAYERS[l][1].shift) & 127)])
                               ^ f32_to_u32(smem_L[DEG3_LAYERS[l][2].col_base + ((tid + DEG3_LAYERS[l][2].shift) & 127)]);
                    unsat |= (p & 0x80000000u);
                }

                if (__syncthreads_or(unsat != 0u) == 0) {
                    iters_used = iter + 1;
                    converged = true;
                    break;
                }
            }

            uint32_t my_be = 0u;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                my_be += (f32_to_u32(smem_L[k * 128 + tid]) >> 31) & 1u;
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                my_be += __shfl_down_sync(0xFFFFFFFFu, my_be, offset);
            }
            __shared__ uint32_t s_warp_be[4];
            if ((tid & 31) == 0) s_warp_be[tid >> 5] = my_be;
            __syncthreads();

            if (is_verify) {
                float* dst = verify_llrs + cw_id * N_VNODES;
                #pragma unroll
                for (int k = 0; k < 20; ++k) {
                    dst[k * 128 + tid] = smem_L[k * 128 + tid];
                }
                if (tid == 0) {
                    uint32_t cw_be = s_warp_be[0] + s_warp_be[1] + s_warp_be[2] + s_warp_be[3];
                    verify_iters[cw_id] = iters_used;
                    verify_be[cw_id]    = cw_be;
                    verify_fe[cw_id]    = (!converged || cw_be > 0) ? 1u : 0u;
                }
                return;
            }

            if (tid == 0) {
                uint32_t cw_be = s_warp_be[0] + s_warp_be[1] + s_warp_be[2] + s_warp_be[3];
                local_blocks += 1;
                local_iters  += iters_used;
                if (!converged || cw_be > 0) {
                    local_fe += 1;
                    local_be += cw_be;
                }
            }
            __syncthreads();
        }

        if (tid == 0 && local_blocks > 0) {
            atomicAdd(&counters->blocks_done, static_cast<unsigned long long>(local_blocks));
            atomicAdd(&counters->total_iters, static_cast<unsigned long long>(local_iters));
            if (local_fe > 0) {
                atomicAdd(&counters->total_fe, static_cast<unsigned long long>(local_fe));
                atomicAdd(&counters->total_be, static_cast<unsigned long long>(local_be));
            }
        }
        if (is_verify) return;
    }
}

// ============================================================================
// KERNEL 3: Packed __half2 2-CW Native SIMD (10.24 KB SMEM + 60 __half2 regs)
// 2 independent codewords processed simultaneously per 128-thread block with
// per-lane convergence latching (zero post-convergence error measurement).
// ============================================================================
template <bool VERIFY, int ALGO>
__global__ void __launch_bounds__(128, 4)
ldpc_ar4ja_fp16x2_kernel(
    float mu_llr,
    float sigma_llr,
    float damping,
    float offset,
    float ch_clip,
    uint32_t max_iter,
    uint64_t max_blocks,
    uint64_t min_fe,
    uint64_t global_seed,
    uint64_t cw_offset,
    SimCounters* __restrict__ counters,
    __half2* __restrict__ verify_llrs,
    uint32_t* __restrict__ verify_iters,
    uint32_t* __restrict__ verify_fe,
    uint32_t* __restrict__ verify_be
) {
    __shared__ __half2 smem_L[N_VNODES];

    const int tid = threadIdx.x;
    const uint32_t seed_lo = static_cast<uint32_t>(global_seed & 0xFFFFFFFFull);
    const uint32_t seed_hi = static_cast<uint32_t>(global_seed >> 32);
    const __half2 h_damp   = __float2half2_rn(damping);
    const __half2 h_off    = __float2half2_rn(offset);
    const __half2 h_zero   = __float2half2_rn(0.0f);
    const __half2 h_pos512 = __float2half2_rn(512.0f);
    const __half2 h_neg512 = __float2half2_rn(-512.0f);

    while (true) {
        uint64_t cw_start = 0;
        uint64_t cw_end   = 0;

        if constexpr (VERIFY) {
            cw_start = static_cast<uint64_t>(blockIdx.x) * 2ull;
            cw_end   = cw_start + 2ull;
        } else {
            __shared__ uint64_t s_cw_base;
            __shared__ int s_stop;
            if (tid == 0) {
                unsigned long long cur_fe = atomicAdd(&counters->total_fe, 0ull);
                if (cur_fe >= min_fe) {
                    s_stop = 1;
                } else {
                    constexpr unsigned long long CHUNK = 32ull;
                    unsigned long long base = atomicAdd(&counters->blocks_claimed, CHUNK);
                    if (base >= max_blocks) {
                        s_stop = 1;
                    } else {
                        s_cw_base = base;
                        s_stop = 0;
                    }
                }
            }
            __syncthreads();
            if (s_stop) return;
            cw_start = s_cw_base;
            cw_end   = (cw_start + 32ull < max_blocks) ? (cw_start + 32ull) : max_blocks;
        }

        uint32_t local_blocks = 0;
        uint32_t local_fe     = 0;
        uint32_t local_be     = 0;
        uint32_t local_iters  = 0;

        for (uint64_t cw_id = cw_start; cw_id < cw_end; cw_id += 2) {
            if constexpr (!VERIFY) {
                if (cw_id > cw_start) {
                    __shared__ int s_early_fe;
                    if (tid == 0) {
                        s_early_fe = (atomicAdd(&counters->total_fe, 0ull) >= min_fe) ? 1 : 0;
                    }
                    __syncthreads();
                    if (s_early_fe) break;
                }
            }

            const bool has_cw1 = VERIFY ? true : (cw_id + 1 < cw_end);

            if constexpr (VERIFY) {
                const __half2* src = verify_llrs + static_cast<uint64_t>(blockIdx.x) * N_VNODES;
                #pragma unroll
                for (int k = 0; k < 20; ++k) {
                    smem_L[k * 128 + tid] = src[k * 128 + tid];
                }
            } else {
                const uint64_t gid0 = cw_offset + cw_id;
                const uint64_t gid1 = gid0 + 1;
                const uint32_t cw0_lo = static_cast<uint32_t>(gid0 & 0xFFFFFFFFull);
                const uint32_t cw0_hi = static_cast<uint32_t>(gid0 >> 32);
                const uint32_t cw1_lo = static_cast<uint32_t>(gid1 & 0xFFFFFFFFull);
                const uint32_t cw1_hi = static_cast<uint32_t>(gid1 >> 32);

                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    Uint4x32 r0 = philox4x32_10(cw0_lo, cw0_hi, static_cast<uint32_t>(tid),
                                                static_cast<uint32_t>(b), seed_lo, seed_hi);
                    Uint4x32 r1 = philox4x32_10(cw1_lo, cw1_hi, static_cast<uint32_t>(tid),
                                                static_cast<uint32_t>(b), seed_lo, seed_hi);
                    float a0, a1, b0, b1;
                    box_muller_pair_64bit(r0.x, r0.y, r0.z, a0, a1);
                    box_muller_pair_64bit(r1.x, r1.y, r1.z, b0, b1);
                    float va0 = mu_llr + sigma_llr * a0, vb0 = mu_llr + sigma_llr * b0;
                    float va1 = mu_llr + sigma_llr * a1, vb1 = mu_llr + sigma_llr * b1;
                    if (ch_clip > 0.0f) {
                        va0 = fminf(fmaxf(va0, -ch_clip), ch_clip);
                        vb0 = fminf(fmaxf(vb0, -ch_clip), ch_clip);
                        va1 = fminf(fmaxf(va1, -ch_clip), ch_clip);
                        vb1 = fminf(fmaxf(vb1, -ch_clip), ch_clip);
                    }
                    smem_L[(b * 2 + 0) * 128 + tid] = __floats2half2_rn(va0, vb0);
                    smem_L[(b * 2 + 1) * 128 + tid] = __floats2half2_rn(va1, vb1);
                }
                #pragma unroll
                for (int p = 16; p < 20; ++p) {
                    smem_L[p * 128 + tid] = h_zero;
                }
            }
            __syncthreads();

            __half2 R6[NUM_DEG6_LAYERS][6];
            __half2 R3[NUM_DEG3_LAYERS][3];

            uint32_t active_mask = has_cw1 ? 3u : 1u;
            uint32_t iters_cw0 = max_iter, iters_cw1 = max_iter;
            uint32_t be_cw0 = 0u, be_cw1 = 0u;
            bool conv_cw0 = false, conv_cw1 = false;

            for (uint32_t iter = 0; iter < max_iter; ++iter) {
                #pragma unroll
                for (int l = 0; l < NUM_DEG6_LAYERS; ++l) {
                    const int v0 = DEG6_LAYERS[l][0].col_base + ((tid + DEG6_LAYERS[l][0].shift) & 127);
                    const int v1 = DEG6_LAYERS[l][1].col_base + ((tid + DEG6_LAYERS[l][1].shift) & 127);
                    const int v2 = DEG6_LAYERS[l][2].col_base + ((tid + DEG6_LAYERS[l][2].shift) & 127);
                    const int v3 = DEG6_LAYERS[l][3].col_base + ((tid + DEG6_LAYERS[l][3].shift) & 127);
                    const int v4 = DEG6_LAYERS[l][4].col_base + ((tid + DEG6_LAYERS[l][4].shift) & 127);
                    const int v5 = DEG6_LAYERS[l][5].col_base + ((tid + DEG6_LAYERS[l][5].shift) & 127);

                    __half2 q0 = smem_L[v0];
                    __half2 q1 = smem_L[v1];
                    __half2 q2 = smem_L[v2];
                    __half2 q3 = smem_L[v3];
                    __half2 q4 = smem_L[v4];
                    __half2 q5 = smem_L[v5];

                    if (iter > 0) {
                        q0 = __hsub2(q0, R6[l][0]);
                        q1 = __hsub2(q1, R6[l][1]);
                        q2 = __hsub2(q2, R6[l][2]);
                        q3 = __hsub2(q3, R6[l][3]);
                        q4 = __hsub2(q4, R6[l][4]);
                        q5 = __hsub2(q5, R6[l][5]);
                    }

                    uint32_t s_tot = (h2_to_u32(q0) ^ h2_to_u32(q3))
                                   ^ (h2_to_u32(q1) ^ h2_to_u32(q4))
                                   ^ (h2_to_u32(q2) ^ h2_to_u32(q5));

                    __half2 m03 = amin_star_h2_t<ALGO>(__habs2(q0), __habs2(q3), h_zero);
                    __half2 m14 = amin_star_h2_t<ALGO>(__habs2(q1), __habs2(q4), h_zero);
                    __half2 m25 = amin_star_h2_t<ALGO>(__habs2(q2), __habs2(q5), h_zero);

                    __half2 m_oth0 = amin_star_h2_t<ALGO>(m14, m25, h_zero);
                    __half2 r0_h = copysign_xor_h2(__hmul2(amin_star_h2_t<ALGO>(m_oth0, __habs2(q3), h_off), h_damp), s_tot ^ h2_to_u32(q0));
                    __half2 r3_h = copysign_xor_h2(__hmul2(amin_star_h2_t<ALGO>(m_oth0, __habs2(q0), h_off), h_damp), s_tot ^ h2_to_u32(q3));

                    __half2 m_oth1 = amin_star_h2_t<ALGO>(m03, m25, h_zero);
                    __half2 r1_h = copysign_xor_h2(__hmul2(amin_star_h2_t<ALGO>(m_oth1, __habs2(q4), h_off), h_damp), s_tot ^ h2_to_u32(q1));
                    __half2 r4_h = copysign_xor_h2(__hmul2(amin_star_h2_t<ALGO>(m_oth1, __habs2(q1), h_off), h_damp), s_tot ^ h2_to_u32(q4));

                    __half2 m_oth2 = amin_star_h2_t<ALGO>(m03, m14, h_zero);
                    __half2 r2_h = copysign_xor_h2(__hmul2(amin_star_h2_t<ALGO>(m_oth2, __habs2(q5), h_off), h_damp), s_tot ^ h2_to_u32(q2));
                    __half2 r5_h = copysign_xor_h2(__hmul2(amin_star_h2_t<ALGO>(m_oth2, __habs2(q2), h_off), h_damp), s_tot ^ h2_to_u32(q5));

                    R6[l][0] = r0_h; R6[l][1] = r1_h; R6[l][2] = r2_h;
                    R6[l][3] = r3_h; R6[l][4] = r4_h; R6[l][5] = r5_h;

                    smem_L[v0] = __hmax2(__hmin2(__hadd2(q0, r0_h), h_pos512), h_neg512);
                    smem_L[v1] = __hmax2(__hmin2(__hadd2(q1, r1_h), h_pos512), h_neg512);
                    smem_L[v2] = __hmax2(__hmin2(__hadd2(q2, r2_h), h_pos512), h_neg512);
                    smem_L[v3] = __hmax2(__hmin2(__hadd2(q3, r3_h), h_pos512), h_neg512);
                    smem_L[v4] = __hmax2(__hmin2(__hadd2(q4, r4_h), h_pos512), h_neg512);
                    smem_L[v5] = __hmax2(__hmin2(__hadd2(q5, r5_h), h_pos512), h_neg512);
                    __syncthreads();
                }

                #pragma unroll
                for (int l = 0; l < NUM_DEG3_LAYERS; ++l) {
                    const int v0 = DEG3_LAYERS[l][0].col_base + ((tid + DEG3_LAYERS[l][0].shift) & 127);
                    const int v1 = DEG3_LAYERS[l][1].col_base + ((tid + DEG3_LAYERS[l][1].shift) & 127);
                    const int v2 = DEG3_LAYERS[l][2].col_base + ((tid + DEG3_LAYERS[l][2].shift) & 127);

                    __half2 q0 = smem_L[v0];
                    __half2 q1 = smem_L[v1];
                    __half2 q2 = smem_L[v2];

                    if (iter > 0) {
                        q0 = __hsub2(q0, R3[l][0]);
                        q1 = __hsub2(q1, R3[l][1]);
                        q2 = __hsub2(q2, R3[l][2]);
                    }

                    uint32_t s_tot = h2_to_u32(q0) ^ h2_to_u32(q1) ^ h2_to_u32(q2);

                    __half2 r0_h = copysign_xor_h2(__hmul2(amin_star_h2_t<ALGO>(__habs2(q1), __habs2(q2), h_off), h_damp), s_tot ^ h2_to_u32(q0));
                    __half2 r1_h = copysign_xor_h2(__hmul2(amin_star_h2_t<ALGO>(__habs2(q0), __habs2(q2), h_off), h_damp), s_tot ^ h2_to_u32(q1));
                    __half2 r2_h = copysign_xor_h2(__hmul2(amin_star_h2_t<ALGO>(__habs2(q0), __habs2(q1), h_off), h_damp), s_tot ^ h2_to_u32(q2));

                    R3[l][0] = r0_h; R3[l][1] = r1_h; R3[l][2] = r2_h;

                    smem_L[v0] = __hmax2(__hmin2(__hadd2(q0, r0_h), h_pos512), h_neg512);
                    smem_L[v1] = __hmax2(__hmin2(__hadd2(q1, r1_h), h_pos512), h_neg512);
                    smem_L[v2] = __hmax2(__hmin2(__hadd2(q2, r2_h), h_pos512), h_neg512);
                    __syncthreads();
                }

                uint32_t unsat_both = 0u;
                #pragma unroll
                for (int l = 0; l < NUM_DEG6_LAYERS; ++l) {
                    uint32_t p = h2_to_u32(smem_L[DEG6_LAYERS[l][0].col_base + ((tid + DEG6_LAYERS[l][0].shift) & 127)])
                               ^ h2_to_u32(smem_L[DEG6_LAYERS[l][1].col_base + ((tid + DEG6_LAYERS[l][1].shift) & 127)])
                               ^ h2_to_u32(smem_L[DEG6_LAYERS[l][2].col_base + ((tid + DEG6_LAYERS[l][2].shift) & 127)])
                               ^ h2_to_u32(smem_L[DEG6_LAYERS[l][3].col_base + ((tid + DEG6_LAYERS[l][3].shift) & 127)])
                               ^ h2_to_u32(smem_L[DEG6_LAYERS[l][4].col_base + ((tid + DEG6_LAYERS[l][4].shift) & 127)])
                               ^ h2_to_u32(smem_L[DEG6_LAYERS[l][5].col_base + ((tid + DEG6_LAYERS[l][5].shift) & 127)]);
                    unsat_both |= (p & 0x80008000u);
                }
                #pragma unroll
                for (int l = 0; l < NUM_DEG3_LAYERS; ++l) {
                    uint32_t p = h2_to_u32(smem_L[DEG3_LAYERS[l][0].col_base + ((tid + DEG3_LAYERS[l][0].shift) & 127)])
                               ^ h2_to_u32(smem_L[DEG3_LAYERS[l][1].col_base + ((tid + DEG3_LAYERS[l][1].shift) & 127)])
                               ^ h2_to_u32(smem_L[DEG3_LAYERS[l][2].col_base + ((tid + DEG3_LAYERS[l][2].shift) & 127)]);
                    unsat_both |= (p & 0x80008000u);
                }

                if ((active_mask & 1u) && (__syncthreads_or((unsat_both & 0x00008000u) != 0u) == 0)) {
                    uint32_t my_be = 0u;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) my_be += (h2_to_u32(smem_L[k * 128 + tid]) >> 15) & 1u;
                    for (int off = 16; off > 0; off >>= 1) my_be += __shfl_down_sync(0xFFFFFFFFu, my_be, off);
                    __shared__ uint32_t s_w0[4];
                    if ((tid & 31) == 0) s_w0[tid >> 5] = my_be;
                    __syncthreads();
                    if (tid == 0) be_cw0 = s_w0[0] + s_w0[1] + s_w0[2] + s_w0[3];
                    iters_cw0 = iter + 1;
                    conv_cw0 = true;
                    active_mask &= ~1u;
                }
                if ((active_mask & 2u) && (__syncthreads_or((unsat_both & 0x80000000u) != 0u) == 0)) {
                    uint32_t my_be = 0u;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) my_be += (h2_to_u32(smem_L[k * 128 + tid]) >> 31) & 1u;
                    for (int off = 16; off > 0; off >>= 1) my_be += __shfl_down_sync(0xFFFFFFFFu, my_be, off);
                    __shared__ uint32_t s_w1[4];
                    if ((tid & 31) == 0) s_w1[tid >> 5] = my_be;
                    __syncthreads();
                    if (tid == 0) be_cw1 = s_w1[0] + s_w1[1] + s_w1[2] + s_w1[3];
                    iters_cw1 = iter + 1;
                    conv_cw1 = true;
                    active_mask &= ~2u;
                }
                if (active_mask == 0u) break;
            }

            if (active_mask & 1u) {
                uint32_t my_be = 0u;
                #pragma unroll
                for (int k = 0; k < 8; ++k) my_be += (h2_to_u32(smem_L[k * 128 + tid]) >> 15) & 1u;
                for (int off = 16; off > 0; off >>= 1) my_be += __shfl_down_sync(0xFFFFFFFFu, my_be, off);
                __shared__ uint32_t s_w0[4];
                if ((tid & 31) == 0) s_w0[tid >> 5] = my_be;
                __syncthreads();
                if (tid == 0) be_cw0 = s_w0[0] + s_w0[1] + s_w0[2] + s_w0[3];
            }
            if (active_mask & 2u) {
                uint32_t my_be = 0u;
                #pragma unroll
                for (int k = 0; k < 8; ++k) my_be += (h2_to_u32(smem_L[k * 128 + tid]) >> 31) & 1u;
                for (int off = 16; off > 0; off >>= 1) my_be += __shfl_down_sync(0xFFFFFFFFu, my_be, off);
                __shared__ uint32_t s_w1[4];
                if ((tid & 31) == 0) s_w1[tid >> 5] = my_be;
                __syncthreads();
                if (tid == 0) be_cw1 = s_w1[0] + s_w1[1] + s_w1[2] + s_w1[3];
            }

            if constexpr (VERIFY) {
                __half2* dst = verify_llrs + static_cast<uint64_t>(blockIdx.x) * N_VNODES;
                #pragma unroll
                for (int k = 0; k < 20; ++k) {
                    dst[k * 128 + tid] = smem_L[k * 128 + tid];
                }
                if (tid == 0) {
                    verify_iters[cw_id]     = iters_cw0;
                    verify_be[cw_id]        = be_cw0;
                    verify_fe[cw_id]        = (!conv_cw0 || be_cw0 > 0) ? 1u : 0u;
                    verify_iters[cw_id + 1] = iters_cw1;
                    verify_be[cw_id + 1]    = be_cw1;
                    verify_fe[cw_id + 1]    = (!conv_cw1 || be_cw1 > 0) ? 1u : 0u;
                }
                return;
            }

            if (tid == 0) {
                local_blocks += 1;
                local_iters  += iters_cw0;
                if (!conv_cw0 || be_cw0 > 0) { local_fe += 1; local_be += be_cw0; }
                if (has_cw1) {
                    local_blocks += 1;
                    local_iters  += iters_cw1;
                    if (!conv_cw1 || be_cw1 > 0) { local_fe += 1; local_be += be_cw1; }
                }
            }
            __syncthreads();
        }

        if constexpr (VERIFY) return;

        if (tid == 0 && local_blocks > 0) {
            atomicAdd(&counters->blocks_done, static_cast<unsigned long long>(local_blocks));
            atomicAdd(&counters->total_iters, static_cast<unsigned long long>(local_iters));
            if (local_fe > 0) {
                atomicAdd(&counters->total_fe, static_cast<unsigned long long>(local_fe));
                atomicAdd(&counters->total_be, static_cast<unsigned long long>(local_be));
            }
        }
    }
}

// ============================================================================
// GOLDEN CPU REFERENCE DECODER (for --verify Gatekeeper)
// ============================================================================
struct CpuResult {
    uint32_t iters;
    uint32_t fe;
    uint32_t be;
};

static CpuResult decode_cpu_bf16(std::vector<uint16_t>& L, uint32_t max_iter, float damping) {
    uint16_t R6[NUM_DEG6_LAYERS][Z_CIRC][6];
    uint16_t R3[NUM_DEG3_LAYERS][Z_CIRC][3];
    std::memset(R6, 0, sizeof(R6));
    std::memset(R3, 0, sizeof(R3));

    uint32_t iters_used = max_iter;
    bool converged = false;

    for (uint32_t iter = 0; iter < max_iter; ++iter) {
        for (int l = 0; l < NUM_DEG6_LAYERS; ++l) {
            for (int c = 0; c < Z_CIRC; ++c) {
                int v[6];
                float q[6];
                for (int d = 0; d < 6; ++d) {
                    v[d] = DEG6_LAYERS[l][d].col_base + ((c + DEG6_LAYERS[l][d].shift) & 127);
                    q[d] = bf16_to_f32(L[v[d]]);
                    if (iter > 0) q[d] = round_bf16_f32(q[d] - bf16_to_f32(R6[l][c][d]));
                }
                uint32_t s_tot = (f32_to_u32(q[0]) ^ f32_to_u32(q[3]))
                               ^ (f32_to_u32(q[1]) ^ f32_to_u32(q[4]))
                               ^ (f32_to_u32(q[2]) ^ f32_to_u32(q[5]));
                float m03 = amin_star_f32(std::fabs(q[0]), std::fabs(q[3]));
                float m14 = amin_star_f32(std::fabs(q[1]), std::fabs(q[4]));
                float m25 = amin_star_f32(std::fabs(q[2]), std::fabs(q[5]));

                float m_oth0 = amin_star_f32(m14, m25);
                float r[6];
                r[0] = round_bf16_f32(copysign_xor_f32(amin_star_f32(m_oth0, std::fabs(q[3])) * damping, s_tot ^ f32_to_u32(q[0])));
                r[3] = round_bf16_f32(copysign_xor_f32(amin_star_f32(m_oth0, std::fabs(q[0])) * damping, s_tot ^ f32_to_u32(q[3])));

                float m_oth1 = amin_star_f32(m03, m25);
                r[1] = round_bf16_f32(copysign_xor_f32(amin_star_f32(m_oth1, std::fabs(q[4])) * damping, s_tot ^ f32_to_u32(q[1])));
                r[4] = round_bf16_f32(copysign_xor_f32(amin_star_f32(m_oth1, std::fabs(q[1])) * damping, s_tot ^ f32_to_u32(q[4])));

                float m_oth2 = amin_star_f32(m03, m14);
                r[2] = round_bf16_f32(copysign_xor_f32(amin_star_f32(m_oth2, std::fabs(q[5])) * damping, s_tot ^ f32_to_u32(q[2])));
                r[5] = round_bf16_f32(copysign_xor_f32(amin_star_f32(m_oth2, std::fabs(q[2])) * damping, s_tot ^ f32_to_u32(q[5])));

                for (int d = 0; d < 6; ++d) {
                    R6[l][c][d] = f32_to_bf16_rne(r[d]);
                    L[v[d]]     = f32_to_bf16_rne(q[d] + r[d]);
                }
            }
        }
        for (int l = 0; l < NUM_DEG3_LAYERS; ++l) {
            for (int c = 0; c < Z_CIRC; ++c) {
                int v[3];
                float q[3];
                for (int d = 0; d < 3; ++d) {
                    v[d] = DEG3_LAYERS[l][d].col_base + ((c + DEG3_LAYERS[l][d].shift) & 127);
                    q[d] = bf16_to_f32(L[v[d]]);
                    if (iter > 0) q[d] = round_bf16_f32(q[d] - bf16_to_f32(R3[l][c][d]));
                }
                uint32_t s_tot = f32_to_u32(q[0]) ^ f32_to_u32(q[1]) ^ f32_to_u32(q[2]);
                float r[3];
                r[0] = round_bf16_f32(copysign_xor_f32(amin_star_f32(std::fabs(q[1]), std::fabs(q[2])) * damping, s_tot ^ f32_to_u32(q[0])));
                r[1] = round_bf16_f32(copysign_xor_f32(amin_star_f32(std::fabs(q[0]), std::fabs(q[2])) * damping, s_tot ^ f32_to_u32(q[1])));
                r[2] = round_bf16_f32(copysign_xor_f32(amin_star_f32(std::fabs(q[0]), std::fabs(q[1])) * damping, s_tot ^ f32_to_u32(q[2])));
                for (int d = 0; d < 3; ++d) {
                    R3[l][c][d] = f32_to_bf16_rne(r[d]);
                    L[v[d]]     = f32_to_bf16_rne(q[d] + r[d]);
                }
            }
        }
        bool ok = true;
        for (int l = 0; l < NUM_DEG6_LAYERS && ok; ++l) {
            for (int c = 0; c < Z_CIRC; ++c) {
                uint16_t p = 0;
                for (int d = 0; d < 6; ++d)
                    p ^= L[DEG6_LAYERS[l][d].col_base + ((c + DEG6_LAYERS[l][d].shift) & 127)];
                if (p & 0x8000u) { ok = false; break; }
            }
        }
        for (int l = 0; l < NUM_DEG3_LAYERS && ok; ++l) {
            for (int c = 0; c < Z_CIRC; ++c) {
                uint16_t p = 0;
                for (int d = 0; d < 3; ++d)
                    p ^= L[DEG3_LAYERS[l][d].col_base + ((c + DEG3_LAYERS[l][d].shift) & 127)];
                if (p & 0x8000u) { ok = false; break; }
            }
        }
        if (ok) { iters_used = iter + 1; converged = true; break; }
    }
    uint32_t be = 0;
    for (int v = 0; v < K_INFO; ++v) be += (L[v] >> 15) & 1u;
    return {iters_used, (!converged || be > 0) ? 1u : 0u, be};
}

static CpuResult decode_cpu_fp32(std::vector<float>& L, uint32_t max_iter, float damping) {
    float R6[NUM_DEG6_LAYERS][Z_CIRC][6];
    float R3[NUM_DEG3_LAYERS][Z_CIRC][3];
    std::memset(R6, 0, sizeof(R6));
    std::memset(R3, 0, sizeof(R3));

    uint32_t iters_used = max_iter;
    bool converged = false;

    for (uint32_t iter = 0; iter < max_iter; ++iter) {
        for (int l = 0; l < NUM_DEG6_LAYERS; ++l) {
            for (int c = 0; c < Z_CIRC; ++c) {
                int v[6];
                float q[6];
                for (int d = 0; d < 6; ++d) {
                    v[d] = DEG6_LAYERS[l][d].col_base + ((c + DEG6_LAYERS[l][d].shift) & 127);
                    q[d] = L[v[d]] - (iter > 0 ? R6[l][c][d] : 0.0f);
                }
                uint32_t s_tot = (f32_to_u32(q[0]) ^ f32_to_u32(q[3]))
                               ^ (f32_to_u32(q[1]) ^ f32_to_u32(q[4]))
                               ^ (f32_to_u32(q[2]) ^ f32_to_u32(q[5]));
                float m03 = amin_star_f32(std::fabs(q[0]), std::fabs(q[3]));
                float m14 = amin_star_f32(std::fabs(q[1]), std::fabs(q[4]));
                float m25 = amin_star_f32(std::fabs(q[2]), std::fabs(q[5]));

                float m_oth0 = amin_star_f32(m14, m25);
                float r[6];
                r[0] = copysign_xor_f32(amin_star_f32(m_oth0, std::fabs(q[3])) * damping, s_tot ^ f32_to_u32(q[0]));
                r[3] = copysign_xor_f32(amin_star_f32(m_oth0, std::fabs(q[0])) * damping, s_tot ^ f32_to_u32(q[3]));

                float m_oth1 = amin_star_f32(m03, m25);
                r[1] = copysign_xor_f32(amin_star_f32(m_oth1, std::fabs(q[4])) * damping, s_tot ^ f32_to_u32(q[1]));
                r[4] = copysign_xor_f32(amin_star_f32(m_oth1, std::fabs(q[1])) * damping, s_tot ^ f32_to_u32(q[4]));

                float m_oth2 = amin_star_f32(m03, m14);
                r[2] = copysign_xor_f32(amin_star_f32(m_oth2, std::fabs(q[5])) * damping, s_tot ^ f32_to_u32(q[2]));
                r[5] = copysign_xor_f32(amin_star_f32(m_oth2, std::fabs(q[2])) * damping, s_tot ^ f32_to_u32(q[5]));

                for (int d = 0; d < 6; ++d) {
                    R6[l][c][d] = r[d];
                    L[v[d]]     = q[d] + r[d];
                }
            }
        }
        for (int l = 0; l < NUM_DEG3_LAYERS; ++l) {
            for (int c = 0; c < Z_CIRC; ++c) {
                int v[3];
                float q[3];
                for (int d = 0; d < 3; ++d) {
                    v[d] = DEG3_LAYERS[l][d].col_base + ((c + DEG3_LAYERS[l][d].shift) & 127);
                    q[d] = L[v[d]] - (iter > 0 ? R3[l][c][d] : 0.0f);
                }
                uint32_t s_tot = f32_to_u32(q[0]) ^ f32_to_u32(q[1]) ^ f32_to_u32(q[2]);
                float r[3];
                r[0] = copysign_xor_f32(amin_star_f32(std::fabs(q[1]), std::fabs(q[2])) * damping, s_tot ^ f32_to_u32(q[0]));
                r[1] = copysign_xor_f32(amin_star_f32(std::fabs(q[0]), std::fabs(q[2])) * damping, s_tot ^ f32_to_u32(q[1]));
                r[2] = copysign_xor_f32(amin_star_f32(std::fabs(q[0]), std::fabs(q[1])) * damping, s_tot ^ f32_to_u32(q[2]));
                for (int d = 0; d < 3; ++d) {
                    R3[l][c][d] = r[d];
                    L[v[d]]     = q[d] + r[d];
                }
            }
        }
        bool ok = true;
        for (int l = 0; l < NUM_DEG6_LAYERS && ok; ++l) {
            for (int c = 0; c < Z_CIRC; ++c) {
                uint32_t p = 0;
                for (int d = 0; d < 6; ++d)
                    p ^= f32_to_u32(L[DEG6_LAYERS[l][d].col_base + ((c + DEG6_LAYERS[l][d].shift) & 127)]);
                if (p & 0x80000000u) { ok = false; break; }
            }
        }
        for (int l = 0; l < NUM_DEG3_LAYERS && ok; ++l) {
            for (int c = 0; c < Z_CIRC; ++c) {
                uint32_t p = 0;
                for (int d = 0; d < 3; ++d)
                    p ^= f32_to_u32(L[DEG3_LAYERS[l][d].col_base + ((c + DEG3_LAYERS[l][d].shift) & 127)]);
                if (p & 0x80000000u) { ok = false; break; }
            }
        }
        if (ok) { iters_used = iter + 1; converged = true; break; }
    }
    uint32_t be = 0;
    for (int v = 0; v < K_INFO; ++v) be += (f32_to_u32(L[v]) >> 31) & 1u;
    return {iters_used, (!converged || be > 0) ? 1u : 0u, be};
}

// Host FP16 helpers matching Blackwell __half2 semantics bit-for-bit
static inline uint16_t half_to_u16(__half h) {
    uint16_t u;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}
static inline __half u16_to_half(uint16_t u) {
    __half h;
    std::memcpy(static_cast<void*>(&h), &u, sizeof(h));
    return h;
}
static inline __half h_abs(__half a) { return u16_to_half(half_to_u16(a) & 0x7FFFu); }
static inline __half h_min(__half a, __half b) { return (__half2float(a) <= __half2float(b)) ? a : b; }
static inline __half h_max(__half a, __half b) { return (__half2float(a) >= __half2float(b)) ? a : b; }
static inline __half h_add(__half a, __half b) { return __float2half_rn(__half2float(a) + __half2float(b)); }
static inline __half h_sub(__half a, __half b) { return __float2half_rn(__half2float(a) - __half2float(b)); }
static inline __half h_mul(__half a, __half b) { return __float2half_rn(__half2float(a) * __half2float(b)); }
static inline __half h_fma(__half a, __half b, __half c) {
    return __float2half_rn(std::fma(__half2float(a), __half2float(b), __half2float(c)));
}
static inline __half h_copysign_xor(__half mag, uint16_t sign_bits) {
    return u16_to_half((half_to_u16(mag) & 0x7FFFu) | (sign_bits & 0x8000u));
}
static inline __half amin_star_h1(__half a, __half b) {
    const __half zero = __float2half_rn(0.0f);
    const __half c1_i = __float2half_rn(0.69315f);
    const __half c1_s = __float2half_rn(-0.4000f);
    const __half c2_i = __float2half_rn(0.65715f);
    const __half c2_s = __float2half_rn(-0.3280f);
    __half min_v = h_min(a, b);
    __half max_v = h_max(a, b);
    __half diff  = h_sub(max_v, min_v);
    __half line1 = h_fma(c1_s, diff, c1_i);
    __half line2 = h_fma(c2_s, diff, c2_i);
    __half corr  = h_max(h_max(line1, line2), zero);
    return h_max(h_sub(min_v, corr), zero);
}

static void decode_cpu_fp16_pair(
    std::vector<__half>& L0, std::vector<__half>& L1,
    uint32_t max_iter, float damping,
    CpuResult& res0, CpuResult& res1
) {
    __half R6_0[NUM_DEG6_LAYERS][Z_CIRC][6], R6_1[NUM_DEG6_LAYERS][Z_CIRC][6];
    __half R3_0[NUM_DEG3_LAYERS][Z_CIRC][3], R3_1[NUM_DEG3_LAYERS][Z_CIRC][3];
    std::memset(R6_0, 0, sizeof(R6_0)); std::memset(R6_1, 0, sizeof(R6_1));
    std::memset(R3_0, 0, sizeof(R3_0)); std::memset(R3_1, 0, sizeof(R3_1));

    const __half h_damp   = __float2half_rn(damping);
    const __half h_pos512 = __float2half_rn(512.0f);
    const __half h_neg512 = __float2half_rn(-512.0f);

    uint32_t active_mask = 3u;
    uint32_t iters0 = max_iter, iters1 = max_iter;
    uint32_t be0 = 0u, be1 = 0u;
    bool conv0 = false, conv1 = false;

    auto step_lane = [&](std::vector<__half>& L,
                         __half (&R6)[NUM_DEG6_LAYERS][Z_CIRC][6],
                         __half (&R3)[NUM_DEG3_LAYERS][Z_CIRC][3],
                         uint32_t iter) -> bool {
        for (int l = 0; l < NUM_DEG6_LAYERS; ++l) {
            for (int c = 0; c < Z_CIRC; ++c) {
                int v[6];
                __half q[6];
                for (int d = 0; d < 6; ++d) {
                    v[d] = DEG6_LAYERS[l][d].col_base + ((c + DEG6_LAYERS[l][d].shift) & 127);
                    q[d] = (iter > 0) ? h_sub(L[v[d]], R6[l][c][d]) : L[v[d]];
                }
                uint16_t s_tot = (half_to_u16(q[0]) ^ half_to_u16(q[3]))
                               ^ (half_to_u16(q[1]) ^ half_to_u16(q[4]))
                               ^ (half_to_u16(q[2]) ^ half_to_u16(q[5]));
                __half m03 = amin_star_h1(h_abs(q[0]), h_abs(q[3]));
                __half m14 = amin_star_h1(h_abs(q[1]), h_abs(q[4]));
                __half m25 = amin_star_h1(h_abs(q[2]), h_abs(q[5]));
                __half m_oth0 = amin_star_h1(m14, m25);
                __half r[6];
                r[0] = h_copysign_xor(h_mul(amin_star_h1(m_oth0, h_abs(q[3])), h_damp), s_tot ^ half_to_u16(q[0]));
                r[3] = h_copysign_xor(h_mul(amin_star_h1(m_oth0, h_abs(q[0])), h_damp), s_tot ^ half_to_u16(q[3]));
                __half m_oth1 = amin_star_h1(m03, m25);
                r[1] = h_copysign_xor(h_mul(amin_star_h1(m_oth1, h_abs(q[4])), h_damp), s_tot ^ half_to_u16(q[1]));
                r[4] = h_copysign_xor(h_mul(amin_star_h1(m_oth1, h_abs(q[1])), h_damp), s_tot ^ half_to_u16(q[4]));
                __half m_oth2 = amin_star_h1(m03, m14);
                r[2] = h_copysign_xor(h_mul(amin_star_h1(m_oth2, h_abs(q[5])), h_damp), s_tot ^ half_to_u16(q[2]));
                r[5] = h_copysign_xor(h_mul(amin_star_h1(m_oth2, h_abs(q[2])), h_damp), s_tot ^ half_to_u16(q[5]));
                for (int d = 0; d < 6; ++d) {
                    R6[l][c][d] = r[d];
                    L[v[d]] = h_max(h_min(h_add(q[d], r[d]), h_pos512), h_neg512);
                }
            }
        }
        for (int l = 0; l < NUM_DEG3_LAYERS; ++l) {
            for (int c = 0; c < Z_CIRC; ++c) {
                int v[3];
                __half q[3];
                for (int d = 0; d < 3; ++d) {
                    v[d] = DEG3_LAYERS[l][d].col_base + ((c + DEG3_LAYERS[l][d].shift) & 127);
                    q[d] = (iter > 0) ? h_sub(L[v[d]], R3[l][c][d]) : L[v[d]];
                }
                uint16_t s_tot = half_to_u16(q[0]) ^ half_to_u16(q[1]) ^ half_to_u16(q[2]);
                __half r[3];
                r[0] = h_copysign_xor(h_mul(amin_star_h1(h_abs(q[1]), h_abs(q[2])), h_damp), s_tot ^ half_to_u16(q[0]));
                r[1] = h_copysign_xor(h_mul(amin_star_h1(h_abs(q[0]), h_abs(q[2])), h_damp), s_tot ^ half_to_u16(q[1]));
                r[2] = h_copysign_xor(h_mul(amin_star_h1(h_abs(q[0]), h_abs(q[1])), h_damp), s_tot ^ half_to_u16(q[2]));
                for (int d = 0; d < 3; ++d) {
                    R3[l][c][d] = r[d];
                    L[v[d]] = h_max(h_min(h_add(q[d], r[d]), h_pos512), h_neg512);
                }
            }
        }
        for (int l = 0; l < NUM_DEG6_LAYERS; ++l) {
            for (int c = 0; c < Z_CIRC; ++c) {
                uint16_t p = 0;
                for (int d = 0; d < 6; ++d)
                    p ^= half_to_u16(L[DEG6_LAYERS[l][d].col_base + ((c + DEG6_LAYERS[l][d].shift) & 127)]);
                if (p & 0x8000u) return false;
            }
        }
        for (int l = 0; l < NUM_DEG3_LAYERS; ++l) {
            for (int c = 0; c < Z_CIRC; ++c) {
                uint16_t p = 0;
                for (int d = 0; d < 3; ++d)
                    p ^= half_to_u16(L[DEG3_LAYERS[l][d].col_base + ((c + DEG3_LAYERS[l][d].shift) & 127)]);
                if (p & 0x8000u) return false;
            }
        }
        return true;
    };

    for (uint32_t iter = 0; iter < max_iter; ++iter) {
        bool ok0 = step_lane(L0, R6_0, R3_0, iter);
        bool ok1 = step_lane(L1, R6_1, R3_1, iter);
        if ((active_mask & 1u) && ok0) {
            be0 = 0u; for (int v = 0; v < K_INFO; ++v) be0 += (half_to_u16(L0[v]) >> 15) & 1u;
            iters0 = iter + 1; conv0 = true; active_mask &= ~1u;
        }
        if ((active_mask & 2u) && ok1) {
            be1 = 0u; for (int v = 0; v < K_INFO; ++v) be1 += (half_to_u16(L1[v]) >> 15) & 1u;
            iters1 = iter + 1; conv1 = true; active_mask &= ~2u;
        }
        if (active_mask == 0u) break;
    }
    if (active_mask & 1u) { be0 = 0u; for (int v = 0; v < K_INFO; ++v) be0 += (half_to_u16(L0[v]) >> 15) & 1u; }
    if (active_mask & 2u) { be1 = 0u; for (int v = 0; v < K_INFO; ++v) be1 += (half_to_u16(L1[v]) >> 15) & 1u; }
    res0 = {iters0, (!conv0 || be0 > 0) ? 1u : 0u, be0};
    res1 = {iters1, (!conv1 || be1 > 0) ? 1u : 0u, be1};
}

// ============================================================================
// VERIFICATION GATEKEEPER (--verify)
// ============================================================================
static int run_verification(float damping, uint64_t seed) {
    constexpr int NUM_CW = 64;
    const double snrs[2] = {1.4, 2.0};
    const uint32_t iter_tests[3] = {1, 5, 200};

    std::cout << "================================================================\n";
    std::cout << " GATEKEEPER DIFFERENTIAL VERIFICATION (CPU Golden vs GB10 GPU)\n";
    std::cout << " Codewords: " << NUM_CW << " | Damping: " << damping << "\n";
    std::cout << "================================================================\n";

    uint16_t* d_bf16 = nullptr;
    float*    d_fp32 = nullptr;
    __half2*  d_h2   = nullptr;
    uint32_t *d_iters = nullptr, *d_fe = nullptr, *d_be = nullptr;
    SimCounters* d_cnt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bf16, NUM_CW * N_VNODES * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_fp32, NUM_CW * N_VNODES * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_h2,   (NUM_CW / 2) * N_VNODES * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&d_iters, NUM_CW * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_fe, NUM_CW * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_be, NUM_CW * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(SimCounters)));

    int total_failures = 0;
    const uint32_t seed_lo = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    const uint32_t seed_hi = static_cast<uint32_t>(seed >> 32);

    for (double ebn0 : snrs) {
        double snr_lin = std::pow(10.0, ebn0 / 10.0);
        float mu    = static_cast<float>(2.0 * snr_lin);
        float sigma = static_cast<float>(std::sqrt(4.0 * snr_lin));

        std::vector<float>    init_fp32(NUM_CW * N_VNODES, 0.0f);
        std::vector<uint16_t> init_bf16(NUM_CW * N_VNODES, 0u);
        for (int cw = 0; cw < NUM_CW; ++cw) {
            for (int tid = 0; tid < 128; ++tid) {
                for (int b = 0; b < 8; ++b) {
                    Uint4x32 rnd = philox4x32_10(static_cast<uint32_t>(cw), 0u,
                                                 static_cast<uint32_t>(tid),
                                                 static_cast<uint32_t>(b), seed_lo, seed_hi);
                    float g[2];
                    box_muller_pair_64bit(rnd.x, rnd.y, rnd.z, g[0], g[1]);
                    for (int j = 0; j < 2; ++j) {
                        int idx = cw * N_VNODES + (b * 2 + j) * 128 + tid;
                        float val = mu + sigma * g[j];
                        init_fp32[idx] = val;
                        init_bf16[idx] = f32_to_bf16_rne(val);
                    }
                }
            }
        }

        for (uint32_t max_it : iter_tests) {
            CUDA_CHECK(cudaMemcpy(d_bf16, init_bf16.data(), init_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            ldpc_ar4ja_bf16_kernel<ALGO_AMIN2><<<NUM_CW, 128>>>(mu, sigma, damping, 0.0f, 0.0f, max_it, NUM_CW, NUM_CW, seed, 0ull,
                                                    d_cnt, d_bf16, d_iters, d_fe, d_be);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<uint16_t> gpu_bf16(NUM_CW * N_VNODES);
            std::vector<uint32_t> g_iters(NUM_CW), g_fe(NUM_CW), g_be(NUM_CW);
            CUDA_CHECK(cudaMemcpy(gpu_bf16.data(), d_bf16, gpu_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_iters.data(), d_iters, NUM_CW * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_fe.data(), d_fe, NUM_CW * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_be.data(), d_be, NUM_CW * sizeof(uint32_t), cudaMemcpyDeviceToHost));

            uint64_t bf16_mismatches = 0;
            uint32_t meta_mismatches = 0;
            for (int cw = 0; cw < NUM_CW; ++cw) {
                std::vector<uint16_t> cpu_L(init_bf16.begin() + cw * N_VNODES, init_bf16.begin() + (cw + 1) * N_VNODES);
                CpuResult cr = decode_cpu_bf16(cpu_L, max_it, damping);
                if (cr.iters != g_iters[cw] || cr.fe != g_fe[cw] || cr.be != g_be[cw]) meta_mismatches++;
                for (int v = 0; v < N_VNODES; ++v) {
                    if (cpu_L[v] != gpu_bf16[cw * N_VNODES + v]) bf16_mismatches++;
                }
            }
            std::cout << "  [BF16-RNE] Eb/N0=" << std::fixed << std::setprecision(1) << ebn0
                      << " dB | max_iter=" << std::setw(3) << max_it
                      << " | LLR mismatches=" << bf16_mismatches
                      << " | meta mismatches=" << meta_mismatches
                      << " -> " << ((bf16_mismatches == 0 && meta_mismatches == 0) ? "PASS (BIT-EXACT)" : "FAIL")
                      << "\n";
            if (bf16_mismatches || meta_mismatches) total_failures++;

            CUDA_CHECK(cudaMemcpy(d_fp32, init_fp32.data(), init_fp32.size() * sizeof(float), cudaMemcpyHostToDevice));
            ldpc_ar4ja_fp32_kernel<ALGO_AMIN2><<<NUM_CW, 128>>>(mu, sigma, damping, 0.0f, 0.0f, max_it, NUM_CW, NUM_CW, seed, 0ull,
                                                    d_cnt, d_fp32, d_iters, d_fe, d_be);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> gpu_fp32(NUM_CW * N_VNODES);
            CUDA_CHECK(cudaMemcpy(gpu_fp32.data(), d_fp32, gpu_fp32.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_iters.data(), d_iters, NUM_CW * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_fe.data(), d_fe, NUM_CW * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_be.data(), d_be, NUM_CW * sizeof(uint32_t), cudaMemcpyDeviceToHost));

            double max_abs_diff = 0.0;
            uint32_t fp32_meta_mismatches = 0;
            for (int cw = 0; cw < NUM_CW; ++cw) {
                std::vector<float> cpu_L(init_fp32.begin() + cw * N_VNODES, init_fp32.begin() + (cw + 1) * N_VNODES);
                CpuResult cr = decode_cpu_fp32(cpu_L, max_it, damping);
                if (cr.iters != g_iters[cw] || cr.fe != g_fe[cw] || cr.be != g_be[cw]) fp32_meta_mismatches++;
                for (int v = 0; v < N_VNODES; ++v) {
                    double d = std::fabs(static_cast<double>(cpu_L[v]) - static_cast<double>(gpu_fp32[cw * N_VNODES + v]));
                    if (d > max_abs_diff) max_abs_diff = d;
                }
            }
            bool fp32_ok = (fp32_meta_mismatches == 0 && max_abs_diff < 1e-4);
            std::cout << "  [FP32    ] Eb/N0=" << std::fixed << std::setprecision(1) << ebn0
                      << " dB | max_iter=" << std::setw(3) << max_it
                      << " | max_abs_diff=" << std::scientific << std::setprecision(2) << max_abs_diff
                      << " | meta mismatches=" << fp32_meta_mismatches
                      << " -> " << (fp32_ok ? "PASS" : "FAIL") << "\n";
            if (!fp32_ok) total_failures++;

            // --- FP16x2 (2-CW Packed __half2) Bit-Exact Check ---
            std::vector<__half2> init_h2((NUM_CW / 2) * N_VNODES);
            for (int p = 0; p < NUM_CW / 2; ++p) {
                for (int v = 0; v < N_VNODES; ++v) {
                    init_h2[p * N_VNODES + v] = __floats2half2_rn(
                        init_fp32[(2 * p) * N_VNODES + v],
                        init_fp32[(2 * p + 1) * N_VNODES + v]
                    );
                }
            }
            CUDA_CHECK(cudaMemcpy(d_h2, init_h2.data(), init_h2.size() * sizeof(__half2), cudaMemcpyHostToDevice));
            ldpc_ar4ja_fp16x2_kernel<true, ALGO_AMIN2><<<NUM_CW / 2, 128>>>(mu, sigma, damping, 0.0f, 0.0f, max_it, NUM_CW, NUM_CW, seed, 0ull,
                                                                d_cnt, d_h2, d_iters, d_fe, d_be);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__half2> gpu_h2((NUM_CW / 2) * N_VNODES);
            CUDA_CHECK(cudaMemcpy(gpu_h2.data(), d_h2, gpu_h2.size() * sizeof(__half2), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_iters.data(), d_iters, NUM_CW * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_fe.data(), d_fe, NUM_CW * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_be.data(), d_be, NUM_CW * sizeof(uint32_t), cudaMemcpyDeviceToHost));

            uint64_t h2_mismatches = 0;
            uint32_t h2_meta_mismatches = 0;
            for (int p = 0; p < NUM_CW / 2; ++p) {
                std::vector<__half> cpu_L0(N_VNODES), cpu_L1(N_VNODES);
                for (int v = 0; v < N_VNODES; ++v) {
                    cpu_L0[v] = __low2half(init_h2[p * N_VNODES + v]);
                    cpu_L1[v] = __high2half(init_h2[p * N_VNODES + v]);
                }
                CpuResult r0{}, r1{};
                decode_cpu_fp16_pair(cpu_L0, cpu_L1, max_it, damping, r0, r1);
                if (r0.iters != g_iters[2 * p] || r0.fe != g_fe[2 * p] || r0.be != g_be[2 * p]) h2_meta_mismatches++;
                if (r1.iters != g_iters[2 * p + 1] || r1.fe != g_fe[2 * p + 1] || r1.be != g_be[2 * p + 1]) h2_meta_mismatches++;
                for (int v = 0; v < N_VNODES; ++v) {
                    __half gh0 = __low2half(gpu_h2[p * N_VNODES + v]);
                    __half gh1 = __high2half(gpu_h2[p * N_VNODES + v]);
                    if (half_to_u16(cpu_L0[v]) != half_to_u16(gh0)) h2_mismatches++;
                    if (half_to_u16(cpu_L1[v]) != half_to_u16(gh1)) h2_mismatches++;
                }
            }
            std::cout << "  [FP16x2  ] Eb/N0=" << std::fixed << std::setprecision(1) << ebn0
                      << " dB | max_iter=" << std::setw(3) << max_it
                      << " | LLR mismatches=" << h2_mismatches
                      << " | meta mismatches=" << h2_meta_mismatches
                      << " -> " << ((h2_mismatches == 0 && h2_meta_mismatches == 0) ? "PASS (BIT-EXACT)" : "FAIL")
                      << "\n";
            if (h2_mismatches || h2_meta_mismatches) total_failures++;
        }
    }

    CUDA_CHECK(cudaFree(d_bf16));
    CUDA_CHECK(cudaFree(d_fp32));
    CUDA_CHECK(cudaFree(d_h2));
    CUDA_CHECK(cudaFree(d_iters));
    CUDA_CHECK(cudaFree(d_fe));
    CUDA_CHECK(cudaFree(d_be));
    CUDA_CHECK(cudaFree(d_cnt));

    std::cout << "================================================================\n";
    std::cout << (total_failures == 0 ? " ALL VERIFICATION GATES PASSED!\n" : " VERIFICATION FAILED!\n");
    std::cout << "================================================================\n";
    return total_failures == 0 ? 0 : 1;
}

// ============================================================================
// SINGLE SNR POINT SIMULATION RUNNER
// ============================================================================
struct PointResult {
    double ebn0_db;
    uint64_t total_blocks;
    uint64_t total_be;
    uint64_t total_fe;
    double ber;
    double fer;
    double mean_iters;
    double throughput_msps;
    double wall_s;
};

template <int ALGO>
static void launch_mode_kernel(
    const std::string& mode, int grid_blocks,
    float mu, float sigma, float damping, float offset, float ch_clip,
    uint32_t max_iter, uint64_t slice_blocks, uint64_t rem_fe,
    uint64_t seed, uint64_t cw_offset, SimCounters* d_cnt
) {
    if (mode == "bf16") {
        ldpc_ar4ja_bf16_kernel<ALGO><<<grid_blocks, 128>>>(
            mu, sigma, damping, offset, ch_clip, max_iter, slice_blocks, rem_fe, seed, cw_offset,
            d_cnt, nullptr, nullptr, nullptr, nullptr);
    } else if (mode == "fp32") {
        ldpc_ar4ja_fp32_kernel<ALGO><<<grid_blocks, 128>>>(
            mu, sigma, damping, offset, ch_clip, max_iter, slice_blocks, rem_fe, seed, cw_offset,
            d_cnt, nullptr, nullptr, nullptr, nullptr);
    } else {
        ldpc_ar4ja_fp16x2_kernel<false, ALGO><<<grid_blocks, 128>>>(
            mu, sigma, damping, offset, ch_clip, max_iter, slice_blocks, rem_fe, seed, cw_offset,
            d_cnt, nullptr, nullptr, nullptr, nullptr);
    }
}

template <int ALGO>
static int query_blocks_per_sm_t(const std::string& mode) {
    int bpsm = 0;
    if (mode == "bf16") {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, ldpc_ar4ja_bf16_kernel<ALGO>, 128, 0));
    } else if (mode == "fp32") {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, ldpc_ar4ja_fp32_kernel<ALGO>, 128, 0));
    } else {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, ldpc_ar4ja_fp16x2_kernel<false, ALGO>, 128, 0));
    }
    return bpsm;
}

static int query_blocks_per_sm(const std::string& mode, int algo) {
    switch (algo) {
        case ALGO_AMIN3:  return query_blocks_per_sm_t<ALGO_AMIN3>(mode);
        case ALGO_MINSUM: return query_blocks_per_sm_t<ALGO_MINSUM>(mode);
        case ALGO_EXACT:  return query_blocks_per_sm_t<ALGO_EXACT>(mode);
        default:          return query_blocks_per_sm_t<ALGO_AMIN2>(mode);
    }
}

static PointResult run_snr_point(
    const std::string& mode,
    int algo,
    double ebn0_db,
    uint64_t max_blocks,
    uint64_t min_fe,
    uint32_t max_iter,
    float damping,
    float offset,
    float ch_clip,
    uint64_t seed,
    int num_sms,
    bool stream_json,
    double max_sec_per_point
) {
    double snr_lin = std::pow(10.0, ebn0_db / 10.0);
    float mu    = static_cast<float>(2.0 * snr_lin);
    float sigma = static_cast<float>(std::sqrt(4.0 * snr_lin));

    SimCounters* d_cnt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(SimCounters)));

    int blocks_per_sm = query_blocks_per_sm(mode, algo);
    int grid_blocks = std::max(1, num_sms * std::max(1, blocks_per_sm));

    // In streaming mode, run ~150-200ms slices so UI updates live 5x/sec
    uint64_t slice_cap = max_blocks;
    if (stream_json) {
        if (mode == "fp16x2")      slice_cap = 2000000ull;
        else if (mode == "fp32")   slice_cap = 1000000ull;
        else                       slice_cap = 500000ull;
    }

    uint64_t tot_blocks = 0, tot_fe = 0, tot_be = 0, tot_iters = 0;
    uint64_t cw_offset = 0;
    auto t0 = std::chrono::steady_clock::now();

    while (tot_blocks < max_blocks && tot_fe < min_fe) {
        uint64_t rem_blocks = max_blocks - tot_blocks;
        uint64_t this_slice = (rem_blocks < slice_cap) ? rem_blocks : slice_cap;
        uint64_t rem_fe = min_fe - tot_fe;

        CUDA_CHECK(cudaMemset(d_cnt, 0, sizeof(SimCounters)));
        switch (algo) {
            case ALGO_AMIN3:
                launch_mode_kernel<ALGO_AMIN3>(mode, grid_blocks, mu, sigma, damping, offset, ch_clip,
                                               max_iter, this_slice, rem_fe, seed, cw_offset, d_cnt);
                break;
            case ALGO_MINSUM:
                launch_mode_kernel<ALGO_MINSUM>(mode, grid_blocks, mu, sigma, damping, offset, ch_clip,
                                                max_iter, this_slice, rem_fe, seed, cw_offset, d_cnt);
                break;
            case ALGO_EXACT:
                launch_mode_kernel<ALGO_EXACT>(mode, grid_blocks, mu, sigma, damping, offset, ch_clip,
                                               max_iter, this_slice, rem_fe, seed, cw_offset, d_cnt);
                break;
            default:
                launch_mode_kernel<ALGO_AMIN2>(mode, grid_blocks, mu, sigma, damping, offset, ch_clip,
                                               max_iter, this_slice, rem_fe, seed, cw_offset, d_cnt);
                break;
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        SimCounters h_cnt{};
        CUDA_CHECK(cudaMemcpy(&h_cnt, d_cnt, sizeof(SimCounters), cudaMemcpyDeviceToHost));
        tot_blocks += h_cnt.blocks_done;
        tot_fe     += h_cnt.total_fe;
        tot_be     += h_cnt.total_be;
        tot_iters  += h_cnt.total_iters;
        cw_offset  += this_slice;

        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        bool timed_out = (max_sec_per_point > 0.0 && elapsed >= max_sec_per_point);
        bool is_done   = (tot_blocks >= max_blocks || tot_fe >= min_fe || timed_out);

        if (stream_json) {
            double blks = static_cast<double>(tot_blocks);
            double fer  = (blks > 0) ? static_cast<double>(tot_fe) / blks : 0.0;
            double ber  = (blks > 0) ? static_cast<double>(tot_be) / (blks * static_cast<double>(K_INFO)) : 0.0;
            double mit  = (blks > 0) ? static_cast<double>(tot_iters) / blks : 0.0;
            double msps = (elapsed > 0.0) ? (blks * static_cast<double>(N_TX) / elapsed / 1e6) : 0.0;
            std::printf("{\"type\":\"%s\",\"ebn0_db\":%.4f,\"blocks\":%llu,\"fe\":%llu,\"be\":%llu,"
                        "\"fer\":%.8e,\"ber\":%.8e,\"mean_iters\":%.4f,\"msps\":%.2f,\"wall_s\":%.4f,\"done\":%s}\n",
                        is_done ? "point_done" : "progress",
                        ebn0_db,
                        static_cast<unsigned long long>(tot_blocks),
                        static_cast<unsigned long long>(tot_fe),
                        static_cast<unsigned long long>(tot_be),
                        fer, ber, mit, msps, elapsed,
                        is_done ? "true" : "false");
            std::fflush(stdout);
        }
        if (is_done) break;
    }

    CUDA_CHECK(cudaFree(d_cnt));

    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double blks   = static_cast<double>(tot_blocks);
    double fer    = (blks > 0) ? static_cast<double>(tot_fe) / blks : 0.0;
    double ber    = (blks > 0) ? static_cast<double>(tot_be) / (blks * static_cast<double>(K_INFO)) : 0.0;
    double miters = (blks > 0) ? static_cast<double>(tot_iters) / blks : 0.0;
    double msps   = (wall_s > 0.0) ? (blks * static_cast<double>(N_TX) / wall_s / 1e6) : 0.0;

    return {ebn0_db, tot_blocks, tot_be, tot_fe, ber, fer, miters, msps, wall_s};
}

// ============================================================================
// GPU NOISE STATISTICAL VALIDATION KERNEL (--noise-stats)
// Validates exact moments & deep Gaussian tail probabilities on GB10
// ============================================================================
struct NoiseStatsAccum {
    double sum1;
    double sum2;
    double sum3;
    double sum4;
    float  max_abs;
    unsigned long long cnt_ge3;
    unsigned long long cnt_ge4;
    unsigned long long cnt_ge5;
    unsigned long long cnt_ge589;
};

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    unsigned int* addr_u = reinterpret_cast<unsigned int*>(addr);
    unsigned int old = *addr_u;
    unsigned int val_u = __float_as_uint(val);
    while (val > __uint_as_float(old)) {
        unsigned int assumed = old;
        old = atomicCAS(addr_u, assumed, val_u);
        if (old == assumed) break;
    }
}

__global__ void noise_stats_kernel(uint64_t num_pairs, uint64_t seed, NoiseStatsAccum* out) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint32_t seed_lo = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    const uint32_t seed_hi = static_cast<uint32_t>(seed >> 32);

    double s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0;
    float mx = 0.0f;
    unsigned long long c3 = 0, c4 = 0, c5 = 0, c589 = 0;

    for (uint64_t p = idx; p < num_pairs; p += stride) {
        uint32_t p_lo = static_cast<uint32_t>(p & 0xFFFFFFFFull);
        uint32_t p_hi = static_cast<uint32_t>(p >> 32);
        Uint4x32 rnd = philox4x32_10(p_lo, p_hi, 0x5A5A5A5Au, 0u, seed_lo, seed_hi);
        float g0, g1;
        box_muller_pair_64bit(rnd.x, rnd.y, rnd.z, g0, g1);

        float vals[2] = {g0, g1};
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            double x = static_cast<double>(vals[k]);
            double x2 = x * x;
            s1 += x;
            s2 += x2;
            s3 += x2 * x;
            s4 += x2 * x2;
            float ax = fabsf(vals[k]);
            if (ax > mx) mx = ax;
            if (ax >= 3.0f)   c3++;
            if (ax >= 4.0f)   c4++;
            if (ax >= 5.0f)   c5++;
            if (ax >= 5.89f)  c589++;
        }
    }

    // Block-level reduction in shared memory
    __shared__ double sh1[256], sh2[256], sh3[256], sh4[256];
    __shared__ float sh_mx[256];
    __shared__ unsigned long long sh_c3[256], sh_c4[256], sh_c5[256], sh_c589[256];
    int t = threadIdx.x;
    sh1[t] = s1; sh2[t] = s2; sh3[t] = s3; sh4[t] = s4;
    sh_mx[t] = mx;
    sh_c3[t] = c3; sh_c4[t] = c4; sh_c5[t] = c5; sh_c589[t] = c589;
    __syncthreads();

    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (t < off) {
            sh1[t] += sh1[t + off];
            sh2[t] += sh2[t + off];
            sh3[t] += sh3[t + off];
            sh4[t] += sh4[t + off];
            if (sh_mx[t + off] > sh_mx[t]) sh_mx[t] = sh_mx[t + off];
            sh_c3[t]   += sh_c3[t + off];
            sh_c4[t]   += sh_c4[t + off];
            sh_c5[t]   += sh_c5[t + off];
            sh_c589[t] += sh_c589[t + off];
        }
        __syncthreads();
    }

    if (t == 0) {
        atomicAdd(&out->sum1, sh1[0]);
        atomicAdd(&out->sum2, sh2[0]);
        atomicAdd(&out->sum3, sh3[0]);
        atomicAdd(&out->sum4, sh4[0]);
        atomicMaxFloat(&out->max_abs, sh_mx[0]);
        atomicAdd(&out->cnt_ge3, sh_c3[0]);
        atomicAdd(&out->cnt_ge4, sh_c4[0]);
        atomicAdd(&out->cnt_ge5, sh_c5[0]);
        atomicAdd(&out->cnt_ge589, sh_c589[0]);
    }
}

static int run_noise_stats(uint64_t num_samples, uint64_t seed) {
    uint64_t num_pairs = (num_samples + 1) / 2;
    uint64_t actual_n  = num_pairs * 2;
    NoiseStatsAccum* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(NoiseStatsAccum)));
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(NoiseStatsAccum)));

    auto t0 = std::chrono::steady_clock::now();
    noise_stats_kernel<<<192, 256>>>(num_pairs, seed, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();

    NoiseStatsAccum h{};
    CUDA_CHECK(cudaMemcpy(&h, d_out, sizeof(NoiseStatsAccum), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));

    double n = static_cast<double>(actual_n);
    double mean = h.sum1 / n;
    double m2 = h.sum2 / n - mean * mean;
    double sd = std::sqrt(m2);
    double m3 = (h.sum3 / n) - 3.0 * mean * (h.sum2 / n) + 2.0 * mean * mean * mean;
    double skew = m3 / (sd * sd * sd);
    double m4 = (h.sum4 / n) - 4.0 * mean * (h.sum3 / n) + 6.0 * mean * mean * (h.sum2 / n) - 3.0 * mean * mean * mean * mean;
    double ex_kurt = (m4 / (m2 * m2)) - 3.0;
    double sec = std::chrono::duration<double>(t1 - t0).count();

    auto theory_tail = [](double k) { return std::erfc(k / std::sqrt(2.0)); };

    std::cout << "================================================================\n";
    std::cout << " GB10 AWGN STATISTICAL & DEEP-TAIL VALIDATION (Philox-4x32-10 + 64b BM)\n";
    std::cout << " Samples: " << actual_n << " | Time: " << std::fixed << std::setprecision(4) << sec
              << " s (" << std::setprecision(2) << (n / sec / 1e9) << " Gsamples/s)\n";
    std::cout << "================================================================\n";
    std::printf("  Mean            : %+.6e (theory: 0.000000)\n", mean);
    std::printf("  Variance        : %.6f      (theory: 1.000000)\n", m2);
    std::printf("  Skewness        : %+.6e (theory: 0.000000)\n", skew);
    std::printf("  Excess Kurtosis : %+.6e (theory: 0.000000)\n", ex_kurt);
    std::printf("  Max |Z| Observed: %.4f sigma  (theoretical ceiling: 9.49 sigma)\n", h.max_abs);
    std::printf("  P(|Z| >= 3.00)  : %.6e (count=%llu | theory=%.6e)\n",
                h.cnt_ge3 / n, h.cnt_ge3, theory_tail(3.0));
    std::printf("  P(|Z| >= 4.00)  : %.6e (count=%llu | theory=%.6e)\n",
                h.cnt_ge4 / n, h.cnt_ge4, theory_tail(4.0));
    std::printf("  P(|Z| >= 5.00)  : %.6e (count=%llu | theory=%.6e)\n",
                h.cnt_ge5 / n, h.cnt_ge5, theory_tail(5.0));
    std::printf("  P(|Z| >= 5.89)  : %.6e (count=%llu | theory=%.6e)\n",
                h.cnt_ge589 / n, h.cnt_ge589, theory_tail(5.89));
    std::cout << "================================================================\n";
    return 0;
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static inline uint64_t derive_snr_seed(uint64_t base_seed, double ebn0_db) {
    int64_t snr_q = static_cast<int64_t>(std::llround(ebn0_db * 10000.0));
    uint64_t snr_bits = static_cast<uint64_t>(snr_q);
    return splitmix64(base_seed ^ splitmix64(snr_bits ^ 0xA0761D6478BD642Full));
}

int main(int argc, char** argv) {
    bool do_verify = false;
    bool do_noise_stats = false;
    bool stream_json = false;
    uint64_t noise_samples = 100000000ull;
    std::string mode = "bf16";
    std::string algo_str = "amin2";
    double ebn0_single = 2.0;
    std::string waterfall_spec = "";
    uint64_t max_blocks = 10000000ull;
    uint64_t min_fe = 25ull;
    uint32_t max_iter = 200u;
    float damping = 0.9375f;
    float offset = 0.0f;
    float ch_clip = 0.0f;
    double max_sec_per_point = 0.0;
    uint64_t seed = 0x123456789ABCDEF0ull;
    std::string csv_path = "";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--verify") {
            do_verify = true;
        } else if (arg == "--noise-stats") {
            do_noise_stats = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                noise_samples = std::stoull(argv[++i]);
            }
        } else if (arg == "--stream-json") {
            stream_json = true;
        } else if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (arg == "--algo" && i + 1 < argc) {
            algo_str = argv[++i];
        } else if (arg == "--ebn0" && i + 1 < argc) {
            ebn0_single = std::stod(argv[++i]);
        } else if (arg == "--waterfall" && i + 1 < argc) {
            waterfall_spec = argv[++i];
        } else if (arg == "--max-blocks" && i + 1 < argc) {
            max_blocks = std::stoull(argv[++i]);
        } else if (arg == "--min-fe" && i + 1 < argc) {
            min_fe = std::stoull(argv[++i]);
        } else if (arg == "--max-iter" && i + 1 < argc) {
            max_iter = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--damping" && i + 1 < argc) {
            damping = std::stof(argv[++i]);
        } else if (arg == "--offset" && i + 1 < argc) {
            offset = std::stof(argv[++i]);
        } else if (arg == "--ch-clip" && i + 1 < argc) {
            ch_clip = std::stof(argv[++i]);
        } else if (arg == "--max-sec-per-point" && i + 1 < argc) {
            max_sec_per_point = std::stod(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            seed = std::stoull(argv[++i]);
        } else if (arg == "--csv" && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: ./ldpc_gb10 [--verify] [--noise-stats N] [--stream-json]\n"
                      << "                   [--mode bf16|fp32|fp16x2] [--algo amin2|amin3|minsum|exact]\n"
                      << "                   [--ebn0 2.0 | --waterfall start:stop:step | --waterfall a,b,c]\n"
                      << "                   [--max-blocks 10000000] [--min-fe 25] [--max-iter 200]\n"
                      << "                   [--damping 0.9375] [--offset 0.0] [--ch-clip 0.0]\n"
                      << "                   [--max-sec-per-point 0] [--seed N] [--csv path.csv]\n";
            return 0;
        }
    }

    int algo = ALGO_AMIN2;
    if (algo_str == "amin2") algo = ALGO_AMIN2;
    else if (algo_str == "amin3") algo = ALGO_AMIN3;
    else if (algo_str == "minsum") algo = ALGO_MINSUM;
    else if (algo_str == "exact") algo = ALGO_EXACT;
    else {
        std::cerr << "Invalid --algo: " << algo_str << " (expected amin2, amin3, minsum, or exact)\n";
        return 1;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (!stream_json) {
        std::cout << "[GPU] " << prop.name << " | sm_" << prop.major << prop.minor
                  << " | SMs=" << prop.multiProcessorCount
                  << " | SMEM/SM=" << (prop.sharedMemPerMultiprocessor / 1024) << " KB\n";
    }

    if (do_verify) {
        return run_verification(damping, seed);
    }
    if (do_noise_stats) {
        return run_noise_stats(noise_samples, seed);
    }

    if (mode != "bf16" && mode != "fp32" && mode != "fp16x2") {
        std::cerr << "Invalid --mode: " << mode << " (expected bf16, fp32, or fp16x2)\n";
        return 1;
    }

    std::vector<double> snr_points;
    if (!waterfall_spec.empty()) {
        if (waterfall_spec.find(':') != std::string::npos) {
            double s = 0, e = 0, step = 0.1;
            if (std::sscanf(waterfall_spec.c_str(), "%lf:%lf:%lf", &s, &e, &step) == 3 && step > 0) {
                for (double x = s; x <= e + 1e-9; x += step) snr_points.push_back(x);
            }
        } else {
            std::stringstream ss(waterfall_spec);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) snr_points.push_back(std::stod(tok));
            }
        }
    } else {
        snr_points.push_back(ebn0_single);
    }

    int blocks_per_sm = query_blocks_per_sm(mode, algo);
    int cws_per_blk = (mode == "fp16x2") ? 2 : 1;
    if (!stream_json) {
        std::cout << "[CFG] Mode=" << mode << " | Algo=" << algo_str
                  << " | Blocks/SM=" << blocks_per_sm
                  << " | Active Blocks=" << (prop.multiProcessorCount * blocks_per_sm)
                  << " | Concurrent CWs=" << (prop.multiProcessorCount * blocks_per_sm * cws_per_blk)
                  << " | MaxIter=" << max_iter << " | Damping=" << damping
                  << " | Offset=" << offset << " | ChClip=" << ch_clip << "\n";
    }

    std::ofstream csv_out;
    if (!csv_path.empty()) {
        fs::path p(csv_path);
        if (p.has_parent_path()) fs::create_directories(p.parent_path());
        bool exists = fs::exists(p);
        csv_out.open(csv_path, std::ios::app);
        if (!exists) {
            csv_out << "EbN0_dB,Total_Blocks,Total_Bit_Errors,Total_Block_Errors,BER,FER,Mean_Iterations,Throughput_Msps,Host_Wall_s\n";
        }
    }

    if (!stream_json) {
        std::cout << "EbN0(dB) |     Blocks |    FE |       BE |        FER |        BER | MeanIter |  Msps (Gsps) |  Wall(s)\n";
        std::cout << "---------+------------+-------+----------+------------+------------+----------+--------------+---------\n";
    }

    for (size_t idx = 0; idx < snr_points.size(); ++idx) {
        double snr = snr_points[idx];
        uint64_t pt_seed = derive_snr_seed(seed, snr);
        PointResult r = run_snr_point(mode, algo, snr, max_blocks, min_fe, max_iter,
                                      damping, offset, ch_clip, pt_seed, prop.multiProcessorCount,
                                      stream_json, max_sec_per_point);

        if (!stream_json) {
            std::printf("%8.2f | %10llu | %5llu | %8llu | %10.3e | %10.3e | %8.3f | %7.1f (%4.2f) | %8.3f\n",
                        r.ebn0_db,
                        static_cast<unsigned long long>(r.total_blocks),
                        static_cast<unsigned long long>(r.total_fe),
                        static_cast<unsigned long long>(r.total_be),
                        r.fer, r.ber, r.mean_iters,
                        r.throughput_msps, r.throughput_msps / 1000.0,
                        r.wall_s);
            std::fflush(stdout);
        }

        if (csv_out.is_open()) {
            csv_out << std::fixed << std::setprecision(2) << r.ebn0_db << ","
                    << r.total_blocks << ","
                    << r.total_be << ","
                    << r.total_fe << ","
                    << std::scientific << std::setprecision(6) << r.ber << ","
                    << r.fer << ","
                    << std::fixed << std::setprecision(3) << r.mean_iters << ","
                    << std::setprecision(2) << r.throughput_msps << ","
                    << std::setprecision(2) << r.wall_s << "\n";
            csv_out.flush();
        }
    }
    return 0;
}
