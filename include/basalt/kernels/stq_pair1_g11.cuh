// include/basalt/kernels/stq_pair1_g11.cuh - Krater (gfx11): model-agnostic native RDNA 3 WMMA kernels for dense
// STQ-Trellis (PAIR1, pair1-w16-v1) projections — decode (T = 1..64) and prompt (M = 1..inf).
//
// Any model using standard PAIR1 trellis layout [rows/32][K/16][2][rate_n] u16 (rows % 128 == 0, K % 128 == 0,
// even rate_n in 24..64) with Hadamard-128 scaled FP16 activations in mma B-fragment layout can dispatch directly here.
#pragma once

#if defined(BASALT_BACKEND_HIP)

#include "basalt/gpu/gfx11_wmma.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace basalt::kernels::stq_g11 {

constexpr int kHad = 128;

struct Pair1Row {
    uint32_t mult, rot, mask0, mask1;
};

__host__ __device__ constexpr Pair1Row pair1_row(int n) {
    constexpr Pair1Row kRows[21] = {
        {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},    // n24
        {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},    // n26
        {0x7AA2BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},    // n28
        {0x7B229E11u, 3, 0x8ED78C13u, 0x8ECE8C03u},    // n30
        {0x3B22BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},    // n32
        {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},   // n34
        {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},   // n36
        {0x46C63E17u, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n38
        {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},   // n40
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n42
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n44
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n46
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n48
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n50
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n52
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n54
        {0x82439F67u, 19, 0x8E6E8F9Au, 0x8E258FAEu},   // n56
        {0xE2C7FC0Du, 19, 0x8F408FB0u, 0x8F918F89u},   // n58
        {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},   // n60
        {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},   // n62
        {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},   // n64
    };
    return kRows[(n - 24) / 2];
}

__host__ __device__ constexpr uint32_t pair1_mask1_rot3(const Pair1Row& p) {
    return p.rot == 19 ? ((p.mask1 >> 16) | (p.mask1 << 16)) : p.mask1;
}

__host__ __device__ constexpr int pair1_step_end(int n, int t) { return ((t + 1) * n) >> 4; }

/// Model-agnostic decode arguments (single matrix or dual gate+up, T = 1..64).
struct DenseRowsArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    const __half* hi;
    const float* inv;
    float* out;
    int K, rows, T, n, n_mat;
    uint32_t mult, mask0, mask1;
    int n1;
    uint32_t mult1, mask0_1, mask1_1;
};

/// Model-agnostic prompt GEMM arguments (single matrix or dual gate+up, arbitrary M >= 1).
struct PromptGemmArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    const __half* hi;
    const float* inv;
    float* out;
    int64_t ld_y;
    int K, M, row0, strip_rows, n, n_mat;
    uint32_t mult, mask0, mask1;
};

inline bool env_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_KRATER_STQ_G11");
        return e == nullptr || e[0] != '0';
    }();
    return on;
}

inline bool available() {
    if (!env_enabled()) return false;
#if defined(BASALT_HIP_ARCHES_STR)
    if (std::strstr(BASALT_HIP_ARCHES_STR, "gfx11") == nullptr) return false;
#endif
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return false;
    static std::atomic<int8_t> cache[64]{};
    const int8_t c = cache[dev].load(std::memory_order_acquire);
    if (c != 0) return c > 0;
    hipDeviceProp_t prop{};
    bool ok = false;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
        ok = std::strncmp(prop.gcnArchName, "gfx11", 5) == 0;
    }
    cache[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

#if defined(BASALT_HIP_GFX11)
using v16h = _Float16 __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));

// Unscaled PAIR1 pair decoder (exact 1/4096 of pair_bits_rot3; the exact power-of-two 4096.0x / 0x6c00 factor is
// folded once per 128-K block into inv_b, saving 4 v_pk_mul_f16 instructions per band).
__device__ __forceinline__ uint32_t pair1_bits_rot3_unscaled(uint32_t cw, uint32_t mult, uint32_t mask0,
                                                             uint32_t mask1_rot3) {
    const uint32_t product = cw * mult;
    const uint32_t h0 = product & mask0;
    const uint32_t h1 = __funnelshift_l(product, product, 3) & mask1_rot3;
    const uint32_t lo = __byte_perm(h0, h1, 0x5410);
    const uint32_t hi = __byte_perm(h0, h1, 0x7632);
    const __half2 sum = __hadd2(*(const __half2*) &lo, *(const __half2*) &hi);
    return *(const uint32_t*) &sum;
}

// Fast VALU-only cross-half exchange (lane ^ 16) via RDNA 3 v_permlanex16_b32 (zero LDS/ds_bpermute contention).
__device__ __forceinline__ uint32_t swap16(uint32_t v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
}

// Precomputed direct-row PAIR1 bit-window positions for one lane:
//   r = lane & 15 (WMMA output row), r_lo = r & 7, hi_row = r >> 3, half = lane >> 4.
//   target_step = (hi_row ? 5 : 1) + (half ? 2 : 0) selects st1/st3/st5/st7.
// Since e(s) = e(0) + s * W with W = n/2 <= 32, the 4 codewords (s=0..3) span at most 5 consecutive uint32 words
// (4 words for n <= 42), cutting per-band LDS reads from 8 down to 4..5 with 1-cycle v_cndmask selection.
template<int N_STATIC>
struct RowWin {
    uint8_t idx[5];
    uint8_t sh[4];
    uint8_t flags;   // bit0: d1==1, bit1: d2==hi_d2, bit2: d3==hi_d3
    uint8_t hi_dyn[4];
    uint8_t m1_dyn[4];

    __device__ __forceinline__ RowWin(int lane, int n) {
        const int W = (N_STATIC > 0) ? (N_STATIC >> 1) : (n >> 1);
        const int r_lo = lane & 7;
        const int hi_row = (lane >> 3) & 1;
        const int half = lane >> 4;
        const int step_end = pair1_step_end((N_STATIC > 0) ? N_STATIC : n, (hi_row ? 5 : 1) + (half ? 2 : 0));
        int h[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int lp = r_lo * 4 + s;
            const int e = pair1_step_end((N_STATIC > 0) ? N_STATIC : n, 8 * lp - 1) + step_end;
            h[s] = (e - 1) >> 5;
            sh[s] = (uint8_t) (((h[s] + 1) << 5) - e);
            if constexpr (N_STATIC == 0) {
                hi_dyn[s] = (uint8_t) h[s];
                m1_dyn[s] = (uint8_t) (h[s] == 0 ? W - 1 : h[s] - 1);
            }
        }
        const int h0 = h[0];
        idx[0] = (uint8_t) (h0 == 0 ? W - 1 : h0 - 1);
        idx[1] = (uint8_t) h0;
        idx[2] = (uint8_t) (h0 + 1 < W ? h0 + 1 : W - 1);
        idx[3] = (uint8_t) (h0 + 2 < W ? h0 + 2 : W - 1);
        idx[4] = (uint8_t) (h0 + 3 < W ? h0 + 3 : W - 1);
        const int d1 = h[1] - h0;
        const int d2 = h[2] - h0;
        const int d3 = h[3] - h0;
        if constexpr (N_STATIC >= 44) {
            flags = (uint8_t) ((d1 == 1 ? 1 : 0) | (d2 == 2 ? 2 : 0) | (d3 == 3 ? 4 : 0));
        } else if constexpr (N_STATIC >= 32) {
            flags = (uint8_t) ((d1 == 1 ? 1 : 0) | (d2 == 2 ? 2 : 0) | (d3 == 2 ? 4 : 0));
        } else {
            flags = (uint8_t) ((d1 == 1 ? 1 : 0) | (d2 == 1 ? 2 : 0) | (d3 == 2 ? 4 : 0));
        }
    }

    __device__ __forceinline__ v16h decode_band(const uint32_t* __restrict__ band, uint32_t mult, uint32_t mask0,
                                                uint32_t mask1, int half) const {
        uint32_t cw[4];
        if constexpr (N_STATIC == 64) {
            const uint32_t w0 = band[idx[0]];
            const uint32_t w1 = band[idx[1]];
            const uint32_t w2 = band[idx[2]];
            const uint32_t w3 = band[idx[3]];
            const uint32_t w4 = band[idx[4]];
            cw[0] = __funnelshift_r(w1, w0, (int) sh[0]) & 0xffffu;
            cw[1] = __funnelshift_r(w2, w1, (int) sh[1]) & 0xffffu;
            cw[2] = __funnelshift_r(w3, w2, (int) sh[2]) & 0xffffu;
            cw[3] = __funnelshift_r(w4, w3, (int) sh[3]) & 0xffffu;
        } else if constexpr (N_STATIC >= 44) {
            const uint32_t w0 = band[idx[0]];
            const uint32_t w1 = band[idx[1]];
            const uint32_t w2 = band[idx[2]];
            const uint32_t w3 = band[idx[3]];
            const uint32_t w4 = band[idx[4]];
            const bool b1 = (flags & 1u) != 0u;
            const bool b2 = (flags & 2u) != 0u;
            const bool b3 = (flags & 4u) != 0u;
            cw[0] = __funnelshift_r(w1, w0, (int) sh[0]) & 0xffffu;
            cw[1] = __funnelshift_r(b1 ? w2 : w1, b1 ? w1 : w0, (int) sh[1]) & 0xffffu;
            cw[2] = __funnelshift_r(b2 ? w3 : w2, b2 ? w2 : w1, (int) sh[2]) & 0xffffu;
            cw[3] = __funnelshift_r(b3 ? w4 : w3, b3 ? w3 : w2, (int) sh[3]) & 0xffffu;
        } else if constexpr (N_STATIC >= 32) {
            const uint32_t w0 = band[idx[0]];
            const uint32_t w1 = band[idx[1]];
            const uint32_t w2 = band[idx[2]];
            const uint32_t w3 = band[idx[3]];
            const bool b1 = (flags & 1u) != 0u;
            const bool b2 = (flags & 2u) != 0u;
            const bool b3 = (flags & 4u) != 0u;
            cw[0] = __funnelshift_r(w1, w0, (int) sh[0]) & 0xffffu;
            cw[1] = __funnelshift_r(b1 ? w2 : w1, b1 ? w1 : w0, (int) sh[1]) & 0xffffu;
            cw[2] = __funnelshift_r(b2 ? w3 : w2, b2 ? w2 : w1, (int) sh[2]) & 0xffffu;
            cw[3] = __funnelshift_r(b3 ? w3 : w2, b3 ? w2 : w1, (int) sh[3]) & 0xffffu;
        } else if constexpr (N_STATIC > 0) {
            const uint32_t w0 = band[idx[0]];
            const uint32_t w1 = band[idx[1]];
            const uint32_t w2 = band[idx[2]];
            const uint32_t w3 = band[idx[3]];
            const bool b1 = (flags & 1u) != 0u;
            const bool b2 = (flags & 2u) != 0u;
            const bool b3 = (flags & 4u) != 0u;
            cw[0] = __funnelshift_r(w1, w0, (int) sh[0]) & 0xffffu;
            cw[1] = __funnelshift_r(b1 ? w2 : w1, b1 ? w1 : w0, (int) sh[1]) & 0xffffu;
            cw[2] = __funnelshift_r(b2 ? w2 : w1, b2 ? w1 : w0, (int) sh[2]) & 0xffffu;
            cw[3] = __funnelshift_r(b3 ? w3 : w2, b3 ? w2 : w1, (int) sh[3]) & 0xffffu;
        } else {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                cw[s] = __funnelshift_r(band[hi_dyn[s]], band[m1_dyn[s]], (int) sh[s]) & 0xffffu;
            }
        }
        uint32_t au[8];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t my = pair1_bits_rot3_unscaled(cw[s], mult, mask0, mask1);
            const uint32_t other = swap16(my);
            au[s] = half ? other : my;
            au[4 + s] = half ? my : other;
        }
        v16h va;
        __builtin_memcpy(&va, au, 32);
        return va;
    }
};

// Load one token's 16-FP16 K-tile from split128_hi's frag_pos layout as two uint4s and register-rename into gfx11 WMMA
// B-fragment layout (k = 0..15 in order). Zero shuffles, zero VALU ops.
__device__ __forceinline__ v16h load_vb_frag(const uint4* __restrict__ p) {
    const uint4 u0 = __ldg(p);
    const uint4 u1 = __ldg(p + 1);
    const uint32_t bu[8] = {u0.x, u0.z, u1.x, u1.z, u0.y, u0.w, u1.y, u1.w};
    v16h vb;
    __builtin_memcpy(&vb, bu, 32);
    return vb;
}
#endif

// ---- Decode kernel (T = 1..64): 2 bands (32 output rows) per CTA, 1-K-tile pipelined uint4/uint2 HBM prefetch --------
template<int G, int WARPS, int N_STATIC>
__global__ void __launch_bounds__(32 * WARPS, G == 1 ? (WARPS == 4 ? 8 : 4) : (WARPS == 4 ? 4 : 2))
stq_dense_g11_kernel(DenseRowsArgs a) {
#if defined(BASALT_HIP_GFX11)
    constexpr int T_MAX = G * 16;
    __shared__ __align__(16) union {
        uint32_t wtile[WARPS][64];       // 1 KiB (4w) or 2 KiB (8w): 1 K-tile (<= 64 u32) per warp
        float part[WARPS][T_MAX][32];    // 8 KiB (G=1,4w) .. 32 KiB (G=2,8w)
    } smem;

    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int col = lane & 15;
    const int half = lane >> 4;

    const int pbands = a.rows / 32;
    const int m = (int) blockIdx.x / pbands;
    const int pb = (int) blockIdx.x % pbands;
    const int tok0 = (G == 1) ? 0 : (int) blockIdx.y * T_MAX;

    const int n = (N_STATIC > 0) ? N_STATIC : (m == 0 ? a.n : a.n1);
    const int W = n >> 1;
    const uint32_t mult = (N_STATIC > 0) ? pair1_row(N_STATIC).mult : ((m == 0) ? a.mult : a.mult1);
    const uint32_t mask0 = (N_STATIC > 0) ? pair1_row(N_STATIC).mask0 : ((m == 0) ? a.mask0 : a.mask0_1);
    const uint32_t mask1 = (N_STATIC > 0) ? pair1_mask1_rot3(pair1_row(N_STATIC)) : ((m == 0) ? a.mask1 : a.mask1_1);
    const RowWin<N_STATIC> rw(lane, n);

    const int kt_n = a.K / 16;
    const int nb = a.K / kHad;
    const int b0 = warp * nb / WARPS;
    const int b1 = (warp + 1) * nb / WARPS;
    const uint32_t* __restrict__ pair_tiles = (m == 0 ? a.w0 : a.w1) + (size_t) pb * (size_t) kt_n * (size_t) n;
    const uint4* __restrict__ hi_m =
        reinterpret_cast<const uint4*>(a.hi) + (size_t) m * (size_t) kt_n * (size_t) a.T * 2u;
    const float* __restrict__ inv_m = a.inv + (size_t) m * (size_t) nb * (size_t) a.T;
    const size_t kt_u4_stride = (size_t) a.T * 2u;

    int t_idx[G];
#pragma unroll
    for (int g = 0; g < G; ++g) t_idx[g] = min(tok0 + g * 16 + col, a.T - 1);

    v8f rh0[G];
    v8f rh1[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        rh0[g] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        rh1[g] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    uint32_t* const my_tile = smem.wtile[warp];
    if (b0 < b1) {
        constexpr bool kUseU4 = (N_STATIC > 0 && (N_STATIC % 4) == 0);
        const int kt_end = b1 * 8;
        int kt_cur = b0 * 8;
        uint4 pf4{};
        uint2 pf2{};
        auto prefetch_kt = [&](int kt_idx) {
            const uint32_t* src = pair_tiles + (size_t) kt_idx * (size_t) n;
            if constexpr (kUseU4) {
                if (lane < (N_STATIC >> 2)) pf4 = __ldg(reinterpret_cast<const uint4*>(src) + lane);
            } else {
                if (lane < W) pf2 = __ldg(reinterpret_cast<const uint2*>(src) + lane);
            }
        };
        prefetch_kt(kt_cur);

#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            v8f dh0[G];
            v8f dh1[G];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                dh0[g] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                dh1[g] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            }
            const uint4* x_blk = hi_m + (size_t) (b * 8) * kt_u4_stride;
#pragma unroll 1
            for (int i = 0; i < 8; ++i) {
                if constexpr (kUseU4) {
                    if (lane < (N_STATIC >> 2)) reinterpret_cast<uint4*>(my_tile)[lane] = pf4;
                } else {
                    if (lane < W) reinterpret_cast<uint2*>(my_tile)[lane] = pf2;
                }
                const uint4* x_kt = x_blk + (size_t) i * kt_u4_stride;
                v16h vb[G];
#pragma unroll
                for (int g = 0; g < G; ++g) vb[g] = load_vb_frag(x_kt + (size_t) t_idx[g] * 2u);
                ++kt_cur;
                if (kt_cur < kt_end) prefetch_kt(kt_cur);
                __builtin_amdgcn_wave_barrier();

                const v16h va0 = rw.decode_band(my_tile, mult, mask0, mask1, half);
                const v16h va1 = rw.decode_band(my_tile + W, mult, mask0, mask1, half);
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    dh0[g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va0, vb[g], dh0[g]);
                    dh1[g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va1, vb[g], dh1[g]);
                }
                __builtin_amdgcn_wave_barrier();
            }
            const float* inv_b = inv_m + (size_t) b * (size_t) a.T;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                // Fold the exact power-of-two 4096.0x (0x6c00) codebook scale on dh before inv_b to avoid FP32
                // overflow on extreme inv_b values.
                const float s = __ldg(inv_b + t_idx[g]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    rh0[g][j] = fmaf(dh0[g][j] * 4096.0f, s, rh0[g][j]);
                    rh1[g][j] = fmaf(dh1[g][j] * 4096.0f, s, rh1[g][j]);
                }
            }
        }
    }

    __syncthreads();

    const int t_rem = min(T_MAX, a.T - tok0);
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int lc = g * 16 + col;
        if (lc < t_rem) {
            const int swz = lc & 15;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                smem.part[warp][lc][(2 * j + half) ^ swz] = rh0[g][j];
                smem.part[warp][lc][(16 + 2 * j + half) ^ swz] = rh1[g][j];
            }
        }
    }
    __syncthreads();

    float* om = a.out + (size_t) m * (size_t) a.T * (size_t) a.rows;
    const int total = 32 * t_rem;
    for (int idx = (int) threadIdx.x; idx < total; idx += 32 * WARPS) {
        const int lc = idx >> 5;
        const int o = idx & 31;
        const int os = o ^ (lc & 15);
        float v = smem.part[0][lc][os];
#pragma unroll
        for (int w = 1; w < WARPS; ++w) v += smem.part[w][lc][os];
        om[(size_t) (tok0 + lc) * (size_t) a.rows + 32 * pb + o] = v;
    }
#else
    (void) a;
#endif
}

template<int G, int WARPS>
inline void dispatch_dense_policy(const DenseRowsArgs& a, cudaStream_t st) {
    const dim3 grd((unsigned) (a.n_mat * (a.rows / 32)), (G == 1) ? 1u : (unsigned) ((a.T + 31) / 32));
    const dim3 blk(32 * WARPS);
    if (a.n_mat == 2 && a.n != a.n1) {
        stq_dense_g11_kernel<G, WARPS, 0><<<grd, blk, 0, st>>>(a);
        return;
    }
    switch (a.n) {
        case 40: stq_dense_g11_kernel<G, WARPS, 40><<<grd, blk, 0, st>>>(a); break;
        case 46: stq_dense_g11_kernel<G, WARPS, 46><<<grd, blk, 0, st>>>(a); break;
        case 48: stq_dense_g11_kernel<G, WARPS, 48><<<grd, blk, 0, st>>>(a); break;
        case 50: stq_dense_g11_kernel<G, WARPS, 50><<<grd, blk, 0, st>>>(a); break;
        case 52: stq_dense_g11_kernel<G, WARPS, 52><<<grd, blk, 0, st>>>(a); break;
        case 54: stq_dense_g11_kernel<G, WARPS, 54><<<grd, blk, 0, st>>>(a); break;
        case 56: stq_dense_g11_kernel<G, WARPS, 56><<<grd, blk, 0, st>>>(a); break;
        case 58: stq_dense_g11_kernel<G, WARPS, 58><<<grd, blk, 0, st>>>(a); break;
        case 60: stq_dense_g11_kernel<G, WARPS, 60><<<grd, blk, 0, st>>>(a); break;
        case 62: stq_dense_g11_kernel<G, WARPS, 62><<<grd, blk, 0, st>>>(a); break;
        case 64: stq_dense_g11_kernel<G, WARPS, 64><<<grd, blk, 0, st>>>(a); break;
        default: stq_dense_g11_kernel<G, WARPS, 0><<<grd, blk, 0, st>>>(a); break;
    }
}

/// Launch native RDNA 3 WMMA dense STQ-Trellis (PAIR1) decode for T in 1..64.
/// WARPS is keyed strictly on per-matrix rows (invariant across T = 1..64 and single vs dual launches).
inline void launch_dense_rows(const DenseRowsArgs& a, cudaStream_t st) {
    const bool use4 = (a.rows >= 12288);
    if (a.T <= 16) {
        if (use4) dispatch_dense_policy<1, 4>(a, st);
        else dispatch_dense_policy<1, 8>(a, st);
    } else {
        if (use4) dispatch_dense_policy<2, 4>(a, st);
        else dispatch_dense_policy<2, 8>(a, st);
    }
}

// ---- Prompt GEMM kernel (M >= 1): 64 rows x 128 tokens x 32 K-step, cooperative PAIR1 decode + native WMMA -----------
// 8 waves (256 threads):
//   - Cooperative weight decode: each wave decodes 1 band (16 rows) x 1 K=16 tile into sw[64][4] uint4 (4 KiB LDS),
//     giving 8 WMMAs per decoded band across the 8 waves.
//   - Cooperative activation load: 256 threads load 128 tokens x 2 K=16 tiles from split128_hi_t's frag_pos layout,
//     register-renaming into linear k=0..15 in sa[128][4] uint4 (8 KiB LDS), XOR-swizzled for 0 bank conflicts.
//   - Pipelined register prefetch overlaps the next 32-K step's global loads with the current step's 8 WMMAs/wave.
//   - Row-invariant and chunk-split bit-identical across all M >= 1.
#if defined(BASALT_HIP_GFX11)
__device__ __forceinline__ v16h prompt_load_tile16(const uint4* __restrict__ row, int kt, int r) {
    uint4 v[2] = {row[(2 * kt) ^ (r & 3)], row[(2 * kt + 1) ^ (r & 3)]};
    v16h f;
    __builtin_memcpy(&f, v, 32);
    return f;
}
#endif

// High-throughput native gfx11 WMMA prompt GEMM:
//   BM = 256 (M > 128): 64 rows x 256 tokens x 32 K-step (16 WMMAs per decoded band, 2x weight reuse, 22 KiB LDS).
//   BM = 128 (M <= 128): 64 rows x 128 tokens x 32 K-step (8 WMMAs per decoded band, 13.5 KiB LDS).
// Normalizes each token's per-128-K-block inv_b[t] against its own per-token maximum tok_inv_max[t] so the relative
// power-of-two factor rel_inv = inv_b[t] / tok_inv_max[t] is strictly in [0, 1] across the full FP32 dynamic range
// (zero FP16 overflow, zero Inf/NaN, zero underflow for tiny uniform-scale tokens), needing only a single acc[kWToks][2]
// accumulator (0 spills, >= 2 blk/CU) and folding 4096.0f * tok_inv_max[t] at the epilogue.
// Guarantees 32-bit bitwise identity across arbitrary M and chunk splits.
template<int BM, int N_STATIC>
__global__ void __launch_bounds__(256, BM == 256 ? 2 : 3) stq_prompt_g11_kernel(PromptGemmArgs a) {
#if defined(BASALT_HIP_GFX11)
    static_assert(BM == 128 || BM == 256, "BM must be 128 or 256");
    constexpr int kTokPairs = BM / 128;   // 1 (BM=128) or 2 (BM=256)
    constexpr int kWToks = BM / 64;       // 2 (BM=128: 32 tok/wave) or 4 (BM=256: 64 tok/wave)
    __shared__ __align__(16) uint4 sa[BM][4];        // 8 KiB (BM=128) or 16 KiB (BM=256)
    __shared__ __align__(16) uint4 sw[64][4];        // 4 KiB: 64 rows x 32 K FP16 (XOR-swizzled)
    __shared__ __align__(16) uint32_t wraw[8][32];   // 1 KiB: 8 waves x <=32 u32 raw PAIR1 words
    __shared__ float sm_inv_max[BM];                 // 0.5 KiB (BM=128) or 1 KiB (BM=256): per-token max inv_b

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half = lane >> 4;

    // L2/Infinity-Cache-friendly CTA swizzle (groups of 8 row tiles across token tiles) within each matrix m.
    const int n_tiles = a.strip_rows / 64;
    const int m = (int) blockIdx.x / n_tiles;
    const int raw_n = (int) blockIdx.x % n_tiles;
    const int raw_m = (int) blockIdx.y;
    const int ny = n_tiles;
    const int nx = (int) gridDim.y;
    constexpr int kGroup = 8;
    const int lin = raw_n * nx + raw_m;
    const int gi = lin / (kGroup * nx);
    const int y0 = gi * kGroup;
    const int gy = min(ny - y0, kGroup);
    const int rem = lin - gi * kGroup * nx;
    const int block_m = rem / gy;
    const int block_n = y0 + (rem % gy);

    const int n = (N_STATIC > 0) ? N_STATIC : a.n;
    const int W = n >> 1;
    const uint32_t mult = (N_STATIC > 0) ? pair1_row(N_STATIC).mult : a.mult;
    const uint32_t mask0 = (N_STATIC > 0) ? pair1_row(N_STATIC).mask0 : a.mask0;
    const uint32_t mask1 = (N_STATIC > 0) ? pair1_mask1_rot3(pair1_row(N_STATIC)) : a.mask1;
    const RowWin<N_STATIC> rw(lane, n);

    const int kt_n = a.K / 16;
    const int nb = a.K / kHad;
    const int pb_base = (a.row0 >> 5) + 2 * block_n;

    // Cooperative weight-decode assignment: wave w handles (w_kt = w>>2, w_band = w&3).
    const int w_kt = warp >> 2;
    const int w_band = warp & 3;
    const int w_pb = pb_base + (w_band >> 1);
    const int w_sub = w_band & 1;
    const uint32_t* __restrict__ w_band_ptr =
        (m == 0 ? a.w0 : a.w1) + (size_t) w_pb * (size_t) kt_n * (size_t) n + (size_t) (w_sub * W);

    // Cooperative activation-load assignment: 256 threads = 128 tokens x 2 K=16 tiles (x kTokPairs).
    const int lt0 = tid >> 1;
    const int lkt = tid & 1;
    const int t0 = BM * block_m;
    int load_tok[kTokPairs];
    const uint4* __restrict__ hi_rows[kTokPairs];
#pragma unroll
    for (int p = 0; p < kTokPairs; ++p) {
        load_tok[p] = min(t0 + p * 128 + lt0, a.M - 1);
        hi_rows[p] =
            reinterpret_cast<const uint4*>(a.hi + ((size_t) m * (size_t) a.M + (size_t) load_tok[p]) * (size_t) a.K);
    }
    const float* __restrict__ inv_m = a.inv + (size_t) m * (size_t) nb * (size_t) a.M;

    // Pre-scan per-token max inverse scale across the nb K-blocks (purely token-local -> chunk-split invariant).
    if (tid < BM) {
        const int tok_g = min(t0 + tid, a.M - 1);
        float mx = 0.f;
        for (int b = 0; b < nb; ++b) mx = fmaxf(mx, __ldg(inv_m + (size_t) b * (size_t) a.M + tok_g));
        sm_inv_max[tid] = mx;
    }
    __syncthreads();

    float tok_rcp_max[kTokPairs];
#pragma unroll
    for (int p = 0; p < kTokPairs; ++p) {
        const float mx = sm_inv_max[p * 128 + lt0];
        tok_rcp_max[p] = (mx > 0.f) ? (1.f / mx) : 0.f;
    }

    // WMMA wave assignment: 8 waves = 4 token-quarters (kWToks*16 tok) x 2 row-halves (32 rows).
    const int warp_m = warp & 3;
    const int warp_n = warp >> 2;
    const int ma_base = warp_m * (kWToks * 16) + l16;
    const int mr0 = warp_n * 32 + l16;
    const int mr1 = mr0 + 16;

    v8f acc[kWToks][2];
#pragma unroll
    for (int i = 0; i < kWToks; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (nb > 0) {
        const int n_steps = nb * 4;
        uint32_t pf_w = 0u;
        uint4 pf_a0[kTokPairs], pf_a1[kTokPairs];
        float pf_inv[kTokPairs];
        auto prefetch_step = [&](int step) {
            const int kt_w = step * 2 + w_kt;
            if (lane < W) pf_w = __ldg(w_band_ptr + (size_t) kt_w * (size_t) n + lane);
            const size_t a_off = (size_t) (step * 2 + lkt) * 2u;
            const float* inv_b = inv_m + (size_t) (step >> 2) * (size_t) a.M;
#pragma unroll
            for (int p = 0; p < kTokPairs; ++p) {
                pf_a0[p] = __ldg(hi_rows[p] + a_off);
                pf_a1[p] = __ldg(hi_rows[p] + a_off + 1u);
                if ((step & 3) == 0) pf_inv[p] = __ldg(inv_b + load_tok[p]);
            }
        };
        prefetch_step(0);

        const int s_sw0 = (2 * w_kt) ^ (lane & 3);
        const int s_sw1 = (2 * w_kt + 1) ^ (lane & 3);
        const int s_sa0 = (2 * lkt) ^ (lt0 & 3);
        const int s_sa1 = (2 * lkt + 1) ^ (lt0 & 3);

        using v2h = _Float16 __attribute__((ext_vector_type(2)));
        auto scale_u4 = [](uint4 u, v2h s2) -> uint4 {
            uint32_t words[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                v2h v;
                __builtin_memcpy(&v, words + k, 4);
                v = v * s2;
                __builtin_memcpy(words + k, &v, 4);
            }
            return make_uint4(words[0], words[1], words[2], words[3]);
        };

#pragma unroll 1
        for (int step = 0; step < n_steps; ++step) {
            // Stage raw PAIR1 words, decode 1 band/wave, and write FP16 weights into sw[64][4].
            if (lane < W) wraw[warp][lane] = pf_w;
            __builtin_amdgcn_wave_barrier();
            const v16h vw = rw.decode_band(wraw[warp], mult, mask0, mask1, half);
            if (lane < 16) {
                uint4 wu[2];
                __builtin_memcpy(wu, &vw, 32);
                const int dst_r = w_band * 16 + lane;
                sw[dst_r][s_sw0] = wu[0];
                sw[dst_r][s_sw1] = wu[1];
            }
            // Register-rename split128_hi_t frag_pos activations and apply bounded rel_inv in [0, 1] in FP16.
#pragma unroll
            for (int p = 0; p < kTokPairs; ++p) {
                const float rel = pf_inv[p] * tok_rcp_max[p];
                const _Float16 sh = (_Float16) rel;
                const v2h s2 = {sh, sh};
                sa[p * 128 + lt0][s_sa0] = scale_u4(make_uint4(pf_a0[p].x, pf_a0[p].z, pf_a1[p].x, pf_a1[p].z), s2);
                sa[p * 128 + lt0][s_sa1] = scale_u4(make_uint4(pf_a0[p].y, pf_a0[p].w, pf_a1[p].y, pf_a1[p].w), s2);
            }
            __syncthreads();

            if (step + 1 < n_steps) prefetch_step(step + 1);

#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const v16h b0 = prompt_load_tile16(sw[mr0], kt, mr0);
                const v16h b1 = prompt_load_tile16(sw[mr1], kt, mr1);
#pragma unroll
                for (int i = 0; i < kWToks; ++i) {
                    const int ma = ma_base + i * 16;
                    const v16h ai = prompt_load_tile16(sa[ma], kt, ma);
                    acc[i][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ai, b0, acc[i][0]);
                    acc[i][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ai, b1, acc[i][1]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            __syncthreads();
        }
    }

    float* om = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y;
    const int r0 = 64 * block_n + warp_n * 32 + l16;
    const int r1 = r0 + 16;
#pragma unroll
    for (int i = 0; i < kWToks; ++i) {
#pragma unroll
        for (int m_idx = 0; m_idx < 8; ++m_idx) {
            const int t_local = warp_m * (kWToks * 16) + i * 16 + 2 * m_idx + half;
            const int t = t0 + t_local;
            if (t < a.M) {
                const float mx = sm_inv_max[t_local];
                om[(size_t) t * (size_t) a.ld_y + r0] = (acc[i][0][m_idx] * 4096.0f) * mx;
                om[(size_t) t * (size_t) a.ld_y + r1] = (acc[i][1][m_idx] * 4096.0f) * mx;
            }
        }
    }
#else
    (void) a;
#endif
}

template<int BM>
inline void dispatch_prompt_policy(const PromptGemmArgs& a, cudaStream_t st) {
    const dim3 grd((unsigned) (a.n_mat * (a.strip_rows / 64)), (unsigned) ((a.M + BM - 1) / BM));
    const dim3 blk(256);
    switch (a.n) {
        case 40: stq_prompt_g11_kernel<BM, 40><<<grd, blk, 0, st>>>(a); break;
        case 46: stq_prompt_g11_kernel<BM, 46><<<grd, blk, 0, st>>>(a); break;
        case 48: stq_prompt_g11_kernel<BM, 48><<<grd, blk, 0, st>>>(a); break;
        case 50: stq_prompt_g11_kernel<BM, 50><<<grd, blk, 0, st>>>(a); break;
        case 52: stq_prompt_g11_kernel<BM, 52><<<grd, blk, 0, st>>>(a); break;
        case 54: stq_prompt_g11_kernel<BM, 54><<<grd, blk, 0, st>>>(a); break;
        case 56: stq_prompt_g11_kernel<BM, 56><<<grd, blk, 0, st>>>(a); break;
        case 58: stq_prompt_g11_kernel<BM, 58><<<grd, blk, 0, st>>>(a); break;
        case 60: stq_prompt_g11_kernel<BM, 60><<<grd, blk, 0, st>>>(a); break;
        case 62: stq_prompt_g11_kernel<BM, 62><<<grd, blk, 0, st>>>(a); break;
        case 64: stq_prompt_g11_kernel<BM, 64><<<grd, blk, 0, st>>>(a); break;
        default: stq_prompt_g11_kernel<BM, 0><<<grd, blk, 0, st>>>(a); break;
    }
}

/// Launch native RDNA 3 WMMA dense STQ-Trellis (PAIR1) prompt GEMM for arbitrary M >= 1.
inline void launch_prompt_gemm(const PromptGemmArgs& a, cudaStream_t st) {
    if (a.M > 128) dispatch_prompt_policy<256>(a, st);
    else dispatch_prompt_policy<128>(a, st);
}

}  // namespace basalt::kernels::stq_g11

#endif  // BASALT_BACKEND_HIP
