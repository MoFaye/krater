// src/models/museglimmer/kernels/attn_prompt_g11.cu - a prompt chunk's attention over fp16/fp8/int8/nvfp4 caches on the
// gfx11 matrix units, after vision/attn_g11.cu.  A wave takes 16 rows of one query head over their keys, 16 at a step: the
// scores, their exponentials beside a running maximum, the values, all in registers.  A block's eight waves are eight heads
// of the same rows and read the same keys and values at about the same time.  Both come as FP16 tiles (tiles_k), unpacked
// once a layer into memory the attention leaves idle: one KV head (or key-chunk strip) after another where all do not fit.
#include "basalt/models/museglimmer/kernels.hpp"
#include "kv_fp4.cuh"

#include "basalt/gpu/gfx11_wmma.hpp"
#include "basalt/gpu/runtime.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {

#if defined(BASALT_BACKEND_HIP)
namespace {

constexpr int HD = 128, HT = HD / 16, kWaves = 8, kT = 16, kTile = kT * kT, G = 2;   // G tiles loaded ahead

struct Args {
    const float *q, *gate;
    const uint8_t *k, *v;        // the caches
    const uint16_t *kt, *vt;     // [heads][chunks][HT][16][16]
    float* out;
    float2* meta;                // [rows][n_head] (mo, sum) between key-chunk strips; null for single-strip passes
    int64_t pos0, ld_gate, cs, vcs, cap;
    int n_head, n_kv, window, rows, c0, chunks;
    int h0, heads;               // this pass's KV heads
    bool first_strip, last_strip;
};

template <int KF>
__device__ __forceinline__ uint4 decode8_kv(const uint8_t* base, int64_t stride, int64_t cell, int h, int n_kv, int e, bool ok) {
    if (!ok) return make_uint4(0u, 0u, 0u, 0u);
    const uint8_t* row_ptr = base + cell * stride;
    if constexpr (KF == (int) KvType::F16) {
        return *reinterpret_cast<const uint4*>(row_ptr + (int64_t) h * HD * 2 + 16 * e);
    } else if constexpr (KF == (int) KvType::F8) {
        const uint2 w2 = *reinterpret_cast<const uint2*>(row_ptr + (int64_t) h * HD + 8 * e);
        const unsigned w[2] = {w2.x, w2.y};
        __half2 o2[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
            o2[k] = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w[k >> 1] >> (16 * (k & 1))), __NV_E4M3));
        return *reinterpret_cast<const uint4*>(o2);
    } else if constexpr (KF == (int) KvType::I8) {
        const uint2 w2 = *reinterpret_cast<const uint2*>(row_ptr + (int64_t) h * HD + 8 * e);
        const unsigned w[2] = {w2.x, w2.y};
        const __half sch = *reinterpret_cast<const __half*>(
            row_ptr + (int64_t) n_kv * HD + (int64_t) (h * (HD / kKvGroup) + (8 * e) / kKvGroup) * 2);
        const float sc = __half2float(sch);
        __half2 o2[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const unsigned u = w[k >> 1] >> (16 * (k & 1));
            o2[k] = __floats2half2_rn((float) (int8_t) (u & 0xffu) * sc, (float) (int8_t) ((u >> 8) & 0xffu) * sc);
        }
        return *reinterpret_cast<const uint4*>(o2);
    } else { // KvType::N4
        const uint32_t codes = *reinterpret_cast<const uint32_t*>(row_ptr + (int64_t) h * (HD / 2) + 4 * e);
        const uint8_t sc = *(row_ptr + (int64_t) n_kv * (HD / 2) + (int64_t) h * (HD / kKvGroup4) + e / 2);
        return kv4_decode8(codes, sc);
    }
}

// cells 16 c .. 16 c + 15 of chunk c0 + blockIdx.x: a key's 16 values together, a value's 16 cells together
template <int KF>
__global__ void __launch_bounds__(256) tiles_k(const Args a) {
    const int c = blockIdx.x;
    const int64_t cell0 = (int64_t) (a.c0 + c) * kT % a.cap, end = a.pos0 + a.rows - (int64_t) (a.c0 + c) * kT;
    uint16_t* const kt = const_cast<uint16_t*>(a.kt);
    uint16_t* const vt = const_cast<uint16_t*>(a.vt);
    if constexpr (KF == (int) KvType::F16) {
        for (int j = threadIdx.x; j < a.heads * HD; j += blockDim.x) {
            const int h = j / HD, d = j % HD;
            const size_t at = (((size_t) h * a.chunks + c) * HT + d / kT) * kTile + (size_t) (d % kT) * kT;
            uint16_t x[16];
#pragma unroll
            for (int i = 0; i < kT; ++i) x[i] = i < end ? *(const uint16_t*) (a.v + (cell0 + i) * a.vcs + ((a.h0 + h) * HD + d) * 2) : (uint16_t) 0;
            uint4 two[2];
            __builtin_memcpy(two, x, 32);
            *reinterpret_cast<uint4*>(vt + at) = two[0], *reinterpret_cast<uint4*>(vt + at + 8) = two[1];
        }
    } else {
        // Coalesced vectorized decode of V into shared memory, then transpose to [HT][16][16] (avoids redundant per-channel dequant).
        __shared__ __align__(16) uint16_t sv[kT][HD + 8];
        const int r = threadIdx.x / (2 * HT), e = threadIdx.x % (2 * HT);
        for (int h = 0; h < a.heads; ++h) {
            const uint4 vv = decode8_kv<KF>(a.v, a.vcs, cell0 + r, a.h0 + h, a.n_kv, e, r < end);
            *reinterpret_cast<uint4*>(&sv[r][8 * e]) = vv;
            __syncthreads();
            if (threadIdx.x < HD) {
                const int d = threadIdx.x;
                const size_t at = (((size_t) h * a.chunks + c) * HT + d / kT) * kTile + (size_t) (d % kT) * kT;
                uint16_t x[16];
#pragma unroll
                for (int i = 0; i < kT; ++i) x[i] = sv[i][d];
                uint4 two[2];
                __builtin_memcpy(two, x, 32);
                *reinterpret_cast<uint4*>(vt + at) = two[0], *reinterpret_cast<uint4*>(vt + at + 8) = two[1];
            }
            if (h + 1 < a.heads) __syncthreads();
        }
    }
    for (int j = threadIdx.x; j < a.heads * kT * 2 * HT; j += blockDim.x) {
        const int h = j / (kT * 2 * HT), r = j / (2 * HT) % kT, e = j % (2 * HT);
        const uint4 x = decode8_kv<KF>(a.k, a.cs, cell0 + r, a.h0 + h, a.n_kv, e, r < end);
        *reinterpret_cast<uint4*>(kt + (((size_t) h * a.chunks + c) * HT + e / 2) * kTile + (size_t) r * kT + (e & 1) * 8) = x;
    }
}

#if defined(BASALT_HIP_GFX11)
typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
using v4u = unsigned __attribute__((ext_vector_type(4), aligned(4)));
using gv4 = const __attribute__((address_space(1))) v4u;
__device__ __forceinline__ v16h row16(const uint16_t* p) {
    v4u a[2];
    a[0] = *(gv4*) (uintptr_t) p;
    a[1] = *(gv4*) (uintptr_t) (p + 8);
    v16h r;
    __builtin_memcpy(&r, a, 32);
    return r;
}
__device__ __forceinline__ uint32_t pack_half(float lo, float hi) {
    const __half2 p = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&p);
}
__device__ __forceinline__ float other_half(float v) {   // the lane 16 away
    const uint32_t u = __float_as_uint(v);
    return __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
}
#endif

__global__ void __launch_bounds__(kWaves * 32) attn_prompt_g11_k(const Args a) {
#if defined(BASALT_HIP_GFX11)
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = threadIdx.x & 31, r = lane & 15, half = lane >> 4;
    const int per = a.n_head / a.n_kv / kWaves, first = (int) blockIdx.x / per * kT, last = min(first + kT, a.rows) - 1;
    const int hk = blockIdx.y, head = (a.h0 + hk) * (a.n_head / a.n_kv) + (int) blockIdx.x % per * kWaves + wave;
    const int row = min(first + r, last);
    const int64_t hi = a.pos0 + row, lo = a.window > 0 ? max((int64_t) 0, hi - a.window + 1) : 0;
    const int64_t all_hi = a.pos0 + first, all_lo = a.window > 0 ? max((int64_t) 0, a.pos0 + last - a.window + 1) : 0;   // keys of every row
    const int full_c0 = (int) ((a.window > 0 ? max((int64_t) 0, all_hi - a.window + 1) : 0) >> 4);
    const int full_c1 = (int) ((a.pos0 + last) >> 4) + 1;
    const int c0 = max(full_c0, a.c0), c1 = min(full_c1, a.c0 + a.chunks);
    const size_t base = (size_t) hk * a.chunks * HT * kTile;
    const uint16_t *kp = a.kt + base + r * kT, *vp = a.vt + base + r * kT;
    v16h q[HT];
    v8f o[HT];
    const float* qr = a.q + ((size_t) row * a.n_head + head) * HD;
    float* y = a.out + ((size_t) row * a.n_head + head) * HD;
    float mo = -1e30f, sum = 0.f;   // finite: a window's last rows have no key of their own in the first step
    if (a.first_strip) {
#pragma unroll
        for (int t = 0; t < HT; ++t) o[t] = {0, 0, 0, 0, 0, 0, 0, 0};
    } else {
        const float2 ms = a.meta[(size_t) row * a.n_head + head];
        mo = ms.x;
        sum = half ? 0.f : ms.y;
#pragma unroll
        for (int t = 0; t < HT; ++t)
#pragma unroll
            for (int m = 0; m < 8; ++m) o[t][m] = y[t * kT + 2 * m + half];
    }
    if (c0 < c1) {
#pragma unroll
        for (int t = 0; t < HT; ++t) {
            uint32_t w[8];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float4 x = *reinterpret_cast<const float4*>(qr + t * 16 + 4 * u);
                w[2 * u] = pack_half(x.x, x.y), w[2 * u + 1] = pack_half(x.z, x.w);
            }
            __builtin_memcpy(&q[t], w, 32);
        }
        const auto load = [&](int c, int t0, v16h* d) {   // tiles t0.. of chunk c: its keys' HT, then its values'
            const size_t at = (size_t) (c - a.c0) * HT * kTile;
#pragma unroll
            for (int i = 0; i < G; ++i) {
                const int t = t0 + i;
                if (t >= HT) d[i] = row16(vp + at + (t - HT) * kTile);
                else d[i] = row16(kp + at + t * kTile);
            }
            asm volatile("" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);   // else the scheduler moves the loads down to their product and every one waits
        };
        v16h cur[G];
        load(c0, 0, cur);
#pragma unroll 1
        for (int c = c0; c < c1; ++c) {
            const bool edge = (int64_t) c * kT + kT - 1 > all_hi || (int64_t) c * kT < all_lo;   // not every row's own keys
            v8f s = {0, 0, 0, 0, 0, 0, 0, 0};
            v16h p;
#pragma unroll
            for (int t0 = 0; t0 < 2 * HT; t0 += G) {
                v16h nxt[G];
                if (t0 + G < 2 * HT) load(c, t0 + G, nxt);
                else load(c + 1 < c1 ? c + 1 : c, 0, nxt);
                if (t0 == HT) {   // the scores are in: this lane has its row's keys 2 m + half
                    if (edge) {
#pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            const int64_t key = (int64_t) c * kT + 2 * m + half;
                            s[m] = key >= lo && key <= hi ? s[m] : -INFINITY;
                        }
                    }
                    float mx = s[0];
#pragma unroll
                    for (int m = 1; m < 8; ++m) mx = fmaxf(mx, s[m]);
                    mx = fmaxf(mx, other_half(mx));
                    if (mx > mo) {
                        const float f = __expf(mo - mx);
#pragma unroll
                        for (int t = 0; t < HT; ++t) o[t] *= f;
                        sum *= f, mo = mx;
                    }
                    uint32_t w[8];
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const float e = __expf(s[m] - mo), b = other_half(e);
                        sum += e;
                        w[m] = half ? pack_half(b, e) : pack_half(e, b);
                    }
                    __builtin_memcpy(&p, w, 32);
                }
#pragma unroll
                for (int i = 0; i < G; ++i) {
                    const int t = t0 + i;
                    if (t < HT) s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(cur[i], q[t], s);
                    else o[t - HT] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(cur[i], p, o[t - HT]);
                }
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int i = 0; i < G; ++i) cur[i] = nxt[i];
            }
        }
    }
    if (first + r > last) return;
    const float total_sum = sum + other_half(sum);
    if (!a.last_strip) {
        if (!half) a.meta[(size_t) row * a.n_head + head] = make_float2(mo, total_sum);
#pragma unroll
        for (int t = 0; t < HT; ++t)
#pragma unroll
            for (int m = 0; m < 8; ++m) y[t * kT + 2 * m + half] = o[t][m];
        return;
    }
    const float inv = 1.f / total_sum;
    const float* g = a.gate + (size_t) row * a.ld_gate + (size_t) head * HD;
#pragma unroll
    for (int t = 0; t < HT; ++t)
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int d = t * kT + 2 * m + half;
            y[d] = o[t][m] * inv * (1.f / (1.f + expf(-g[d])));
        }
#endif
}

void go(const Args& a, KvType kv_type, cudaStream_t s) {
    switch (kv_type) {
    case KvType::F16: tiles_k<(int) KvType::F16><<<a.chunks, 256, 0, s>>>(a); break;
    case KvType::F8:  tiles_k<(int) KvType::F8><<<a.chunks, 256, 0, s>>>(a);  break;
    case KvType::I8:  tiles_k<(int) KvType::I8><<<a.chunks, 256, 0, s>>>(a);  break;
    case KvType::N4:  tiles_k<(int) KvType::N4><<<a.chunks, 256, 0, s>>>(a);  break;
    }
    attn_prompt_g11_k<<<dim3((unsigned) ((a.rows + kT - 1) / kT * (a.n_head / a.n_kv / kWaves)), (unsigned) a.heads), kWaves * 32, 0, s>>>(a);
}

}  // namespace

bool attn_prompt_g11(const AttnPrompt& p, int rows, void* room, size_t room_bytes, void* stream) {
    static const int mode = [] { const char* e = std::getenv("BASALT_GLIMMER_PROMPT_ATTN"); return e ? std::atoi(e) : 1; }();   // 0: the ported attention, 2: one KV head at a time
    const LayerShape& sh = p.sh;
    if (mode == 0 || rows < 1 || sh.hd != HD || sh.n_kv < 1 || sh.n_head / sh.n_kv % kWaves ||
        (p.kv.cap % kT && p.pos0 + rows > p.kv.cap) ||   // a ring turns at a whole chunk
        !basalt::gpu::has_gfx11_wmma())
        return false;
    Args a{};
    a.q = p.q, a.gate = p.gate, a.ld_gate = p.ld_gate, a.out = p.out, a.pos0 = p.pos0, a.rows = rows;
    a.k = static_cast<const uint8_t*>(p.kv.k), a.v = static_cast<const uint8_t*>(p.kv.v), a.cap = p.kv.cap;
    const int64_t cb = kv_cell_bytes(p.kv_type, sh.n_kv, HD);
    a.cs = p.kv.cs ? p.kv.cs : cb, a.vcs = p.kv.vcs ? p.kv.vcs : cb;
    a.n_head = sh.n_head, a.n_kv = sh.n_kv, a.window = sh.window;
    const int all_c0 = (int) ((sh.window > 0 ? std::max<int64_t>(0, p.pos0 - sh.window + 1) : 0) / kT);
    const int all_chunks = (int) ((p.pos0 + rows - 1) / kT) + 1 - all_c0;
    const size_t chunk_bytes = (size_t) HT * kTile * 2;          // one chunk of one KV head (K or V)
    const size_t one = (size_t) all_chunks * chunk_bytes;        // a KV head's full keys, or full values
    const int fit = (int) std::min<size_t>((size_t) (mode == 2 ? 1 : sh.n_kv), room_bytes / (2 * one));
    if (fit >= 1) {
        a.c0 = all_c0, a.chunks = all_chunks;
        a.meta = nullptr, a.first_strip = true, a.last_strip = true;
        for (a.h0 = 0; a.h0 < sh.n_kv; a.h0 += fit) {
            a.heads = std::min(fit, sh.n_kv - a.h0);
            a.kt = static_cast<const uint16_t*>(room), a.vt = a.kt + (size_t) a.heads * (one / 2);
            go(a, p.kv_type, (cudaStream_t) stream);
        }
    } else {
        // Key-chunk stripping when a single KV head's tiles exceed scratch (e.g. 83K-256K global layers).
        const size_t meta_bytes = (((size_t) rows * sh.n_head * sizeof(float2)) + 255) & ~(size_t) 255;
        if (room_bytes <= meta_bytes) return false;
        const size_t avail = room_bytes - meta_bytes;
        const int strip_chunks = (int) std::min<size_t>((size_t) all_chunks, avail / (2 * chunk_bytes));
        if (strip_chunks < 1) return false;
        auto* base = static_cast<uint8_t*>(room);
        a.meta = reinterpret_cast<float2*>(base);
        const uint16_t* tile_base = reinterpret_cast<const uint16_t*>(base + meta_bytes);
        for (a.h0 = 0; a.h0 < sh.n_kv; ++a.h0) {
            a.heads = 1;
            for (int off = 0; off < all_chunks; off += strip_chunks) {
                a.c0 = all_c0 + off;
                a.chunks = std::min(strip_chunks, all_chunks - off);
                a.first_strip = (off == 0);
                a.last_strip = (off + a.chunks >= all_chunks);
                const size_t strip_one = (size_t) a.chunks * chunk_bytes;
                a.kt = tile_base, a.vt = a.kt + strip_one / 2;
                go(a, p.kv_type, (cudaStream_t) stream);
            }
        }
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt_g11: ") + cudaGetErrorString(e));
    return true;
}
#else
bool attn_prompt_g11(const AttnPrompt&, int, void*, size_t, void*) { return false; }
#endif

}  // namespace basalt::models::museglimmer
