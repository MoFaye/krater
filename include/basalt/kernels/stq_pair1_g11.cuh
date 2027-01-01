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
#include <stdexcept>
#include <string>
#include <type_traits>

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
/// Layout: `hi` is [n_mat][K/16][T][16] fp16 (matrix m at hi + m * T * K), `inv` is [n_mat][K/128][T] f32
/// (matrix m at inv + m * T * K / 128), and `out` receives [n_mat][splits][T][rows] f32 (matrix m at
/// out + m * splits * T * rows as `splits` partial sums of [T][rows] each; dense_splits() chooses 1 or 3).
struct DenseRowsArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    const __half* hi;
    const float* inv;
    float* out;
    int K, rows, T, n, n_mat, n1, splits;
};

/// Model-agnostic prompt GEMM arguments (single matrix or dual gate+up of one rate, arbitrary M >= 1).
/// Layout: `hi` is [n_mat][M][K] fp16 and `inv` is [n_mat][K/128][M] f32, normalized in place once via
/// launch_prompt_normalize() (which leaves per-token max scale in inv[m][0][t]). `rows` is the full matrix height;
/// [row0, row0 + strip_rows) is the computed strip (multiples of 128). `K` must satisfy 255 * K * 2 < 2^32.
struct PromptGemmArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    const __half* hi;
    const float* inv;
    float* out;
    int64_t ld_y;
    int K, M, row0, strip_rows, n, n_mat, rows;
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
    if (std::strstr(BASALT_HIP_ARCHES_STR, "gfx1100") == nullptr) return false;
#endif
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return false;
    static std::atomic<int8_t> cache[64]{};
    const int8_t c = cache[dev].load(std::memory_order_acquire);
    if (c != 0) return c > 0;
    hipDeviceProp_t prop{};
    bool ok = false;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
        // Wave32 operand-A lane-parity selection is hardware-verified (including NaN poison-lane checks) on gfx1100.
        ok = std::strncmp(prop.gcnArchName, "gfx1100", 7) == 0 && prop.warpSize == 32;
    }
    cache[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

// What shapes these kernels (measured on a 7900 XTX):
//   - A wave half of the wave32 WMMA reads operand A only from the lanes whose row parity is the half's: the other 16
//     lanes are free to decode the second half of those rows, and A needs only half the shared-memory reads.
//   - One lane's words: 1.1 ns from shared memory, 0.7 ns from L0. Reads of 64 bits and more from shared memory that are
//     not aligned to their size are split and cost 40 ns.
//   - Dependent instructions back to back stall the whole SIMD, so eight codewords go through the decoder interleaved.

/// Partial sums over K a decode launch writes. Small matrices give too few blocks to fill the card evenly (208 blocks on
/// 48 WGPs); three K parts do. Depends on the shape and the caller's room only, never on T: rows stay bit-identical.
inline int dense_splits(int64_t rows, int64_t K, int64_t max_rows_room) {
    return rows < 8192 && K >= 12 * kHad && 3 * rows <= max_rows_room ? 3 : 1;
}

/// Bit windows of the 4 codewords (16 bits each) a lane decodes: group g of a row is codewords {2g, 2g+4, 2g+1, 2g+5},
/// the order of the activations' 16-byte pieces. Word h0 holds the first one's end, d[] the distances to the others'.
struct Pair1Windows {
    int h0;
    int d[4], sh[4];
};
__host__ __device__ constexpr Pair1Windows pair1_windows(int n, int row, int g) {
    Pair1Windows w{};
    const int r_lo = row & 7, hi_row = (row >> 3) & 1;
    for (int i = 0; i < 4; ++i) {
        const int s = 2 * g + (i >> 1);
        const int e = pair1_step_end(n, 8 * (r_lo * 4 + s) - 1) + pair1_step_end(n, (hi_row ? 5 : 1) + ((i & 1) ? 2 : 0));
        const int h = (e - 1) >> 5;
        if (i == 0) w.h0 = h;
        w.d[i] = h - w.h0;
        w.sh[i] = ((h + 1) << 5) - e;
    }
    return w;
}
__host__ __device__ constexpr int pair1_dmin(int n, int i) {
    int r = 9;
    for (int l = 0; l < 32; ++l) {
        const int d = pair1_windows(n, l & 15, l >> 4).d[i];
        if (d < r) r = d;
    }
    return r;
}
__host__ __device__ constexpr int pair1_dmax(int n, int i) {
    int r = 0;
    for (int l = 0; l < 32; ++l) {
        const int d = pair1_windows(n, l & 15, l >> 4).d[i];
        if (d > r) r = d;
    }
    return r;
}

#if defined(BASALT_HIP_GFX11)
using v16h = _Float16 __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));
using v2h = _Float16 __attribute__((ext_vector_type(2)));
using u32x3 = uint32_t __attribute__((ext_vector_type(3)));
struct U32x2A4 { uint32_t x, y; };
struct U32x3A4 { uint32_t x, y, z; };
static_assert(alignof(U32x2A4) == 4 && sizeof(U32x2A4) == 8);
static_assert(alignof(U32x3A4) == 4 && sizeof(U32x3A4) == 12);

// Global load at a uniform base plus a lane's 32-bit byte offset.
template<class T>
__device__ __forceinline__ T load_at(const char* base, uint32_t off) {
    return *(const __attribute__((address_space(1))) T*) ((const __attribute__((address_space(1))) char*) base + (size_t) off);
}
__device__ __forceinline__ uint32_t wave_uniform(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }
__device__ __forceinline__ const char* wave_uniform(const char* p) {
    const uint64_t v = (uint64_t) p;
    return (const char*) ((uint64_t) wave_uniform((uint32_t) v) | ((uint64_t) wave_uniform((uint32_t) (v >> 32)) << 32));
}
// Barrier for shared memory only: __syncthreads would also invalidate L0.
__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Eight codewords (low 16 bits of cw[]; the upper bits may hold anything) to FP16 pairs v[], times 1/4096 of the codebook
// (the exact factor is applied once to the sums). p = cw * mult; value = {lo + hi of p & mask0, lo + hi of rotl(p, 3) & mask1}.
// EXCHANGE: cw[] returns the pairs of the neighbor lane (lane ^ 1), which decodes the row's other half.
// asm so that every instruction stays 8 apart from the one it depends on.
template<bool EXCHANGE>
__device__ __forceinline__ void pair1_decode8(uint32_t (&cw)[8], uint32_t (&v)[8], const Pair1Row r, uint32_t mask1) {
    if constexpr (EXCHANGE) {
        asm("v_pk_mul_lo_u16 %0, %8, %16 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %1, %9, %16 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %2, %10, %16 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %3, %11, %16 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %4, %12, %16 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %5, %13, %16 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %6, %14, %16 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %7, %15, %16 op_sel_hi:[0,1]\n\t"
        "v_mad_u32_u16 %8, %8, %17, %0\n\t"
        "v_mad_u32_u16 %9, %9, %17, %1\n\t"
        "v_mad_u32_u16 %10, %10, %17, %2\n\t"
        "v_mad_u32_u16 %11, %11, %17, %3\n\t"
        "v_mad_u32_u16 %12, %12, %17, %4\n\t"
        "v_mad_u32_u16 %13, %13, %17, %5\n\t"
        "v_mad_u32_u16 %14, %14, %17, %6\n\t"
        "v_mad_u32_u16 %15, %15, %17, %7\n\t"
        "v_and_b32 %0, %18, %8\n\t"
        "v_and_b32 %1, %18, %9\n\t"
        "v_and_b32 %2, %18, %10\n\t"
        "v_and_b32 %3, %18, %11\n\t"
        "v_and_b32 %4, %18, %12\n\t"
        "v_and_b32 %5, %18, %13\n\t"
        "v_and_b32 %6, %18, %14\n\t"
        "v_and_b32 %7, %18, %15\n\t"
        "v_alignbit_b32 %8, %8, %8, 29\n\t"
        "v_alignbit_b32 %9, %9, %9, 29\n\t"
        "v_alignbit_b32 %10, %10, %10, 29\n\t"
        "v_alignbit_b32 %11, %11, %11, 29\n\t"
        "v_alignbit_b32 %12, %12, %12, 29\n\t"
        "v_alignbit_b32 %13, %13, %13, 29\n\t"
        "v_alignbit_b32 %14, %14, %14, 29\n\t"
        "v_alignbit_b32 %15, %15, %15, 29\n\t"
        "v_and_b32 %8, %19, %8\n\t"
        "v_and_b32 %9, %19, %9\n\t"
        "v_and_b32 %10, %19, %10\n\t"
        "v_and_b32 %11, %19, %11\n\t"
        "v_and_b32 %12, %19, %12\n\t"
        "v_and_b32 %13, %19, %13\n\t"
        "v_and_b32 %14, %19, %14\n\t"
        "v_and_b32 %15, %19, %15\n\t"
        "v_add_f16_e64 %0.l, %0.l, %0.h\n\t"
        "v_add_f16_e64 %1.l, %1.l, %1.h\n\t"
        "v_add_f16_e64 %2.l, %2.l, %2.h\n\t"
        "v_add_f16_e64 %3.l, %3.l, %3.h\n\t"
        "v_add_f16_e64 %4.l, %4.l, %4.h\n\t"
        "v_add_f16_e64 %5.l, %5.l, %5.h\n\t"
        "v_add_f16_e64 %6.l, %6.l, %6.h\n\t"
        "v_add_f16_e64 %7.l, %7.l, %7.h\n\t"
        "v_add_f16_e64 %0.h, %8.l, %8.h\n\t"
        "v_add_f16_e64 %1.h, %9.l, %9.h\n\t"
        "v_add_f16_e64 %2.h, %10.l, %10.h\n\t"
        "v_add_f16_e64 %3.h, %11.l, %11.h\n\t"
        "v_add_f16_e64 %4.h, %12.l, %12.h\n\t"
        "v_add_f16_e64 %5.h, %13.l, %13.h\n\t"
        "v_add_f16_e64 %6.h, %14.l, %14.h\n\t"
        "v_add_f16_e64 %7.h, %15.l, %15.h\n\t"
        "v_permlane16_b32 %8, %0, %20, %21\n\t"
        "v_permlane16_b32 %9, %1, %20, %21\n\t"
        "v_permlane16_b32 %10, %2, %20, %21\n\t"
        "v_permlane16_b32 %11, %3, %20, %21\n\t"
        "v_permlane16_b32 %12, %4, %20, %21\n\t"
        "v_permlane16_b32 %13, %5, %20, %21\n\t"
        "v_permlane16_b32 %14, %6, %20, %21\n\t"
        "v_permlane16_b32 %15, %7, %20, %21\n\t"
        : "=&v"(v[0]), "=&v"(v[1]), "=&v"(v[2]), "=&v"(v[3]), "=&v"(v[4]), "=&v"(v[5]), "=&v"(v[6]), "=&v"(v[7]),
          "+v"(cw[0]), "+v"(cw[1]), "+v"(cw[2]), "+v"(cw[3]), "+v"(cw[4]), "+v"(cw[5]), "+v"(cw[6]), "+v"(cw[7])
        : "s"(r.mult & 0xffff0000u), "s"(r.mult), "s"(r.mask0), "s"(mask1), "s"(0x67452301u), "s"(0xefcdab89u));
    } else {
        asm("v_pk_mul_lo_u16 %0, %8, %16 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %1, %9, %16 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %2, %10, %16 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %3, %11, %16 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %4, %12, %16 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %5, %13, %16 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %6, %14, %16 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %7, %15, %16 op_sel_hi:[0,1]\n\t"
        "v_mad_u32_u16 %8, %8, %17, %0\n\t"
        "v_mad_u32_u16 %9, %9, %17, %1\n\t"
        "v_mad_u32_u16 %10, %10, %17, %2\n\t"
        "v_mad_u32_u16 %11, %11, %17, %3\n\t"
        "v_mad_u32_u16 %12, %12, %17, %4\n\t"
        "v_mad_u32_u16 %13, %13, %17, %5\n\t"
        "v_mad_u32_u16 %14, %14, %17, %6\n\t"
        "v_mad_u32_u16 %15, %15, %17, %7\n\t"
        "v_and_b32 %0, %18, %8\n\t"
        "v_and_b32 %1, %18, %9\n\t"
        "v_and_b32 %2, %18, %10\n\t"
        "v_and_b32 %3, %18, %11\n\t"
        "v_and_b32 %4, %18, %12\n\t"
        "v_and_b32 %5, %18, %13\n\t"
        "v_and_b32 %6, %18, %14\n\t"
        "v_and_b32 %7, %18, %15\n\t"
        "v_alignbit_b32 %8, %8, %8, 29\n\t"
        "v_alignbit_b32 %9, %9, %9, 29\n\t"
        "v_alignbit_b32 %10, %10, %10, 29\n\t"
        "v_alignbit_b32 %11, %11, %11, 29\n\t"
        "v_alignbit_b32 %12, %12, %12, 29\n\t"
        "v_alignbit_b32 %13, %13, %13, 29\n\t"
        "v_alignbit_b32 %14, %14, %14, 29\n\t"
        "v_alignbit_b32 %15, %15, %15, 29\n\t"
        "v_and_b32 %8, %19, %8\n\t"
        "v_and_b32 %9, %19, %9\n\t"
        "v_and_b32 %10, %19, %10\n\t"
        "v_and_b32 %11, %19, %11\n\t"
        "v_and_b32 %12, %19, %12\n\t"
        "v_and_b32 %13, %19, %13\n\t"
        "v_and_b32 %14, %19, %14\n\t"
        "v_and_b32 %15, %19, %15\n\t"
        "v_add_f16_e64 %0.l, %0.l, %0.h\n\t"
        "v_add_f16_e64 %1.l, %1.l, %1.h\n\t"
        "v_add_f16_e64 %2.l, %2.l, %2.h\n\t"
        "v_add_f16_e64 %3.l, %3.l, %3.h\n\t"
        "v_add_f16_e64 %4.l, %4.l, %4.h\n\t"
        "v_add_f16_e64 %5.l, %5.l, %5.h\n\t"
        "v_add_f16_e64 %6.l, %6.l, %6.h\n\t"
        "v_add_f16_e64 %7.l, %7.l, %7.h\n\t"
        "v_add_f16_e64 %0.h, %8.l, %8.h\n\t"
        "v_add_f16_e64 %1.h, %9.l, %9.h\n\t"
        "v_add_f16_e64 %2.h, %10.l, %10.h\n\t"
        "v_add_f16_e64 %3.h, %11.l, %11.h\n\t"
        "v_add_f16_e64 %4.h, %12.l, %12.h\n\t"
        "v_add_f16_e64 %5.h, %13.l, %13.h\n\t"
        "v_add_f16_e64 %6.h, %14.l, %14.h\n\t"
        "v_add_f16_e64 %7.h, %15.l, %15.h\n\t"
        : "=&v"(v[0]), "=&v"(v[1]), "=&v"(v[2]), "=&v"(v[3]), "=&v"(v[4]), "=&v"(v[5]), "=&v"(v[6]), "=&v"(v[7]),
          "+v"(cw[0]), "+v"(cw[1]), "+v"(cw[2]), "+v"(cw[3]), "+v"(cw[4]), "+v"(cw[5]), "+v"(cw[6]), "+v"(cw[7])
        : "s"(r.mult & 0xffff0000u), "s"(r.mult), "s"(r.mask0), "s"(mask1));
    }
}

// One lane's view of a band-pair tile ([2 bands][N/2] u32): the words of its 4 codewords in each band.
template<int N>
struct BandPair {
    u32x3 v[2];       // words h0..h0 + 2
    uint32_t e[2];    // word h0 - 1 (the band is a ring)
};

template<int N>
struct Pair1Lane {
    static constexpr int W = N / 2;
    static constexpr int kWords = pair1_dmax(N, 3) + 1;
    uint32_t off_v, off_e, sh[4];
    bool far[4];
    int h0;

    __device__ __forceinline__ Pair1Lane(int row, int g) {
        const Pair1Windows w = pair1_windows(N, row, g);
        h0 = w.h0;
        off_v = (uint32_t) w.h0 * 4u;
        off_e = (uint32_t) (w.h0 == 0 ? W - 1 : w.h0 - 1) * 4u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sh[i] = (uint32_t) w.sh[i];
            far[i] = w.d[i] > pair1_dmin(N, i);
        }
    }

    // LAST: the matrix's last tile, where the wide read could pass the end of the allocation by up to two words.
    template<bool LAST>
    __device__ __forceinline__ void load(BandPair<N>& t, const char* tile) const {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const char* p = tile + q * W * 4;
            if constexpr (LAST) {
                t.v[q].x = load_at<uint32_t>(p, off_v);
                if constexpr (kWords > 1) t.v[q].y = load_at<uint32_t>(p, (uint32_t) min(h0 + 1, W - 1) * 4u);
                if constexpr (kWords > 2) t.v[q].z = load_at<uint32_t>(p, (uint32_t) min(h0 + 2, W - 1) * 4u);
            } else if constexpr (kWords == 3) {
                const U32x3A4 u = load_at<U32x3A4>(p, off_v);
                t.v[q] = {u.x, u.y, u.z};
            } else if constexpr (kWords == 2) {
                const U32x2A4 u = load_at<U32x2A4>(p, off_v);
                t.v[q].x = u.x;
                t.v[q].y = u.y;
            } else {
                t.v[q].x = load_at<uint32_t>(p, off_v);
            }
            t.e[q] = load_at<uint32_t>(p, off_e);
        }
    }

    template<int I>
    static __device__ __forceinline__ uint32_t word(const BandPair<N>& t, int q) {
        if constexpr (I == 0) return t.e[q];
        else if constexpr (I == 1) return t.v[q].x;
        else if constexpr (I == 2) return t.v[q].y;
        else return t.v[q].z;
    }
    template<int I>
    __device__ __forceinline__ uint32_t window(const BandPair<N>& t, int q) const {
        constexpr int lo = pair1_dmin(N, I), hi = pair1_dmax(N, I);
        static_assert(hi - lo <= 1, "a window lies in one of two word pairs");
        uint32_t a = word<lo>(t, q), b = word<lo + 1>(t, q);
        if constexpr (hi != lo) {
            a = far[I] ? word<lo + 1>(t, q) : a;
            b = far[I] ? word<lo + 2>(t, q) : b;
        }
        return __funnelshift_r(b, a, sh[I]);
    }
    template<bool EXCHANGE>
    __device__ __forceinline__ void decode(const BandPair<N>& t, uint32_t (&mine)[8], uint32_t (&other)[8]) const {
        constexpr Pair1Row r = pair1_row(N);
        other[0] = window<0>(t, 0), other[1] = window<1>(t, 0), other[2] = window<2>(t, 0), other[3] = window<3>(t, 0);
        other[4] = window<0>(t, 1), other[5] = window<1>(t, 1), other[6] = window<2>(t, 1), other[7] = window<3>(t, 1);
        pair1_decode8<EXCHANGE>(other, mine, r, pair1_mask1_rot3(r));
    }
};

// A token's 16 activations, the two 16-byte pieces in the order of this wave half: every load covers 512 bytes in a row.
__device__ __forceinline__ v16h load_x16(const char* tile, uint32_t off0, uint32_t off1) {
    const uint4 u[2] = {load_at<uint4>(tile, off0), load_at<uint4>(tile, off1)};
    v16h f;
    __builtin_memcpy(&f, u, 32);
    return f;
}
#endif

// ---- Decode kernel (T = 1..64) ---------------------------------------------------------------------------------------
// A block is 4 waves over 2 bands (32 rows) x 16 * G tokens, each wave a quarter of the block's K part. Weights and
// activations go from L0 straight into registers, PF tiles ahead. The partition of K does not depend on T.

struct DenseArgs {   // one matrix
    const uint32_t* w;
    const __half* hi;
    const float* inv;
    float* out;
    int K, rows, T, splits;
};
constexpr int kDenseWaves = 4;

template<int N, int G, int PF>
__global__ void __launch_bounds__(32 * kDenseWaves) stq_dense_g11_kernel(DenseArgs a) {
#if defined(BASALT_HIP_GFX11)
    static_assert(8 % PF == 0);
    constexpr int kToks = 16 * G;
    __shared__ float part[kDenseWaves][kToks][32];
    const int wave = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31), col = lane & 15, half = lane >> 4;
    const int pairs = a.rows / 32, pb = (int) blockIdx.x, split = (int) blockIdx.y, tok0 = (int) blockIdx.z * kToks;
    // Lanes of the half's parity carry their row in operand A; the neighbor lane decodes the row's other group.
    const bool carries = ((lane ^ half) & 1) == 0;
    const Pair1Lane<N> pl((lane & 14) | half, carries ? half : half ^ 1);

    const int nb = a.K / kHad;
    const int part_i = split * kDenseWaves + (int) wave_uniform((uint32_t) wave), parts = a.splits * kDenseWaves;
    const int b0 = part_i * nb / parts, b1 = (part_i + 1) * nb / parts;

    v8f sum0[G], sum1[G];
    uint32_t off_x[G], off_inv[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        sum0[g] = sum1[g] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t t = (uint32_t) min(tok0 + g * 16 + col, a.T - 1);
        off_x[g] = t * 32u;
        off_inv[g] = t * 4u;
    }

    if (b0 < b1) {
        auto run = [&](auto last) {
            constexpr bool LAST = decltype(last)::value;
            const char* w = (const char*) (a.w + ((size_t) pb * (size_t) (a.K / 16) + (size_t) (b0 * 8)) * (size_t) N);
            const char* x = (const char*) a.hi + (size_t) (b0 * 8) * (size_t) a.T * 32u;
            const char* inv = (const char*) (a.inv + (size_t) b0 * (size_t) a.T);
            const int x_step = a.T * 32;
            int left = (b1 - b0) * 8 - 1;
            BandPair<N> wt[PF];
            v16h xt[PF][G];
            auto load = [&](int p) {   // past the wave's last tile: that one again
                pl.template load<LAST>(wt[p], w);
#pragma unroll
                for (int g = 0; g < G; ++g) xt[p][g] = load_x16(x, off_x[g] + 16u * half, off_x[g] + 16u * (half ^ 1));
                const bool more = left > 0;
                --left;
                w += more ? N * 4 : 0;
                x += more ? x_step : 0;
            };
#pragma unroll
            for (int p = 0; p < PF; ++p) load(p);
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll 1
            for (int b = b0; b < b1; ++b) {
                v8f blk0[G], blk1[G];
                float s[G];
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    blk0[g] = blk1[g] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    s[g] = load_at<float>(inv, off_inv[g]);
                }
                inv += a.T * 4;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int p = i % PF;
                    const BandPair<N> cur = wt[p];
                    v16h xc[G];
#pragma unroll
                    for (int g = 0; g < G; ++g) xc[g] = xt[p][g];
                    load(p);
                    __builtin_amdgcn_sched_barrier(0);
                    uint32_t mine[8], other[8];
                    pl.template decode<true>(cur, mine, other);
                    const uint32_t f0[8] = {mine[0], mine[1], mine[2], mine[3], other[0], other[1], other[2], other[3]};
                    const uint32_t f1[8] = {mine[4], mine[5], mine[6], mine[7], other[4], other[5], other[6], other[7]};
                    v16h a0, a1;
                    __builtin_memcpy(&a0, f0, 32);
                    __builtin_memcpy(&a1, f1, 32);
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        blk0[g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, xc[g], blk0[g]);
                        blk1[g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, xc[g], blk1[g]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
#pragma unroll
                for (int g = 0; g < G; ++g)
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        // 4096 (exact) before inv: no overflow for extreme scales
                        sum0[g][j] = fmaf(blk0[g][j] * 4096.0f, s[g], sum0[g][j]);
                        sum1[g][j] = fmaf(blk1[g][j] * 4096.0f, s[g], sum1[g][j]);
                    }
            }
        };
        if (wave_uniform((uint32_t) (pb == pairs - 1 && b1 == nb))) run(std::true_type{});
        else run(std::false_type{});
    }

    const int toks = min(kToks, a.T - tok0);
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int c = g * 16 + col;
        if (c < toks) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {   // swizzled by the token against bank conflicts
                part[wave][c][(2 * j + half) ^ col] = sum0[g][j];
                part[wave][c][(16 + 2 * j + half) ^ col] = sum1[g][j];
            }
        }
    }
    __syncthreads();
    float* out = a.out + (size_t) split * (size_t) a.T * (size_t) a.rows;
    for (int i = (int) threadIdx.x; i < 32 * toks; i += 32 * kDenseWaves) {
        const int c = i >> 5, o = i & 31, q = o ^ (c & 15);
        float v = part[0][c][q];
#pragma unroll
        for (int w = 1; w < kDenseWaves; ++w) v += part[w][c][q];
        out[(size_t) (tok0 + c) * (size_t) a.rows + 32 * pb + o] = v;
    }
#else
    (void) a;
#endif
}

// fn(std::integral_constant<int, n>) for the even rate n in 24..64.
template<int N = 24, class F>
inline void with_rate(int n, F&& fn) {
    if (n == N) fn(std::integral_constant<int, N>{});
    else if constexpr (N < 64) with_rate<N + 2>(n, fn);
    else throw std::invalid_argument("stq_g11: unsupported PAIR1 rate_n " + std::to_string(n));
}

/// Launches the decode products for T in 1..64, one launch a matrix (two are faster than one of twice the blocks).
inline void launch_dense_rows(const DenseRowsArgs& a, cudaStream_t st) {
    for (int m = 0; m < a.n_mat; ++m) {
        const size_t at = (size_t) m * (size_t) a.T;
        const DenseArgs d{m == 0 ? a.w0 : a.w1, a.hi + at * (size_t) a.K, a.inv + at * (size_t) (a.K / kHad),
                          a.out + at * (size_t) a.splits * (size_t) a.rows, a.K, a.rows, a.T, a.splits};
        const dim3 blk(32 * kDenseWaves);
        const auto grid = [&](int toks) {
            return dim3((unsigned) (a.rows / 32), (unsigned) a.splits, (unsigned) ((a.T + toks - 1) / toks));
        };
        with_rate(m == 0 ? a.n : a.n1, [&](auto rate) {
            constexpr int N = decltype(rate)::value;
            if (a.T <= 16) stq_dense_g11_kernel<N, 1, 2><<<grid(16), blk, 0, st>>>(d);
            else stq_dense_g11_kernel<N, 2, 1><<<grid(32), blk, 0, st>>>(d);
        });
    }
}

// ---- Prompt ----------------------------------------------------------------------------------------------------------

// Brings every token's 128-blocks to the token's largest inverse scale: hi *= inv / max in FP16 (the factor is a power of
// two in [0, 1], so nothing overflows), and leaves the maximum in inv[matrix][block 0][token]. Token-local.
template<int THREADS>   // a template so that every caller's file may hold it
__global__ void __launch_bounds__(THREADS) stq_prompt_normalize_g11_kernel(__half* hi, float* inv, int K, int M) {
#if defined(BASALT_HIP_GFX11)
    __shared__ float wmax[4];
    const int t = (int) blockIdx.x, m = (int) blockIdx.y, nb = K / kHad, tid = (int) threadIdx.x;
    float* iv = inv + (size_t) m * (size_t) nb * (size_t) M + (size_t) t;
    float mx = 0.f;
    for (int b = tid; b < nb; b += 128) mx = fmaxf(mx, iv[(size_t) b * (size_t) M]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) wmax[tid >> 5] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
    const float rcp = mx > 0.f ? 1.f / mx : 0.f;
    uint4* row = reinterpret_cast<uint4*>(hi + ((size_t) m * (size_t) M + (size_t) t) * (size_t) K);
    for (int j = tid; j < K / 8; j += 128) {
        const _Float16 s = (_Float16) (iv[(size_t) (j >> 4) * (size_t) M] * rcp);
        const v2h s2 = {s, s};
        v2h v[4];
        __builtin_memcpy(v, row + j, 16);
#pragma unroll
        for (int q = 0; q < 4; ++q) v[q] = v[q] * s2;
        __builtin_memcpy(row + j, v, 16);
    }
    __syncthreads();
    if (tid == 0) iv[0] = mx;
#else
    (void) hi, (void) inv, (void) K, (void) M;
#endif
}

/// Once after the activations of a chunk are complete and before the first launch_prompt_gemm on them (in place).
inline void launch_prompt_normalize(__half* hi, float* inv, int K, int M, int n_mat, cudaStream_t st) {
    stq_prompt_normalize_g11_kernel<128><<<dim3((unsigned) M, (unsigned) n_mat), dim3(128), 0, st>>>(hi, inv, K, M);
}

// Prompt GEMM: a block is NT * 4 waves over 64 * NT tokens x 128 rows, 64 values of K a step. The block reads every
// activation and decodes every weight once into shared memory; a wave multiplies 64 tokens x 32 rows (8 products a tile).
// Activations are operand A, so only half the lanes read them. The next step's loads run beside this step's products.
// A token's result does not depend on the tokens beside it, M or NT.
template<int N, int NT>
__global__ void __launch_bounds__(128 * NT) stq_prompt_g11_kernel(PromptGemmArgs a) {
#if defined(BASALT_HIP_GFX11)
    constexpr int NR = 4, KS = 4;                  // row groups of 32, K tiles a step
    constexpr int kToks = 64 * NT, kRows = 32 * NR;
    constexpr int kPairs = KS / NT;                // band pairs a wave decodes a step
    constexpr int kTokStride = kToks / 4;          // a lane loads 4 pieces of 16 bytes, of tokens this far apart
    static_assert(kPairs * NT == KS);
    __shared__ __align__(16) uint4 sx[KS][4 * NT][2][16];
    __shared__ __align__(16) uint4 sw[KS][2 * NR][2][16];

    const int tid = (int) threadIdx.x, wave = (int) wave_uniform(threadIdx.x >> 5);
    const int lane = tid & 31, l16 = lane & 15, half = lane >> 4, wt = wave % NT, wr = wave / NT;
    // Blocks in groups of 8 row tiles over all token tiles: neighbors share rows and tokens in the caches.
    constexpr int kGroup = 8;
    const int ny = a.strip_rows / kRows, nx = (int) gridDim.y, m = (int) blockIdx.x / ny;
    const int lin = ((int) blockIdx.x % ny) * nx + (int) blockIdx.y, gi = lin / (kGroup * nx), y0 = gi * kGroup;
    const int gy = min(ny - y0, kGroup), rem = lin - gi * kGroup * nx;
    const int t0 = rem / gy * kToks, block_r = y0 + rem % gy;

    const int kt_n = a.K / 16, steps = kt_n / KS;
    const int pb0 = (a.row0 >> 5) + block_r * NR;
    const bool last_rows = wave_uniform((uint32_t) (pb0 + NR >= a.rows / 32));
    const Pair1Lane<N> pl(l16, half);
    const char* w_base = (const char*) ((m == 0 ? a.w0 : a.w1) + (size_t) pb0 * (size_t) kt_n * (size_t) N);
    const char* x_base = (const char*) (a.hi + ((size_t) m * (size_t) a.M + (size_t) t0) * (size_t) a.K);

    int w_kt[kPairs], w_pair[kPairs];
    uint4* w_dst0[kPairs];
    uint4* w_dst1[kPairs];
#pragma unroll
    for (int j = 0; j < kPairs; ++j) {
        const int q = wave * kPairs + j;
        w_kt[j] = q / NR;
        w_pair[j] = q % NR;
        w_dst0[j] = &sw[w_kt[j]][2 * w_pair[j]][half][l16];
        w_dst1[j] = &sw[w_kt[j]][2 * w_pair[j] + 1][half][l16];
    }
    const int piece = tid & 7;   // of the token's 128 bytes a step
    uint32_t x_off[4];
    uint4* x_dst[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = (tid >> 3) + j * kTokStride;
        x_off[j] = (uint32_t) min(t, a.M - 1 - t0) * (uint32_t) a.K * 2u + (uint32_t) piece * 16u;
        x_dst[j] = &sx[piece >> 1][t >> 4][piece & 1][(t & 15) ^ piece];   // swizzled against bank conflicts
    }

    v8f acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    BandPair<N> wt_raw[kPairs];
    uint4 x_raw[4];
    auto load = [&](int s) {
#pragma unroll
        for (int j = 0; j < kPairs; ++j) {
            const char* p = wave_uniform(w_base + ((size_t) w_pair[j] * (size_t) kt_n + (size_t) (s * KS + w_kt[j])) * (size_t) (N * 4));
            if (last_rows && s == steps - 1) pl.template load<true>(wt_raw[j], p);
            else pl.template load<false>(wt_raw[j], p);
        }
        const char* x = wave_uniform(x_base + (size_t) s * (size_t) (KS * 32));
#pragma unroll
        for (int j = 0; j < 4; ++j) x_raw[j] = load_at<uint4>(x, x_off[j]);
    };
    const bool carries = ((lane ^ half) & 1) == 0;   // operand A of this half comes from these lanes alone
    if (steps > 0) load(0);
#pragma unroll 1
    for (int s = 0; s < steps; ++s) {
#pragma unroll
        for (int j = 0; j < 4; ++j) *x_dst[j] = x_raw[j];
#pragma unroll
        for (int j = 0; j < kPairs; ++j) {
            uint32_t v[8], scratch[8];
            pl.template decode<false>(wt_raw[j], v, scratch);
            *w_dst0[j] = make_uint4(v[0], v[1], v[2], v[3]);
            *w_dst1[j] = make_uint4(v[4], v[5], v[6], v[7]);
        }
        lds_barrier();
        if (s + 1 < steps) load(s + 1);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int k = 0; k < KS; ++k) {
            const uint4 u0[2] = {sw[k][2 * wr][0][l16], sw[k][2 * wr][1][l16]};
            const uint4 u1[2] = {sw[k][2 * wr + 1][0][l16], sw[k][2 * wr + 1][1][l16]};
            v16h b0, b1;
            __builtin_memcpy(&b0, u0, 32);
            __builtin_memcpy(&b1, u1, 32);
#pragma unroll
            for (int h = 0; h < 4; h += 2) {
                uint4 u[2][2];
                asm volatile("" : "=v"(u[0][0]), "=v"(u[0][1]), "=v"(u[1][0]), "=v"(u[1][1]));   // the other lanes: anything
                if (carries) {
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        u[i][0] = sx[k][wt * 4 + h + i][0][l16 ^ (2 * k)];
                        u[i][1] = sx[k][wt * 4 + h + i][1][l16 ^ (2 * k + 1)];
                    }
                }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    v16h x;
                    __builtin_memcpy(&x, u[i], 32);
                    v8f &s0 = acc[h + i][0], &s1 = acc[h + i][1];
                    s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x, b0, s0);
                    s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x, b1, s1);
                    asm volatile("" : "+v"(s0), "+v"(s1));   // else the products sink past branches and registers spill
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        lds_barrier();
    }

    float* out = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y + (size_t) (block_r * kRows + wr * 32 + l16);
    const float* tok_max = a.inv + (size_t) m * (size_t) (a.K / kHad) * (size_t) a.M;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int t = t0 + wt * 64 + i * 16 + 2 * q + half;
            if (t < a.M) {
                const float mx = tok_max[t];
                out[(size_t) t * (size_t) a.ld_y] = (acc[i][0][q] * 4096.0f) * mx;
                out[(size_t) t * (size_t) a.ld_y + 16] = (acc[i][1][q] * 4096.0f) * mx;
            }
        }
#else
    (void) a;
#endif
}

/// Launches the prompt products for arbitrary M >= 1 on normalized activations.
inline void launch_prompt_gemm(const PromptGemmArgs& a, cudaStream_t st) {
    with_rate(a.n, [&](auto rate) {
        constexpr int N = decltype(rate)::value;
        const auto grid = [&](int toks) {
            return dim3((unsigned) (a.n_mat * (a.strip_rows / 128)), (unsigned) ((a.M + toks - 1) / toks));
        };
        if (a.M > 128) stq_prompt_g11_kernel<N, 4><<<grid(256), dim3(512), 0, st>>>(a);
        else stq_prompt_g11_kernel<N, 2><<<grid(128), dim3(256), 0, st>>>(a);
    });
}

}  // namespace basalt::kernels::stq_g11

#endif  // BASALT_BACKEND_HIP
