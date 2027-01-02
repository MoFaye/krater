// include/basalt/kernels/stq_pair1_g11.cuh - Krater (gfx11): model-agnostic native RDNA 3 WMMA kernels for dense
// STQ-Trellis (PAIR1, pair1-w16-v1) projections — decode (T = 1..64) and prompt (M = 1..inf).
//
// Any model using standard PAIR1 trellis layout [rows/32][K/16][2][rate_n] u16 (rows % 128 == 0, K % 128 == 0,
// even rate_n in 24..64) with Hadamard-128 scaled FP16 activations in mma B-fragment layout can dispatch directly here.
#pragma once

#if defined(BASALT_BACKEND_HIP)

#include "basalt/gpu/gfx11_wmma.hpp"

#include <cuda_bf16.h>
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
/// Layout: `hi` is [n_mat][M][K] fp16 on one scale a token, max scales in the first M of each matrix's [K/128][M] f32 `inv`
/// (launch_prompt_input() writes both; activations scaled by 128-block take launch_prompt_normalize() once, in place).
/// `rows` is the full matrix height; [row0, row0 + strip_rows) is the computed strip (multiples of 128), its first row at
/// `out` [n_mat][M][ld_y] f32. `K` must satisfy 255 * K * 2 < 2^32.
struct PromptGemmArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    const __half* hi;
    const float* inv;
    float* out;
    int64_t ld_y;
    int K, M, row0, strip_rows, n, n_mat, rows;
    /// Output Hadamard-128 times svh (fp16, of the whole matrix) in the product itself; null: the plain sums.
    const uint16_t* svh0 = nullptr;
    const uint16_t* svh1 = nullptr;
    /// With `gate` (the finished gate rows of this strip, [M][ld_y] f32; n_mat 1, svh0 set): h = silu(gate) * y instead of y.
    /// h goes to glu_f32 / glu_bf16 ([M][rows], null: not) and, with next_suh, through the next product's input Hadamard
    /// into next_hi [M][rows] and next_inv [rows/128][M], scaled by 128-block. `out` is unused.
    const float* gate = nullptr;
    float* glu_f32 = nullptr;
    uint16_t* glu_bf16 = nullptr;
    const uint16_t* next_suh = nullptr;
    __half* next_hi = nullptr;
    float* next_inv = nullptr;
};

/// Input stage of up to two prompt products over the same rows: x [M][K] f32 or bf16, with norm_w first brought to
/// rms 1 and times norm_w, then Hadamard-128 of x * suh in fp16 on one power-of-two scale a token.
struct PromptInputArgs {
    const void* x;
    const float* norm_w;
    const uint16_t* suh0;
    const uint16_t* suh1;
    __half* hi;
    float* inv;
    float eps;
    int K, M;
    bool x_bf16;
};
constexpr int kInputThreads = 1024;   // what the sum of squares' order depends on
constexpr int kInputHeld = 8;         // values a thread holds: K up to 8192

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

/// Partial sums over K a decode launch writes. A matrix of few rows gives too few blocks to fill the card evenly (208 blocks
/// on 48 WGPs); three K parts do, but only if their 12 waves get equal shares of K (32 Hadamard blocks over 12 waves: 2 or 3
/// each, 25 % slower than one part). Depends on the shape and the caller's room only, never on T: rows stay bit-identical.
inline int dense_splits(int64_t rows, int64_t K, int64_t max_rows_room) {
    const int64_t nb = K / kHad;
    const bool even = nb >= 96 || (nb >= 12 && nb % 12 == 0);
    return rows < 8192 && even && 3 * rows <= max_rows_room ? 3 : 1;
}

/// Bit windows of the 4 codewords (16 bits each) a lane decodes: group g of a row is codewords {2g, 2g+4, 2g+1, 2g+5},
/// the order of the activations' 16-byte pieces. The first two and the last two each lie in one 32-bit window (they end at
/// most 8 bits apart): h[j] is the word the later one of pair j ends in, sh[j] its distance to that word's end, back[j] the
/// bits from there to the earlier one.
struct Pair1Windows {
    int h[2], sh[2], back[2];
};
__host__ __device__ constexpr Pair1Windows pair1_windows(int n, int row, int g) {
    Pair1Windows w{};
    const int r_lo = row & 7, hi_row = (row >> 3) & 1;
    for (int j = 0; j < 2; ++j) {
        const int at = pair1_step_end(n, 8 * (r_lo * 4 + 2 * g + j) - 1);
        const int first = at + pair1_step_end(n, hi_row ? 5 : 1), second = at + pair1_step_end(n, hi_row ? 7 : 3);
        w.h[j] = (second - 1) >> 5;
        w.sh[j] = ((w.h[j] + 1) << 5) - second;
        w.back[j] = second - first;
    }
    return w;
}
/// Every lane's second window ends one word after its first: three words in a row serve both.
__host__ __device__ constexpr bool pair1_chained(int n) {
    for (int l = 0; l < 32; ++l) {
        const Pair1Windows w = pair1_windows(n, l & 15, l >> 4);
        if (w.h[1] != w.h[0] + 1) return false;
    }
    return true;
}
/// Some lane's second window starts before the band's first word (the band is a ring).
__host__ __device__ constexpr bool pair1_second_wraps(int n) {
    for (int l = 0; l < 32; ++l)
        if (pair1_windows(n, l & 15, l >> 4).h[1] == 0) return true;
    return false;
}

#if defined(BASALT_HIP_GFX11)
using v16h = _Float16 __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));
using v2h = _Float16 __attribute__((ext_vector_type(2)));
struct U32x2A4 { uint32_t x, y; };
static_assert(alignof(U32x2A4) == 4 && sizeof(U32x2A4) == 8);

// Global load at a uniform base plus a lane's 32-bit byte offset. The asm keeps the offset's widening beside the load: moved
// out of a loop, the address no longer matches the scalar base + vector offset form and costs two dependent additions a load.
template<class T>
__device__ __forceinline__ T load_at(const char* base, uint32_t off) {
    asm("" : "+v"(off));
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

// One lane's words of a band-pair tile ([2 bands][N/2] u32): each window's two, in each band.
struct BandPair {
    uint32_t prev[2], x[2], y[2], z[2];   // first window: prev, x; second: y, z (chained: x, y)
};

template<int N>
struct Pair1Lane {
    static constexpr int W = N / 2;
    static constexpr bool kChained = pair1_chained(N), kWraps = pair1_second_wraps(N);
    uint32_t off_prev, off_x, off_y, off_z, sh[2], back[2];

    __device__ __forceinline__ Pair1Lane(int row, int g) {
        const Pair1Windows w = pair1_windows(N, row, g);
        off_x = (uint32_t) w.h[0] * 4u;
        off_prev = (uint32_t) (w.h[0] == 0 ? W - 1 : w.h[0] - 1) * 4u;
        off_z = (uint32_t) w.h[1] * 4u;
        off_y = (uint32_t) (w.h[1] == 0 ? W - 1 : w.h[1] - 1) * 4u;
#pragma unroll
        for (int j = 0; j < 2; ++j) sh[j] = (uint32_t) w.sh[j], back[j] = (uint32_t) w.back[j];
    }

    // Only words of the band: nothing past the end of the matrix is read.
    __device__ __forceinline__ void load(BandPair& t, const char* tile) const {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const char* p = tile + q * W * 4;
            t.prev[q] = load_at<uint32_t>(p, off_prev);
            if constexpr (kChained) {
                const U32x2A4 u = load_at<U32x2A4>(p, off_x);
                t.x[q] = u.x, t.y[q] = u.y;
            } else {
                t.x[q] = load_at<uint32_t>(p, off_x);
                if constexpr (kWraps) {
                    t.y[q] = load_at<uint32_t>(p, off_y);
                    t.z[q] = load_at<uint32_t>(p, off_z);
                } else {
                    const U32x2A4 u = load_at<U32x2A4>(p, off_y);
                    t.y[q] = u.x, t.z[q] = u.y;
                }
            }
        }
    }

    template<bool EXCHANGE>
    __device__ __forceinline__ void decode(const BandPair& t, uint32_t (&mine)[8], uint32_t (&other)[8]) const {
        constexpr Pair1Row r = pair1_row(N);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const uint32_t a = __funnelshift_r(t.x[q], t.prev[q], sh[0]);
            const uint32_t b = kChained ? __funnelshift_r(t.y[q], t.x[q], sh[1]) : __funnelshift_r(t.z[q], t.y[q], sh[1]);
            other[4 * q] = a >> back[0], other[4 * q + 1] = a, other[4 * q + 2] = b >> back[1], other[4 * q + 3] = b;
        }
        pair1_decode8<EXCHANGE>(other, mine, r, pair1_mask1_rot3(r));
    }
};

// The value of lane ^ O inside a wave half (O = 1, 2, 4, 8).
template<int O>
__device__ __forceinline__ float half_xor(float v) {
    constexpr uint32_t lo = O == 1 ? 0x67452301u : O == 2 ? 0x54761032u : O == 4 ? 0x32107654u : 0xfedcba98u;
    constexpr uint32_t hi = O == 1 ? 0xefcdab89u : O == 2 ? 0xdcfe98bau : O == 4 ? 0xba98fedcu : 0x76543210u;
    const uint32_t u = __float_as_uint(v);
    return __uint_as_float(__builtin_amdgcn_permlane16(u, u, lo, hi, false, false));
}
// One butterfly: the upper partner gets other - v, the lower v + other (sgn -1 / +1; exact, one rounding).
__device__ __forceinline__ float butterfly(float v, float other, float sgn) { return fmaf(v, sgn, other); }

// A 128-block's power-of-two scale: |v| * scale <= 64, and its inverse (0 for an all-zero block).
__device__ __forceinline__ float block_inverse(float amax) {
    return amax >= 0x1p-100f ? __uint_as_float((((__float_as_uint(amax) >> 23) & 0xffu) - 5u) << 23) : 0.f;
}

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
    const int pb = (int) blockIdx.x, split = (int) blockIdx.y, tok0 = (int) blockIdx.z * kToks;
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
        {
            const char* w = (const char*) (a.w + ((size_t) pb * (size_t) (a.K / 16) + (size_t) (b0 * 8)) * (size_t) N);
            const char* x = (const char*) a.hi + (size_t) (b0 * 8) * (size_t) a.T * 32u;
            const char* inv = (const char*) (a.inv + (size_t) b0 * (size_t) a.T);
            const int x_step = a.T * 32;
            int left = (b1 - b0) * 8 - 1;
            BandPair wt[PF];
            v16h xt[PF][G];
            auto load = [&](int p) {   // past the wave's last tile: that one again
                pl.load(wt[p], w);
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
                    const BandPair cur = wt[p];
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
                        sum0[g][j] = fmaf(blk0[g][j], s[g], sum0[g][j]);
                        sum1[g][j] = fmaf(blk1[g][j], s[g], sum1[g][j]);
                    }
            }
        }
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
        out[(size_t) (tok0 + c) * (size_t) a.rows + 32 * pb + o] = v * 4096.0f;   // the decoder's factor, exact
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

// A token a block: every value of the row stays in registers from the norm to the scaled fp16, so memory sees one read and
// one write. 8 groups of 128 threads, a Hadamard block each at a time; token-local.
template<bool NORM>
__global__ void __launch_bounds__(kInputThreads) stq_prompt_input_g11_kernel(PromptInputArgs a) {
#if defined(BASALT_HIP_GFX11)
    __shared__ float sm[kInputThreads];
    __shared__ float part[kInputThreads / 32];
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5, i = tid & 127;
    const int t = (int) blockIdx.x, m = (int) blockIdx.y, nb = a.K / kHad, live = (nb - (tid >> 7) + 7) >> 3;
    const size_t row = (size_t) t * (size_t) a.K;
    float v[kInputHeld];
#pragma unroll
    for (int j = 0; j < kInputHeld; ++j) {
        const size_t at = row + (size_t) (tid + j * kInputThreads);
        if (j >= live) v[j] = 0.f;
        else if (a.x_bf16) v[j] = __uint_as_float((uint32_t) ((const uint16_t*) a.x)[at] << 16);
        else v[j] = ((const float*) a.x)[at];
    }
    float scale = 1.f;
    if constexpr (NORM) {
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < kInputHeld; ++j) ss += v[j] * v[j];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) part[warp] = ss;
        lds_barrier();
        ss = 0.f;
#pragma unroll
        for (int w = 0; w < kInputThreads / 32; ++w) ss += part[w];
        lds_barrier();
        scale = 1.0f / sqrtf(ss / (float) a.K + a.eps);
    }
    const uint16_t* suh = m == 0 ? a.suh0 : a.suh1;
    const float s1 = i & 1 ? -1.f : 1.f, s2 = i & 2 ? -1.f : 1.f, s4 = i & 4 ? -1.f : 1.f, s8 = i & 8 ? -1.f : 1.f;
    const float s16 = i & 16 ? -1.f : 1.f, s32 = i & 32 ? -1.f : 1.f, s64 = i & 64 ? -1.f : 1.f;
    float top = 0.f;
#pragma unroll
    for (int j = 0; j < kInputHeld; ++j) {
        if (j >= live) continue;
        const int at = tid + j * kInputThreads;
        float u = v[j];
        if constexpr (NORM) u = u * scale * a.norm_w[at];
        u *= __half2float(reinterpret_cast<const __half*>(suh)[at]);
        u = butterfly(u, half_xor<1>(u), s1);
        u = butterfly(u, half_xor<2>(u), s2);
        u = butterfly(u, half_xor<4>(u), s4);
        u = butterfly(u, half_xor<8>(u), s8);
        u = butterfly(u, __shfl_xor_sync(0xffffffffu, u, 16), s16);
        v[j] = u;
    }
#pragma unroll
    for (int j = 0; j < kInputHeld; ++j) {   // strides 32 and 64 from one exchange
        sm[tid] = v[j];
        lds_barrier();
        const float mine = butterfly(v[j], sm[tid ^ 32], s32), other = butterfly(sm[tid ^ 64], sm[tid ^ 96], s32);
        v[j] = butterfly(mine, other, s64) * 0.08838834764831845f;
        lds_barrier();
        top = fmaxf(top, fabsf(v[j]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    if (lane == 0) part[warp] = top;
    lds_barrier();
    top = 0.f;
#pragma unroll
    for (int w = 0; w < kInputThreads / 32; ++w) top = fmaxf(top, part[w]);
    const float inv = block_inverse(top), s = inv > 0.f ? 1.f / inv : 0.f;
    __half* out = a.hi + ((size_t) m * (size_t) a.M + (size_t) t) * (size_t) a.K;
    const int at = (i & ~15) + ((i & 7) >> 1) * 4 + (i & 1) + ((i >> 3) & 1) * 2 - i;   // order of the matrix unit's operand
#pragma unroll
    for (int j = 0; j < kInputHeld; ++j)
        if (j < live) out[tid + j * kInputThreads + at] = __float2half_rn(v[j] * s);
    if (tid == 0) a.inv[(size_t) m * (size_t) nb * (size_t) a.M + (size_t) t] = inv;
#else
    (void) a;
#endif
}

/// Whether launch_prompt_input takes rows of K values.
inline bool prompt_input_fits(int64_t K) { return K % kHad == 0 && K <= (int64_t) kInputHeld * kInputThreads; }

inline void launch_prompt_input(const PromptInputArgs& a, cudaStream_t st) {
    const dim3 grid((unsigned) a.M, a.suh1 ? 2u : 1u);
    if (a.norm_w) stq_prompt_input_g11_kernel<true><<<grid, dim3(kInputThreads), 0, st>>>(a);
    else stq_prompt_input_g11_kernel<false><<<grid, dim3(kInputThreads), 0, st>>>(a);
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

    BandPair wt_raw[kPairs];
    uint4 x_raw[4];
    auto load = [&](int s) {
#pragma unroll
        for (int j = 0; j < kPairs; ++j) {
            const char* p = wave_uniform(w_base + ((size_t) w_pair[j] * (size_t) kt_n + (size_t) (s * KS + w_kt[j])) * (size_t) (N * 4));
            pl.load(wt_raw[j], p);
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

    const float* tok_max = a.inv + (size_t) m * (size_t) (a.K / kHad) * (size_t) a.M;
    const size_t r_out = (size_t) (block_r * kRows + wr * 32 + l16);   // and the row 16 further
    float* out = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y;
    const uint16_t* svh = m == 0 ? a.svh0 : a.svh1;
    if (svh == nullptr) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int t = t0 + wt * 64 + i * 16 + 2 * q + half;
                if (t < a.M) {
                    const float mx = tok_max[t];
                    out[(size_t) t * (size_t) a.ld_y + r_out] = (acc[i][0][q] * 4096.0f) * mx;
                    out[(size_t) t * (size_t) a.ld_y + r_out + 16] = (acc[i][1][q] * 4096.0f) * mx;
                }
            }
        return;
    }
    // The block holds whole Hadamard blocks of 128 rows: strides 1..8 between lanes, 16 between a lane's two rows, 32 and 64
    // between waves through the shared memory the activations no longer need, 16 tokens a wave at a time.
    float4(*ex)[NR][4][32] = reinterpret_cast<float4(*)[NR][4][32]>(&sx[0][0][0][0]);   // [NT][NR][4][32]
    const float s1 = l16 & 1 ? -1.f : 1.f, s2 = l16 & 2 ? -1.f : 1.f, s4 = l16 & 4 ? -1.f : 1.f, s8 = l16 & 8 ? -1.f : 1.f;
    const float s32 = wr & 1 ? -1.f : 1.f, s64 = wr & 2 ? -1.f : 1.f;
    const auto columns = [&](float (&v)[2][8]) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float u = v[j][q];
                u = butterfly(u, half_xor<1>(u), s1);
                u = butterfly(u, half_xor<2>(u), s2);
                u = butterfly(u, half_xor<4>(u), s4);
                v[j][q] = butterfly(u, half_xor<8>(u), s8);
            }
            const float lo = v[0][q], hi = v[1][q];
            v[0][q] = lo + hi, v[1][q] = lo - hi;
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float* p = &v[c >> 1][(c & 1) * 4];
            ex[wt][wr][c][lane] = make_float4(p[0], p[1], p[2], p[3]);
        }
        lds_barrier();
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            __builtin_amdgcn_sched_barrier(0);   // few registers at a time: from 193 on a WGP holds one block, not two
            const float4 x1 = ex[wt][wr ^ 1][c][lane], x2 = ex[wt][wr ^ 2][c][lane], x3 = ex[wt][wr ^ 3][c][lane];
            const float o1[4] = {x1.x, x1.y, x1.z, x1.w}, o2[4] = {x2.x, x2.y, x2.z, x2.w}, o3[4] = {x3.x, x3.y, x3.z, x3.w};
            float* p = &v[c >> 1][(c & 1) * 4];
#pragma unroll
            for (int e = 0; e < 4; ++e)
                p[e] = butterfly(butterfly(p[e], o1[e], s32), butterfly(o2[e], o3[e], s32), s64) * 0.08838834764831845f;
        }
        lds_barrier();
    };
    const size_t r_mat = (size_t) a.row0 + r_out;
    const float sv[2] = {__half2float(reinterpret_cast<const __half*>(svh)[r_mat]),
                         __half2float(reinterpret_cast<const __half*>(svh)[r_mat + 16])};
    float ns[2] = {0.f, 0.f};
    if (a.next_suh) {
        ns[0] = __half2float(reinterpret_cast<const __half*>(a.next_suh)[r_mat]);
        ns[1] = __half2float(reinterpret_cast<const __half*>(a.next_suh)[r_mat + 16]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int tb = t0 + wt * 64 + i * 16 + half;
        float v[2][8];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            __builtin_amdgcn_sched_barrier(0);
            const float mx = tok_max[min(tb + 2 * q, a.M - 1)];
#pragma unroll
            for (int j = 0; j < 2; ++j) v[j][q] = (acc[i][j][q] * 4096.0f) * mx;
        }
        columns(v);
        if (a.gate == nullptr) {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                __builtin_amdgcn_sched_barrier(0);
                const int t = tb + 2 * q;
                if (t >= a.M) continue;
#pragma unroll
                for (int j = 0; j < 2; ++j) out[(size_t) t * (size_t) a.ld_y + r_out + (size_t) (16 * j)] = v[j][q] * sv[j];
            }
            continue;
        }
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            __builtin_amdgcn_sched_barrier(0);
            const size_t t = (size_t) min(tb + 2 * q, a.M - 1);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float g = a.gate[t * (size_t) a.ld_y + r_out + (size_t) (16 * j)];
                const float h = (g / (1.0f + expf(-g))) * (v[j][q] * sv[j]);
                if (tb + 2 * q < a.M) {
                    const size_t at = t * (size_t) a.rows + r_mat + (size_t) (16 * j);
                    if (a.glu_f32) a.glu_f32[at] = h;
                    if (a.glu_bf16) a.glu_bf16[at] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
                }
                v[j][q] = h * ns[j];
            }
        }
        if (a.next_suh == nullptr) continue;
        columns(v);
        // each token's largest value over its 128 rows, then fp16 on its scale
        float top[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            float mx = fmaxf(fabsf(v[0][q]), fabsf(v[1][q]));
            mx = fmaxf(mx, half_xor<1>(mx));
            mx = fmaxf(mx, half_xor<2>(mx));
            mx = fmaxf(mx, half_xor<4>(mx));
            top[q] = fmaxf(mx, half_xor<8>(mx));
        }
        ex[wt][wr][0][lane] = make_float4(top[0], top[1], top[2], top[3]);
        ex[wt][wr][1][lane] = make_float4(top[4], top[5], top[6], top[7]);
        lds_barrier();
#pragma unroll
        for (int w = 1; w < NR; ++w) {
            const float4 x = ex[wt][wr ^ w][0][lane], y = ex[wt][wr ^ w][1][lane];
            const float o[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
#pragma unroll
            for (int q = 0; q < 8; ++q) top[q] = fmaxf(top[q], o[q]);
        }
        lds_barrier();
        const size_t at0 = (r_mat & ~(size_t) 15) + (size_t) (((l16 & 7) >> 1) * 4 + (l16 & 1) + (l16 >> 3) * 2);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            __builtin_amdgcn_sched_barrier(0);
            const int t = tb + 2 * q;
            if (t >= a.M) continue;
            const float inv = block_inverse(top[q]), s = inv > 0.f ? 1.f / inv : 0.f;
#pragma unroll
            for (int j = 0; j < 2; ++j) a.next_hi[(size_t) t * (size_t) a.rows + at0 + (size_t) (16 * j)] = __float2half_rn(v[j][q] * s);
            if (wr == 0 && l16 == 0) a.next_inv[(r_mat >> 7) * (size_t) a.M + (size_t) t] = inv;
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
        // 256 tokens a block cost less a token, 128 fill the card better where the blocks are few.
        const bool wide = a.M > (a.strip_rows < 8192 ? 1024 : 256);
        if (wide) stq_prompt_g11_kernel<N, 4><<<grid(256), dim3(512), 0, st>>>(a);
        else stq_prompt_g11_kernel<N, 2><<<grid(128), dim3(256), 0, st>>>(a);
    });
}

}  // namespace basalt::kernels::stq_g11

#endif  // BASALT_BACKEND_HIP
