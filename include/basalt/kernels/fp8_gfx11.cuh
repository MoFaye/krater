#pragma once

#include "basalt/gpu/runtime.hpp"
#if !defined(BASALT_BACKEND_HIP)
#include <cuda_fp8.h>
#endif
#include <cstdint>

namespace basalt::kernels::gfx11 {

__device__ __forceinline__ uint16_t pack_e4m3(float2 x) {
#if defined(BASALT_HIP_GFX11)
    // RDNA 3 emulates packed FP8 in software. Reuse the scalar RNE path for each byte while
    // preserving HIP's handling of non-finites and extreme underflow.
    const auto common = [](float v) {
        const uint32_t a = __builtin_bit_cast(uint32_t, v) & 0x7fffffffu;
        return a == 0 || (a >= 0x2f800000u && a < 0x7f800000u);  // zero or finite |v| >= 2^-32
    };
    if (common(x.x) && common(x.y)) {
        const uint16_t lo = __nv_cvt_float_to_fp8(x.x, __NV_SATFINITE, __NV_E4M3);
        const uint16_t hi = __nv_cvt_float_to_fp8(x.y, __NV_SATFINITE, __NV_E4M3);
        return static_cast<__nv_fp8x2_storage_t>(lo | (hi << 8));
    }
#endif
    return __nv_cvt_float2_to_fp8x2(x, __NV_SATFINITE, __NV_E4M3);
}

#if defined(BASALT_HIP_GFX11)
// p holds E4M3 codes in the high byte of each halfword. Move the magnitude
// down one bit to form FP16 with an exponent bias eight larger. Scaling by
// 256 is exact for subnormals too. Only magnitude 0x7f carries into bit 15
// on addition of 0x0100. Change its 480 (0x5f80) to a signed NaN (0x7e00).
__device__ __forceinline__ uint32_t unpack_pair(uint32_t p) {
    using F16x2 = _Float16 __attribute__((ext_vector_type(2)));
    const uint32_t raw = (p & 0x80008000u) | ((p >> 1) & 0x3f803f80u);
    const F16x2 scaled = __builtin_bit_cast(F16x2, raw) * (_Float16) 256.0f;
    const uint32_t nan_bits = (((p & 0x7f007f00u) + 0x01000100u) >> 15) & 0x00010001u;
    return __builtin_bit_cast(uint32_t, scaled) ^ (nan_bits * 0x2180u);
}

// Expand 16 contiguous E4M3 bytes into two aligned 8-halfword LDS/memory stores in the same order.
__device__ __forceinline__ void unpack_e4m3(uint4 v, uint16_t* dst0, uint16_t* dst1) {
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
    uint32_t out[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i] = unpack_pair(__builtin_amdgcn_perm(0u, words[i], 0x010c000cu));
        out[2 * i + 1] = unpack_pair(__builtin_amdgcn_perm(0u, words[i], 0x030c020cu));
    }
    *reinterpret_cast<uint4*>(dst0) = make_uint4(out[0], out[1], out[2], out[3]);
    *reinterpret_cast<uint4*>(dst1) = make_uint4(out[4], out[5], out[6], out[7]);
}

__device__ __forceinline__ void unpack_e4m3(uint4 v, uint16_t* dst) {
    unpack_e4m3(v, dst, dst + 8);
}
#endif

}  // namespace basalt::kernels::gfx11
