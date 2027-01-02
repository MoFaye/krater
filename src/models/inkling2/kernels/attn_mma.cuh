#pragma once

#include <cuda_runtime.h>
#if defined(__HIPCC__)
#include "basalt/gpu/hip_mma.cuh"
#endif

namespace basalt::models::inkling2::attn_mma {

#if defined(__HIPCC__)
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, const void* p) {
    basalt::gpu::ldmatrix_x2(r0, r1, p);
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    basalt::gpu::ldmatrix_x4(r0, r1, r2, r3, p);
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    basalt::gpu::ldmatrix_x4_trans(r0, r1, r2, r3, p);
}
__device__ __forceinline__ void mma16816(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    basalt::gpu::mma_m16n8k16_f32_f16(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b0, b1);
}
__device__ __forceinline__ void mma161616(float (&c0)[4], float (&c1)[4], unsigned a0, unsigned a1, unsigned a2,
                                          unsigned a3, unsigned b0_0, unsigned b1_0, unsigned b0_1, unsigned b1_1) {
    basalt::gpu::mma_m16n16k16_f32_f16(c0[0], c0[1], c0[2], c0[3], c1[0], c1[1], c1[2], c1[3], a0, a1, a2, a3,
                                        b0_0, b1_0, b0_1, b1_1);
}
#else
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma161616(float (&c0)[4], float (&c1)[4], unsigned a0, unsigned a1, unsigned a2,
                                          unsigned a3, unsigned b0_0, unsigned b1_0, unsigned b0_1, unsigned b1_1) {
    mma16816(c0, a0, a1, a2, a3, b0_0, b1_0);
    mma16816(c1, a0, a1, a2, a3, b0_1, b1_1);
}
#endif
}  // namespace basalt::models::inkling2::attn_mma
