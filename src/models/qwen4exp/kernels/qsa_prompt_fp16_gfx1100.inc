// Included once per Qwen4 width by qsa_prompt_attn_body.inc.
// Four waves staging both K and V require 64 KiB for the tiles alone, leaving
// no LDS for the queries or merge on gfx1100. One wave owns a (query, KV head)
// here. K goes straight to WMMA and only V needs an 8 KiB tile for the transpose.

// Redirect missing rows once, outside the unrolled loop. Branching on every
// K and V load forces the compiler to spill the accumulators on gfx1100.
__device__ __align__(16) uint16_t fp16_zero_row[HD] = {};

template <bool GATE>
__global__ void __launch_bounds__(32) prompt_fp16_gfx1100_kernel(const float* __restrict__ q, QsaAttnPools p,
        const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int cap, int kv_heads, int page_size,
        float* __restrict__ attn, const float* __restrict__ qf, uint16_t* __restrict__ o16) {
#if defined(__gfx1100__)
    static_assert(HD == 256 && G <= 16);
    using half16 = _Float16 __attribute__((ext_vector_type(16)));
    using float8 = float __attribute__((ext_vector_type(8)));
    alignas(16) __shared__ uint16_t vs[16][256];
    const int lane = threadIdx.x, h = lane & 15, half = lane >> 4;
    const int qi = blockIdx.x, kvh = blockIdx.y;
    // Each half-wave covers the same G heads. Padding lanes participate in
    // the shuffles and WMMA, but never access a head outside the group.
    const size_t head = ((size_t) qi * kv_heads + kvh) * G + min(h, G - 1);
    const float* qr = q + head * HD;
    float mxq = 0;
#pragma unroll 4
    for (int i = 0; i < HD; i += 8) {
        const float4 x = *reinterpret_cast<const float4*>(qr + i + 4 * half);
        mxq = fmaxf(mxq, fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
    }
#pragma unroll
    for (int k = 16; k > 0; k >>= 1) mxq = fmaxf(mxq, __shfl_xor_sync(0xffffffffu, mxq, k));
    int qe = 0;
    if (mxq > 0.0f) frexpf(mxq, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), scale = ldexpf(1.4426950408889634f / 16, qe - 14);
    // Scale Q into the FP16 range as in prompt_attn_warp_kernel. Keep one
    // half of each 16-wide query fragment per lane and swap halves at use.
    uint4 qh[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const float4* src = reinterpret_cast<const float4*>(qr + k * 16 + half * 8);
        const float4 x = src[0], y = src[1];
        auto pair = [&](float a, float b) {
            return __builtin_bit_cast(unsigned, __floats2half2_rn(a * qup, b * qup));
        };
        qh[k] = make_uint4(pair(x.x, x.y), pair(x.z, x.w), pair(y.x, y.y), pair(y.z, y.w));
        __builtin_amdgcn_sched_barrier(0);
    }
    float8 out[16] = {};
    float mx = -INFINITY, sum = 0;
    const int count = steps[(size_t) qi * kStepCount + kStepWidth];
    ids += (size_t) qi * cap;
    for (int base = 0; base < count; base += 16) {
        // Duplicate the final valid row for an incomplete tile. Its extra
        // scores are masked before the online softmax.
        const int cell = ids[min(base + h, count - 1)];
        const int page = cell >= 0 ? p.page_table[cell / page_size] : -1;
        const size_t row = page >= 0 ? ((size_t) page * kv_heads + kvh) * page_size + cell % page_size : 0;
        const uint16_t* key = page >= 0 ? p.k_pool + row * HD : fp16_zero_row;
        const uint16_t* val = page >= 0 ? p.v_pool + row * HD : fp16_zero_row;
        float8 score = {};
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int d = k * 16 + half * 8;
            const uint4 vk = *reinterpret_cast<const uint4*>(val + d);
            *reinterpret_cast<uint4*>(&vs[h][d ^ ((h & 7) << 3)]) = vk;
            const uint4 a = qh[k];
            const uint4 b = make_uint4(__shfl_xor_sync(0xffffffffu, a.x, 16), __shfl_xor_sync(0xffffffffu, a.y, 16),
                                       __shfl_xor_sync(0xffffffffu, a.z, 16), __shfl_xor_sync(0xffffffffu, a.w, 16));
            const uint4 pair[] = {half ? b : a, half ? a : b};
            half16 qf16;
            __builtin_memcpy(&qf16, pair, 32);
            half16 kf;
            __builtin_memcpy(&kf, key + k * 16, sizeof(kf));
            score = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf16, score);
            __builtin_amdgcn_sched_barrier(0);
        }
        // A lane holds the even or odd keys of its head. Exchange the
        // maximum and interleave the two halves of P for the V^T P product.
        float m = mx;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (base + 2 * i + half >= count) score[i] = -INFINITY;
            m = fmaxf(m, score[i]);
        }
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
        const float sm = m * scale, alpha = ex2(__fmaf_rn(mx, scale, -sm));
        mx = m;
        float tsum = 0;
        uint16_t pr[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = ex2(__fmaf_rn(score[i], scale, -sm));
            pr[i] = __half_as_ushort(__float2half_rn(v));
            tsum += v;
        }
        sum = __fmaf_rn(sum, alpha, tsum);
        unsigned pp[4], p16[8];
        __builtin_memcpy(pp, pr, 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned a = pp[j], b = __shfl_xor_sync(0xffffffffu, a, 16);
            const unsigned ev = half ? b : a, od = half ? a : b;
            p16[2 * j] = (ev & 0xffffu) | (od << 16);
            p16[2 * j + 1] = (ev >> 16) | (od & 0xffff0000u);
        }
        half16 pf;
        __builtin_memcpy(&pf, p16, 32);
        __syncwarp();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            uint16_t v[16];
#pragma unroll
            for (int r = 0; r < 16; ++r) v[r] = vs[r][(k * 16 + h) ^ ((r & 7) << 3)];
            half16 vf;
            __builtin_memcpy(&vf, v, 32);
            out[k] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, pf, out[k] * alpha);
            __builtin_amdgcn_sched_barrier(0);
        }
        __syncwarp();
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 16);
    const float inv = sum > 0 ? 1.0f / sum : 0;
    if (h < G) {
#pragma unroll
        for (int k = 0; k < 16; ++k)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = k * 16 + i * 2 + half;
                const float x = out[k][i] * inv;
                if constexpr (GATE) o16[head * HD + d] = gate_out(x, qf[(2 * head + 1) * HD + d]);
                else attn[head * HD + d] = x;
            }
    }
#endif
}
