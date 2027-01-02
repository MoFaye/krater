// src/kernels/cuda/q8_draft_gfx11.cuh - gfx11, T <= 8: the drafter's Q8 projections on the int8 matrix instruction, for
// q8_mma.cu.  The weights keep the Q8 planes' form but share one scale a row (dq_row_scales, done once in place, so every
// other kernel still reads them); the activations become int8 with a scale per 32 (dq_quant_kernel).  A block takes 16 rows, each
// of its eight waves an eighth of every 1024 columns; weights go straight from global memory to the instruction's registers.
// Ported from Krater (https://github.com/syntstar/krater).
constexpr int kDqRows = 16;

__global__ void __launch_bounds__(256) dq_row_scale_kernel(int8_t* codes, uint16_t* scales, int k) {   // a block a row
    __shared__ float part[8];
    const int tid = threadIdx.x, r = (int) blockIdx.x;
    int8_t* const c = codes + (size_t) r * k;
    uint16_t* const s = scales + (size_t) r * (k / 32);
    float m = 0.0f;
    for (int i = tid; i < k; i += 256) m = fmaxf(m, fabsf((float) c[i] * __half2float(__ushort_as_half(s[i >> 5]))));
    m = __reduce_max_sync(0xffffffffu, m);
    if ((tid & 31) == 0) part[tid >> 5] = m;
    __syncthreads();
    m = 0.0f;
    for (int i = 0; i < 8; ++i) m = fmaxf(m, part[i]);
    __syncthreads();
    // the scale rounded up a little: the largest value stays within 127 steps of the FP16 that is stored
    const uint16_t h = __half_as_ushort(__float2half_rn(m / 126.9f));
    const float inv = __half2float(__ushort_as_half(h)) > 0.0f ? 1.0f / __half2float(__ushort_as_half(h)) : 0.0f;
    for (int i = tid; i < k; i += 256) {
        const int q = __float2int_rn((float) c[i] * __half2float(__ushort_as_half(s[i >> 5])) * inv);
        c[i] = (int8_t) (q < -127 ? -127 : q > 127 ? 127 : q);
    }
    __syncthreads();   // every code is read with its old scale before a scale is written
    for (int i = tid; i < k / 32; i += 256) s[i] = h;
}

// BF16 [t][k] to int8 [t][k] and an FP16 scale per 32 behind them [t][k / 32]
__global__ void __launch_bounds__(256) dq_quant_kernel(const uint16_t* __restrict__ x, int8_t* __restrict__ q, int n) {
    const int i = (int) (blockIdx.x * 256 + threadIdx.x);
    if (i >= n) return;   // n is a multiple of 256
    const float v = __uint_as_float((uint32_t) x[i] << 16);
    const float m = __reduce_max_sync(0xffffffffu, fabsf(v));
    const uint16_t h = __half_as_ushort(__float2half_rn(m / 126.9f));
    const float d = __half2float(__ushort_as_half(h));
    int c = d > 0.0f ? __float2int_rn(v / d) : 0;
    c = c < -127 ? -127 : c > 127 ? 127 : c;
    q[i] = (int8_t) c;
    if ((i & 31) == 0) reinterpret_cast<uint16_t*>(q + n)[i >> 5] = h;
}

// W waves a block, each 128 columns of every W * 128: sixteen for the wide matrices, whose blocks are few
template <int T, int K, int W>
__global__ void __launch_bounds__(W * 32) dq_kernel(const int8_t* __restrict__ x, Segs segs, int t_cnt) {
#if defined(BASALT_HIP_GFX11)
    using v4i32 = int __attribute__((ext_vector_type(4)));
    using v8i32 = int __attribute__((ext_vector_type(8)));
    using v4u16 = uint16_t __attribute__((ext_vector_type(4)));
    using gv4 = const __attribute__((address_space(1))) v4i32;
    using gh4 = const __attribute__((address_space(1))) v4u16;
    using gh = const __attribute__((address_space(1))) uint16_t;
    constexpr int S = K / (W * 128), ST = W * 8;   // steps, and a step in 16-byte words
    __shared__ float part[W][T][16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, l = lane & 15, half = lane >> 4;
    int si = 0, g = (int) blockIdx.x * kDqRows;
    while (g >= segs.s[si].rows) g -= segs.s[si++].rows;
    const uint8_t *codes = segs.s[si].codes, *scales = segs.s[si].scales;
    float* const y = segs.s[si].y;
    const int64_t ld = segs.s[si].ld_y;
    gv4* const w = (gv4*) (uintptr_t) (codes + (size_t) (g + l) * K + warp * 128);
    gv4* const xc = (gv4*) (uintptr_t) (x + (size_t) l * K + warp * 128);
    gh4* const xs = (gh4*) (uintptr_t) (x + (size_t) t_cnt * K) + ((size_t) l * K + warp * 128) / 128;
    v4i32 a[2][8];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) a[i][j] = __builtin_nontemporal_load(w + i * ST + j);
    float acc[8] = {};
#pragma unroll 1
    for (int i2 = 0; i2 < S; i2 += 2)
#pragma unroll
        for (int ii = 0; ii < 2; ++ii) {
            const int i = i2 + ii;
            if (i >= S) break;
            v4i32 b[8] = {};
            float s[4] = {};
            if (l < T && l < t_cnt) {
                const v4u16 h = xs[i * W];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint16_t hc = h[c];
                    s[c] = (float) __builtin_bit_cast(_Float16, hc);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) b[j] = xc[i * ST + j];
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                v8i32 d = {0, 0, 0, 0, 0, 0, 0, 0};
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a[ii][2 * c], true, b[2 * c], d, false);
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a[ii][2 * c + 1], true, b[2 * c + 1], d, false);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] = fmaf(s[c], (float) d[e], acc[e]);
            }
            if (i + 2 < S)
#pragma unroll
                for (int j = 0; j < 8; ++j) a[ii][j] = __builtin_nontemporal_load(w + (i + 2) * ST + j);
        }
    asm volatile("" : : "v"(acc[0]));   // the matrix instruction stays in front of the branch, whose lanes alone would feed it wrong inputs
    if (l < T)
#pragma unroll
        for (int e = 0; e < 8; ++e) part[warp][l][half + 2 * e] = acc[e];
    __syncthreads();
    if (tid < T * 16 && (tid >> 4) < t_cnt) {
        const int t = tid >> 4, r = tid & 15;
        float v = 0.0f;
#pragma unroll
        for (int i = 0; i < W; ++i) v += part[i][t][r];
        const uint16_t h = *((gh*) (uintptr_t) scales + (size_t) (g + r) * (K / 32));
        y[(int64_t) t * ld + g + r] = v * (float) __builtin_bit_cast(_Float16, h);
    }
#endif
}

template <int T>
void launch_dq(const int8_t* x, const Segs& segs, int k, int t, cudaStream_t s) {
    int total = 0;
    for (int i = 0; i < segs.n; ++i) total += segs.s[i].rows;
    const unsigned blocks = (unsigned) (total / kDqRows);
    if (k == 2048) dq_kernel<T, 2048, 8><<<blocks, 256, 0, s>>>(x, segs, t);
    else dq_kernel<T, 6144, 16><<<blocks, 512, 0, s>>>(x, segs, t);
}
