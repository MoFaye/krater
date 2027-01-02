// draft_mix (the block drafter's closing convolution, norm, kernel projection and opening convolution in one launch) against
// the launches it replaces and a double-precision CPU reference, at every width.  Synthetic weights, no model.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/draft_mix.hpp"
#include "basalt/kernels/q8_mma.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/kernels/window_segs.hpp"

#include <basalt/gpu/runtime.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;
namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "GPU error in %s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template <typename T> T* up(const std::vector<T>& v) {
    T* p = dalloc<T>(v.size());
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "up");
    return p;
}
template <typename T> std::vector<T> down(const T* p, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return v;
}
float bf(uint16_t h) { const uint32_t u = (uint32_t) h << 16; float f; std::memcpy(&f, &u, 4); return f; }
uint16_t to_bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t) (u >> 16); }
int g_bad = 0;
template <typename A, typename B> void near(const char* what, int T, const std::vector<A>& a, const std::vector<B>& ref, double tol) {
    double d = 0, m = 0, d2 = 0, m2 = 0;
    bool finite = true;
    for (size_t i = 0; i < a.size(); ++i) {
        finite = finite && std::isfinite((double) a[i]);
        const double e = (double) a[i] - (double) ref[i];
        d = std::max(d, std::fabs(e)); m = std::max(m, std::fabs((double) ref[i]));
        d2 += e * e; m2 += (double) ref[i] * ref[i];
    }
    const double rms = std::sqrt(d2 / std::max(m2, 1e-300));
    const bool ok = finite && rms <= tol;
    if (!ok) ++g_bad;
    std::printf("T %d %-26s max abs %.3g of %.3g, rms rel %.3g (limit %.3g)%s\n", T, what, d, m, rms, tol, ok ? "" : "  FAIL");
}
template <typename A> void same(const char* what, int T, const A* a, const A* b, size_t n) {
    size_t x = 0;
    for (size_t i = 0; i < n; ++i) x += std::memcmp(a + i, b + i, sizeof(A)) != 0;
    if (x) ++g_bad;
    std::printf("T %d %-26s %zu of %zu differ%s\n", T, what, x, n, x ? "  FAIL" : "");
}
template <typename F> double us(F f) {
    ck(cudaDeviceSynchronize(), "sync");
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 400; ++i) f();
    ck(cudaDeviceSynchronize(), "sync");
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 400;
}
}  // namespace

int main() {
    namespace mix = k::draft_mix;
    constexpr int N = mix::kIn, G = mix::kGroups, R = mix::kRows, TM = 8;
    if (!mix::takes(N, N / G, TM)) { std::printf("draft_mix_parity: not a gfx11 card, skipped\n"); return 77; }
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto gauss = [&](size_t n, float s, float mean = 0.0f) { std::vector<float> v(n); for (float& x : v) x = mean + s * nd(rng); return v; };
    const auto x = gauss((size_t) TM * N, 3.0f), y = gauss((size_t) TM * N, 1.0f), yd = gauss((size_t) TM * R, 0.1f);
    const auto norm = gauss(N, 0.1f, 0.6f), base0 = gauss(4 * N, 0.2f, 0.5f), base1 = gauss(4 * N, 0.2f, 0.5f);
    // Q8 planes: the codes, then an FP16 scale per 32 (2^-9 .. 2^-7, exact)
    std::vector<uint8_t> w((size_t) R * N + (size_t) R * N / 32 * 2);
    std::vector<double> wd((size_t) R * N);
    for (size_t g = 0; g < (size_t) R * N / 32; ++g) {
        const int e = 9 - (int) (rng() % 3);
        const uint16_t h = (uint16_t) ((15 - e) << 10);
        std::memcpy(&w[(size_t) R * N + 2 * g], &h, 2);
        for (int i = 0; i < 32; ++i) {
            const int c = (int) (rng() % 255) - 127;
            w[g * 32 + i] = (uint8_t) (int8_t) c;
            wd[g * 32 + i] = std::ldexp((double) c, -e);
        }
    }
    float *dx = up(x), *dy = up(y), *dyd = up(yd), *dn = up(norm), *b0 = up(base0), *b1 = up(base1);
    uint8_t *dw = up(w), *mw = dalloc<uint8_t>(mix::kWeightBytes);
    mix::weights(dw, dw + (size_t) R * N, mw, nullptr);
    float *xo = dalloc<float>(TM * N), *dyn = dalloc<float>(TM * R), *rx = dalloc<float>(TM * N), *rdyn = dalloc<float>(TM * R), *xn = dalloc<float>(TM * N);
    uint16_t *act = dalloc<uint16_t>(TM * N), *ract = dalloc<uint16_t>(TM * N), *nact = dalloc<uint16_t>(TM * N);
    constexpr float eps = 1e-6f;
    std::vector<uint16_t> wide_act[2];
    std::vector<float> wide_dyn[2];
    for (int close = 0; close < 2; ++close)
        for (int T = TM; T >= 1; --T) {
            k::WindowSegs segs;
            segs.n = 1;
            segs.row0[1] = T;
            auto fused = [&] {
                mix::Args a;
                a.x = dx; a.norm = dn; a.eps = eps; a.w = mw; a.base = b0; a.dyn = dyn; a.act = act;
                if (close) { a.y = dy; a.y_dyn = dyd; a.y_base = b1 + 2 * N; a.x_out = xo; }
                mix::run(a, T, nullptr);
            };
            auto chain = [&](float* r) {
                if (close) k::dyn_conv2_add(dy, dyd + 2 * G, R, b1 + 2 * N, r, T, N, N / G, nullptr, &segs);
                k::wgemm::norm_pack(r, dn, eps, N, T, nact, xn, nullptr);
                const k::q8mma::Seg sg{dw, dw + (size_t) R * N, R, rdyn, R};
                k::q8mma::run(k::q8mma::Table::Split, &sg, 1, N, nact, T, nullptr);
                k::dyn_conv2_bf16(xn, rdyn, R, b0, ract, T, N, N / G, nullptr, &segs);
            };
            fused();
            ck(cudaMemcpy(rx, dx, (size_t) TM * N * 4, cudaMemcpyDeviceToDevice), "copy");
            chain(rx);
            // the reference in double precision
            std::vector<double> cx((size_t) T * N), cn((size_t) T * N), cd((size_t) T * R), ca((size_t) T * N);
            for (int t = 0; t < T; ++t) {
                double ss = 0;
                for (int c = 0; c < N; ++c) {
                    const int g = c / (N / G);
                    double v = x[(size_t) t * N + c];
                    if (close) {
                        v += ((double) base1[2 * N + c] + yd[(size_t) t * R + 2 * G + g]) * y[(size_t) t * N + c];
                        if (t > 0) v += ((double) base1[3 * N + c] + yd[(size_t) t * R + 3 * G + g]) * y[(size_t) (t - 1) * N + c];
                    }
                    cx[(size_t) t * N + c] = v;
                    ss += v * v;
                }
                for (int c = 0; c < N; ++c) cn[(size_t) t * N + c] = cx[(size_t) t * N + c] / std::sqrt(ss / N + eps) * norm[c];
                for (int r = 0; r < R; ++r) {
                    double s = 0;
                    for (int c = 0; c < N; ++c) s += wd[(size_t) r * N + c] * cn[(size_t) t * N + c];
                    cd[(size_t) t * R + r] = s;
                }
                for (int c = 0; c < N; ++c) {
                    const int g = c / (N / G);
                    double v = (base0[c] + cd[(size_t) t * R + g]) * cn[(size_t) t * N + c];
                    if (t > 0) v += (base0[N + c] + cd[(size_t) t * R + G + g]) * cn[(size_t) (t - 1) * N + c];
                    ca[(size_t) t * N + c] = v;
                }
            }
            // dyn holds the second half alone: the kernels the next launch closes with
            auto half = [&](const auto& v) { std::vector<double> h; for (int t = 0; t < T; ++t) for (int r = 2 * G; r < R; ++r) h.push_back(v[(size_t) t * R + r]); return h; };
            const auto a = down(act, (size_t) T * N), ra = down(ract, (size_t) T * N);
            const auto d = down(dyn, (size_t) T * R), rd = down(rdyn, (size_t) T * R);
            std::vector<float> af(a.size()), raf(a.size());
            for (size_t i = 0; i < a.size(); ++i) af[i] = bf(a[i]), raf[i] = bf(ra[i]);
            std::printf("%s\n", close ? "closing the sublayer before" : "the first sublayer");
            if (close) {
                const auto o = down(xo, (size_t) T * N), ro = down(rx, (size_t) T * N);
                same("residual vs launches", T, o.data(), ro.data(), o.size());
                near("residual vs CPU", T, o, cx, 1e-6);
            }
            near("kernels vs launches", T, half(d), half(rd), 5e-3);
            near("kernels vs CPU", T, half(d), half(cd), 5e-3);
            near("launches' kernels vs CPU", T, half(rd), half(cd), 5e-3);
            near("act vs launches", T, af, raf, 1e-2);
            near("act vs CPU", T, af, ca, 1e-2);
            if (T == TM) wide_act[close] = a, wide_dyn[close] = d;
            else {   // a row does not depend on the rows after it
                same("act vs T 8", T, a.data(), wide_act[close].data(), a.size());
                for (int t = 0; t < T; ++t) same("kernels vs T 8", T, &d[(size_t) t * R + 2 * G], &wide_dyn[close][(size_t) t * R + 2 * G], 2 * G);
            }
            if (T == TM) {
                const double f = us(fused), c = us([&] { chain(rx); });
                std::printf("T %d one launch %.1f us, the launches it replaces %.1f us (%.1f GB/s of weights)\n", T, f, c, mix::kWeightBytes / f * 1e-3);
            }
        }
    std::printf("draft_mix_parity: %s (%d failures)\n", g_bad ? "FAIL" : "PASS", g_bad);
    return g_bad ? 1 : 0;
}
