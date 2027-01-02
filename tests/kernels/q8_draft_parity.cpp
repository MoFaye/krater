// q8mma::dq_run (the block drafter's Q8 projections with int8 activations) against q8mma::run on BF16 activations and a
// double-precision CPU reference, at every width and shape.  Synthetic weights, no model.
#include "basalt/kernels/q8_mma.hpp"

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
    namespace q = k::q8mma;
    constexpr int TM = 8;
    if (!q::dq_takes(2048, 2048)) { std::printf("q8_draft_parity: not a gfx11 card, skipped\n"); return 77; }
    struct Shape { int K; std::vector<int> rows; };
    const Shape shapes[] = {{2048, {4096, 1024, 1024}}, {2048, {6144, 6144}}, {6144, {2048}}};
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (const Shape& sh : shapes) {
        const int K = sh.K, n = (int) sh.rows.size();
        std::vector<uint16_t> x((size_t) TM * K);
        for (auto& v : x) v = to_bf(nd(rng));
        uint16_t* dx = up(x);
        void* qx = dalloc<uint8_t>((size_t) q::dq_bytes(K, TM));
        std::vector<std::vector<uint8_t>> host;
        std::vector<uint8_t*> dw;
        int total = 0;
        for (const int R : sh.rows) {
            std::vector<uint8_t> w((size_t) R * K + (size_t) R * K / 16);
            for (size_t i = 0; i < (size_t) R * K; ++i) w[i] = (uint8_t) (int8_t) std::clamp((int) std::lround(40.0f * nd(rng)), -127, 127);
            for (size_t g = 0; g < (size_t) R * K / 32; ++g) { const uint16_t h = (uint16_t) ((6 << 10) + rng() % 1024); std::memcpy(&w[(size_t) R * K + 2 * g], &h, 2); }
            uint8_t* d = up(w);
            q::dq_row_scales(d, R, K, nullptr);
            host.push_back(down(d, w.size()));   // the row-scaled planes
            double e2 = 0, m2 = 0;   // what one scale a row costs the weights
            auto half = [](const uint8_t* p) { uint16_t h; std::memcpy(&h, p, 2); const int e = h >> 10 & 31; return e ? std::ldexp(1024.0 + (h & 1023), e - 25) : std::ldexp((double) (h & 1023), -24); };
            for (size_t i = 0; i < (size_t) R * K; ++i) {
                const double a = (int8_t) w[i] * half(&w[(size_t) R * K + i / 32 * 2]), b = (int8_t) host.back()[i] * half(&host.back()[(size_t) R * K + i / 32 * 2]);
                e2 += (a - b) * (a - b); m2 += a * a;
            }
            std::printf("K %d rows %d: one scale a row moves the weights by %.3g rms rel\n", K, R, std::sqrt(e2 / m2));
            if (std::sqrt(e2 / m2) > 0.02) ++g_bad;
            dw.push_back(d);
            total += R;
        }
        float *y = dalloc<float>((size_t) TM * total), *ry = dalloc<float>((size_t) TM * total);
        // the reference: the row-scaled weights and the BF16 activations
        std::vector<double> cpu((size_t) TM * total);
        auto half = [](const uint8_t* p) { uint16_t h; std::memcpy(&h, p, 2); const int e = h >> 10 & 31; return e ? std::ldexp(1024.0 + (h & 1023), e - 25) : std::ldexp((double) (h & 1023), -24); };
        for (int i = 0, at = 0; i < n; at += sh.rows[(size_t) i++])
            for (int r = 0; r < sh.rows[(size_t) i]; ++r)
                for (int t = 0; t < TM; ++t) {
                    double s = 0;
                    const uint8_t* c = &host[(size_t) i][(size_t) r * K];
                    for (int j = 0; j < K; ++j) s += (double) (int8_t) c[j] * bf(x[(size_t) t * K + j]);
                    cpu[(size_t) t * total + at + r] = s * half(&host[(size_t) i][(size_t) sh.rows[(size_t) i] * K + (size_t) r * K / 16]);
                }
        std::vector<float> wide;
        for (int T = TM; T >= 1; --T) {
            q::Seg a[q::kMaxSegs], b[q::kMaxSegs];
            for (int i = 0, at = 0; i < n; at += sh.rows[(size_t) i++]) {
                const int R = sh.rows[(size_t) i];
                a[i] = {dw[(size_t) i], dw[(size_t) i] + (size_t) R * K, R, y + at, total};
                b[i] = a[i];
                b[i].y = ry + at;
            }
            auto fast = [&] { q::dq_quant(dx, K, T, qx, nullptr); q::dq_run(a, n, K, qx, T, nullptr); };
            auto old = [&] { q::run(q::Table::Split, b, n, K, dx, T, nullptr); };
            fast();
            old();
            const auto v = down(y, (size_t) T * total), rv = down(ry, (size_t) T * total);
            const std::vector<double> c(cpu.begin(), cpu.begin() + (ptrdiff_t) v.size());
            std::printf("K %d, %d matrices\n", K, n);
            near("vs BF16 activations", T, v, rv, 1.5e-2);   // int8 activations: a step of max / 127 a group of 32
            near("vs CPU", T, v, c, 1.5e-2);
            near("BF16 activations vs CPU", T, rv, c, 1e-3);
            if (T == TM) {
                wide = v;
                const double f = us(fast), o = us(old);
                std::printf("T %d int8 %.1f us (%.1f GB/s of weights), BF16 activations %.1f us\n", T, f, (double) total * K / f * 1e-3, o);
            } else same("vs T 8", T, v.data(), wide.data(), v.size());
        }
        cudaFree(dx); cudaFree(qx); cudaFree(y); cudaFree(ry);
        for (uint8_t* d : dw) cudaFree(d);
    }
    std::printf("q8_draft_parity: %s (%d failures)\n", g_bad ? "FAIL" : "PASS", g_bad);
    return g_bad ? 1 : 0;
}
