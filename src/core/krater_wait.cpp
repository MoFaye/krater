// src/core/krater_wait.cpp - the host's wait for the card, polled in mapped memory (krater_wait.hpp).
#include "basalt/core/krater_wait.hpp"

#include "basalt/log.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace basalt::core {

KraterWait::~KraterWait() {
    if (ev_ != nullptr) (void) cudaEventDestroy(ev_);
    if (word_ != nullptr) (void) cudaFreeHost(word_);
}

void KraterWait::mark(cudaStream_t s, bool send) {
    static const bool on = [] { const char* v = std::getenv("BASALT_KRATER_SPIN"); return v == nullptr || std::atoi(v) != 0; }();
    set_ = false;
    ev_set_ = false;
    if (!on) {
        if (ev_ == nullptr) {
            if (cudaEventCreateWithFlags(&ev_, cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                ev_ = nullptr;
                return;
            }
        }
        if (cudaEventRecord(ev_, s) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        ev_set_ = true;
        return;
    }
    if (word_ == nullptr) {
        if (cudaMallocHost((void**) &word_, 64) != cudaSuccess) { (void) cudaGetLastError(); word_ = nullptr; return; }
        *word_ = 0;
    }
    gpu_flag(word_, ++next_, s);
    if (send) (void) cudaStreamQuery(s);   // HIP holds launches back until something asks for them
    sent_ = send;
    set_ = true;
}

cudaError_t KraterWait::wait(cudaStream_t s) {
    if (ev_set_) {
        ev_set_ = false;
        return cudaEventSynchronize(ev_);
    }
    if (!set_) return cudaStreamSynchronize(s);
    set_ = false;
    if (!sent_ && *(volatile unsigned*) word_ != next_) (void) cudaStreamQuery(s);
    const auto t0 = std::chrono::steady_clock::now();
    for (unsigned i = 1; *(volatile unsigned*) word_ != next_; ++i) {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
        if ((i & 0xFFFFu) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(2)) {
            const cudaError_t q = cudaStreamQuery(s);
            const auto t1 = std::chrono::steady_clock::now();
            const cudaError_t e = cudaStreamSynchronize(s);
            basalt::log::warn("basalt", "krater wait: no answer after 2 s (mark %u, word %u, stream %s); the driver's wait took %.1f ms, word then %u",
                              next_, *(volatile unsigned*) word_, q == cudaSuccess ? "idle" : "busy",
                              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count(), *(volatile unsigned*) word_);
            return e;
        }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    return cudaSuccess;
}

}  // namespace basalt::core
