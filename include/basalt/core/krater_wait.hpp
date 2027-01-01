// include/basalt/core/krater_wait.hpp - the host's wait for the card, polled in mapped memory.
#pragma once

#include "basalt/gpu/runtime.hpp"

namespace basalt::core {

/// `v` into the mapped word `p` (one thread): the host's sign that everything before it on the stream is done.
void gpu_flag(unsigned* p, unsigned v, void* stream);

/// Krater (on; BASALT_KRATER_SPIN=0: the driver's wait): hipStreamSynchronize goes through the Windows driver and wakes the host late.
struct KraterWait {
    /// Behind the work queued on `s`: a kernel that writes the next number into mapped memory, sent off at once. With `send` false it goes
    /// out with whatever asks the stream next: every cudaStreamQuery or cudaEventRecord ends a submission, and the card then stands still
    /// for 60 to 150 us between that one and the next, so a window wants one, at its end.
    void mark(cudaStream_t s, bool send = true);
    /// Until that number is there (polled: the driver's own wait wakes the host late), or the marked event / stream's end without a spin mark.
    cudaError_t wait(cudaStream_t s);
    bool marked() const { return set_ || ev_set_; }
    KraterWait() = default;
    ~KraterWait();
    KraterWait(const KraterWait&) = delete;
    KraterWait& operator=(const KraterWait&) = delete;
private:
    unsigned* word_ = nullptr;
    cudaEvent_t ev_ = nullptr;
    unsigned next_ = 0;
    bool set_ = false, sent_ = false, ev_set_ = false;
};

}  // namespace basalt::core
