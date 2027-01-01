// src/models/mistral5/session_decode.cpp - a Mistral 5 session's decode windows, the sampling calls on a window's rows, the
// experts' reports and SLEEP.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/krater_round.hpp"
#include "basalt/core/krater_time.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/expert_share.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

model::Result Session::decode_window(const model::DecodeRequest& r) {
    core::KraterRound::get().at(6, "server before window");
    if (r.n_tokens < 1) return {model::Status::Error, "mistral5: an empty window"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the window runs past the context"};
    if (model::Result b = ensured(r.pos + r.n_tokens); !b.ok()) return b;   // a refusal leaves the state as it was
    std::string err;
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    stale_ = true;   // until the window is in
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    core::KraterRound::get().at(7, "settle");
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
        const int n = std::min(kRows, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        if (t0 > 0 && !settle(r.pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        if (!forward(r.tokens + t0, n, r.pos + t0, head, nullptr, err)) return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        head_rows_ = head;
        if (!want) continue;
        core::KraterRound::get().at(8, "start window");
        const int32_t* p = draw(r, t0, head, stream_, err);
        if (p) wait_.mark(stream_);
        core::KraterRound::get().at(9, "start draw");
        m_.experts()->issue_copies();   // while the window runs
        core::KraterRound::get().at(10, "learn");
        if (!p || polled(wait_) != cudaSuccess) return {model::Status::Error, "mistral5: the pick failed"};
        if (!picked(head, r, t0, err)) return {model::Status::Error, "mistral5: " + err};
        core::KraterRound::get().at(0, "wait for window");
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (t0 == 0) record_pq(r);
        record_head(head);
        m_.experts()->bell_window(stream_);
        ds_.pos = -1;   // a proposal serves one window
        if (last && r.logits && !full_head(true)) return {model::Status::Error, "mistral5: the head failed"};
        if (last && r.logits &&
            core::device_copy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4,
                              cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "mistral5: copying the logits failed"};
    }
    if (head_rows_ == 0 && core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the window failed"};
    stale_ = false;
    core::KraterTime::get().window_end("basalt mistral5", stream_, 200);
    return {};
}

// Krater, for measurements: BASALT_KRATER_HEAD_TRACE=FILE appends each window's head inputs (int32 rows, then their q8_1 blocks) and
// writes the head's own bytes to FILE.head once.
void Session::record_head(int rows) {
    static std::FILE* const f = [] {
        const char* p = std::getenv("BASALT_KRATER_HEAD_TRACE");
        return p && *p ? std::fopen(p, "wb") : nullptr;
    }();
    if (!f) return;
    static bool once = false;
    if (!once) {
        once = true;
        const size_t n = (size_t) m_.head().rows * (size_t) (m_.head().K / 128) * 132, step = (size_t) 64 << 20;
        std::vector<uint8_t> b(step);
        std::FILE* const h = std::fopen((std::string(std::getenv("BASALT_KRATER_HEAD_TRACE")) + ".head").c_str(), "wb");
        for (size_t a = 0; h && a < n; a += step) {
            const size_t k = std::min(step, n - a);
            if (core::device_copy(b.data(), m_.head().w + a, k, cudaMemcpyDeviceToHost) != cudaSuccess) break;
            std::fwrite(b.data(), 1, k, h);
        }
        if (h) std::fclose(h);
    }
    std::vector<uint8_t> x((size_t) rows * (size_t) (g_.n_embd / 32) * 36);
    if (core::device_copy(x.data(), w_.xq, x.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    const int32_t n = rows;
    std::fwrite(&n, 4, 1, f), std::fwrite(x.data(), 1, x.size(), f), std::fflush(f);
}

cudaError_t Session::polled(core::KraterWait& w) {
    const core::window_sync::HostSpin timed;
    return w.wait(stream_);
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "mistral5: " + e};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    std::string e;
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "mistral5: the row is not in the last window"};
    if (!full_head(true)) return {model::Status::Error, "mistral5: the head failed"};
    int32_t t = 0;
    const core::HeadRows h{logits_, stream_, d_hist_, history_len_};
    if (!draws_.redraw(h, row, sampling_, allow_mask, bias, false, pick_ + 24, &t, e)) return {model::Status::Error, "mistral5: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_)
        return {model::Status::Error, "mistral5: the session keeps the last window's logits only"};
    if (!full_head(true)) return {model::Status::Error, "mistral5: the head failed"};
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    const core::HeadRows h{logits_, stream_, d_hist_, history_len_};
    if (draws_.logprobs(h, row0, n, picks, top, lp_, d_out, pick_ + 16, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "mistral5: the log probabilities failed"};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "mistral5: no logits for that row"};
    if (!full_head(true)) return {model::Status::Error, "mistral5: the head failed"};
    if (core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "mistral5: copying the logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    hist_.assign(tokens, tokens + n);
    return {};
}

std::string Session::info_words() const {
    core::ExpertTier* t = m_.tier();
    return core::tier_info_words({&t, 1}, m_.kv_fmt() == KvFmt::Fp8 ? "kv=fp8" : "kv=int8");
}

Session::ExpertCounts Session::expert_counts() const {
    const core::ExpertTier* t = m_.tier();
    if (t && m_.experts()->off_card()) return {t->hits(), t->lookups(), t->offloaded(), t->file_lookups()};
    return {lookups_, lookups_, 0, 0};
}

std::vector<Session::CardExperts> Session::experts_by_card() const {
    core::ExpertTier* const t = m_.tier();
    return core::tier_cards({&t, 1});
}

double Session::off_card_expert_share() const {
    const core::ExpertTier* const t = m_.tier();
    const int64_t layers = (int64_t) m_.pack().experts.size();
    const int64_t experts = m_.geo().n_expert;
    if (t == nullptr || layers <= 0 || experts <= 0) return 0.0;

    int64_t gpu_resident = 0;
    for (int l = 0; l < layers; ++l)
        for (int e = 0; e < experts; ++e) {
            const core::ExpertTier::Source src = t->locate(l, e);
            gpu_resident += src.dev != nullptr || src.peer != nullptr;
        }
    return mistral5_off_card_expert_share(layers * experts, gpu_resident);
}

bool Session::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    core::ExpertTier* const t = m_.tier();
    return core::tier_map({&t, 1}, total, homes, routed);
}

// SLEEP: the card's expert copies go back to the driver (every expert is in RAM); WAKE takes them again, refilled with the
// ones it held.
model::Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    std::string e;
    core::ExpertTier* t = m_.tier();
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    if (!prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    if (!m_.experts()->prompt_begin(stream_, e) || cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: " + e};
    if (low) {
        t->lend_all();
    } else {
        if (!t->reclaim(e, true)) return {model::Status::Error, "mistral5: " + e};
        t->grow();
    }
    if (!m_.experts()->prompt_begin(stream_, e) || cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: " + e};
    expert_slots = t->gpu_slots();
    return {};
}

}  // namespace basalt::models::mistral5
