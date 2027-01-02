// src/models/museglimmer/drafter_load.cpp - the drafter's weights to the main card (drafter.hpp): its NVFP4 projections as
// the release stores them, the convolutions' kernel projections and the selector BF16 as stored (any of them but the
// selector's tables STQ_PAIR1 in packs that hold it so), the norms' and base
// kernels' BF16 values as fp32 (exact).
#include "models/museglimmer/drafter.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <cstring>

namespace basalt::models::museglimmer {
namespace {
constexpr int kTypeBF16 = 30;
}  // namespace

float* MuseGlimmerModel::f32_of_bf16(const std::string& name, int64_t n, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) n * 2) {
        err = name + (t ? " is not BF16 of " + std::to_string(n) + " values" : " is missing");
        return nullptr;
    }
    std::vector<uint16_t> raw((size_t) n);
    if (!platform::pread_all(fd_, raw.data(), t->bytes, t->offset)) {
        err = "cannot read " + name;
        return nullptr;
    }
    std::vector<float> f((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
        std::memcpy(&f[(size_t) i], &u, 4);
    }
    float* p = (float*) device_buf((uint64_t) n * 4);
    if (!p || core::device_copy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    return p;
}

const uint16_t* MuseGlimmerModel::bf16_as_stored(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file,
                                                 std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * cols * 2 || t->shape.size() != 2 || (int64_t) t->shape[0] != cols ||
        (int64_t) t->shape[1] != rows) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(cols) + "]" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    weight_bytes_ += t->bytes;
    return static_cast<const uint16_t*>(p);
}

bool MuseGlimmerModel::load_drafter(core::LoadPlan& reads, int file, std::string& err) {
    const Geometry& g = pack_.geo;
    const DraftGeometry& d = g.draft;
    auto w = std::make_unique<DraftWeights>();
    w->g = d;
    const uint64_t before = weight_bytes_;
    const DraftSlab slab = draft_slab(pack_);
    uint8_t* const slab_at = slab.bytes ? static_cast<uint8_t*>(device_buf(slab.bytes)) : nullptr;
    if (slab.bytes && !slab_at) {
        err = "out of device memory loading the drafter";
        return false;
    }
    // each matrix as the pack holds it: STQ_PAIR1 in the slab, else NVFP4 (proj) or BF16 (plain)
    const auto proj = [&](const std::string& name, int64_t rows, int64_t K, Mat& m, StqMat& q) {
        const auto it = slab.at.find(name + ".weight");
        return it == slab.at.end() ? mat(name, rows, K, reads, file, m, err) : stq_mat(it->first, rows, K, reads, file, slab_at + it->second, q, err);
    };
    const auto plain = [&](const std::string& name, int64_t rows, const uint16_t*& m, StqMat& q) {
        const auto it = slab.at.find(name);
        if (it != slab.at.end()) return stq_mat(name, rows, g.n_embd, reads, file, slab_at + it->second, q, err);
        return (m = bf16_as_stored(name, rows, g.n_embd, reads, file, err)) != nullptr;
    };
    const int64_t E = g.n_embd, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd, dyn = 4 * E / d.conv_group;
    for (int j = 0; j < kTaps; ++j)
        if (!proj("dflash.fc." + std::to_string(j), E, E, w->fc[j], w->stq_fc[j])) return false;
    if (!(w->hidden_norm = f32_of_bf16("dflash.hidden_norm.weight", E, err)) || !(w->norm = f32_of_bf16("dflash.norm.weight", E, err)) ||
        !plain("dflash.selector.hidden.weight", d.rank, w->sel_h, w->stq_sel_h) ||
        !(w->pred = bf16_as_stored("dflash.selector.pred", g.n_vocab, d.rank, reads, file, err)) ||
        !(w->succ = bf16_as_stored("dflash.selector.succ", g.n_vocab, d.rank, reads, file, err)))
        return false;
    w->layers.assign((size_t) d.layers, DraftLayer{});
    for (int l = 0; l < d.layers; ++l) {
        DraftLayer& L = w->layers[(size_t) l];
        const std::string b = "dflash.blk." + std::to_string(l) + ".";
        if (!proj(b + "attn_q", qd, E, L.q, L.stq_q) || !proj(b + "attn_k", kd, E, L.k, L.stq_k) ||
            !proj(b + "attn_v", kd, E, L.v, L.stq_v) || !proj(b + "attn_output", E, qd, L.o, L.stq_o) ||
            !proj(b + "ffn_gate", d.n_ff, E, L.gate, L.stq_gate) || !proj(b + "ffn_up", d.n_ff, E, L.up, L.stq_up) ||
            !proj(b + "ffn_down", E, d.n_ff, L.down, L.stq_down))
            return false;
        if (!L.stq_gate.blob != !L.stq_up.blob) {
            err = b + "ffn_gate and ffn_up: one is STQ_PAIR1, the other is not";
            return false;
        }
        if (!plain(b + "attn_conv.weight", dyn, L.conv_a, L.stq_conv_a) || !plain(b + "ffn_conv.weight", dyn, L.conv_f, L.stq_conv_f) ||
            !(L.attn_norm = f32_of_bf16(b + "attn_norm.weight", E, err)) || !(L.ffn_norm = f32_of_bf16(b + "post_attention_norm.weight", E, err)) ||
            !(L.q_norm = f32_of_bf16(b + "attn_q_norm.weight", d.hd, err)) || !(L.k_norm = f32_of_bf16(b + "attn_k_norm.weight", d.hd, err)) ||
            !(L.base_a = f32_of_bf16(b + "attn_conv.base", 4 * E, err)) || !(L.base_f = f32_of_bf16(b + "ffn_conv.base", 4 * E, err)))
            return false;
    }
    w->bytes = weight_bytes_ - before;
    basalt::log::info("basalt museglimmer", "drafter: DFlash 2, %d layers, blocks of %d, %.2f GiB on the card %s",
                      d.layers, d.block, (double) w->bytes / (double) (1ull << 30), slab.bytes ? "(STQ_PAIR1)" : "as the release stores it");
    draft_ = std::move(w);
    return true;
}

}  // namespace basalt::models::museglimmer
