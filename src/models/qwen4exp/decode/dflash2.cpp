// src/models/qwen4exp/decode/dflash2.cpp - see the header.
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/krater_mix.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/head_topk.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_checks.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cstdlib>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstring>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace basalt::core {
namespace wg = basalt::kernels::wgemm;

namespace {

constexpr int kGgmlQ8_0 = 8;

bool draft_ok(cudaError_t rc, std::string& err) {
    if (rc == cudaSuccess) return true;
    err = std::string("dflash2: draft: ") + cudaGetErrorString(rc);
    return false;
}

// Both lanes need BF16 context activations. Only the decode lane (draft_rows > 0)
// needs to pack FP32 taps and hold the draft's input, attention output and SwiGLU rows.
struct LaneSize {
    int64_t rows = 0, tap_bytes = 0, act = 0, kv = 0;
};
LaneSize lane_size(const Dflash2Config& c, int64_t n_embd, int64_t rows, int64_t draft_rows) {
    const int64_t NT = (int64_t) c.targets.size(), AQ = (int64_t) c.n_head * c.head_dim;
    LaneSize z;
    z.rows = rows;
    z.tap_bytes = rows * NT * n_embd * (draft_rows ? 4 : 2);
    z.act = draft_rows ? std::max(rows * NT * n_embd, draft_rows * std::max({n_embd, AQ, (int64_t) c.ff}))
                       : rows * n_embd;
    z.kv = std::max(draft_rows, std::min((int64_t) c.layers * rows, (int64_t) Dflash2Drafter::kTapRows));
    return z;
}
uint64_t lane_bytes(const Dflash2Config& c, int64_t n_embd, const LaneSize& z) {
    const int64_t KV = (int64_t) c.n_kv * c.head_dim;
    return (uint64_t) (z.tap_bytes + z.act * 2 + z.rows * n_embd * 4 + 2 * z.kv * KV * 4 + z.rows * 3 * 4);
}

// An integer setting in int's range (a value outside it is refused, not truncated).
int num(const Json& m, const char* k, bool& ok) {
    const Json* v = m.get(k);
    const bool whole = v != nullptr && v->type == Json::Type::Int && v->u <= (uint64_t) INT_MAX;
    if (!whole) { ok = false; return 0; }
    return v->neg ? -(int) v->u : (int) v->u;
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

bool Dflash2Config::from_meta(const Json& meta, const ModelGeometry& g, uint64_t section_bytes, Dflash2Config& c,
                              std::string& err) {
    const Json* d = meta.get("dflash2");
    if (d == nullptr || !d->is_object()) { err = "dflash2: the pack has no meta.dflash2"; return false; }
    bool ok = true;
    c.layers = num(*d, "layers", ok);
    c.block = num(*d, "block", ok);
    if (const char* v = std::getenv("BASALT_KRATER_BLOCK"); v != nullptr && *v != '\0') c.block = std::atoi(v);   // measurement only
    c.mask_id = num(*d, "mask_token_id", ok);
    c.window = num(*d, "window", ok);
    c.n_head = num(*d, "heads", ok);
    c.n_kv = num(*d, "kv_heads", ok);
    c.head_dim = num(*d, "head_dim", ok);
    c.ff = num(*d, "ff", ok);
    c.conv_group = num(*d, "conv_group", ok);
    c.rank = num(*d, "rank", ok);
    c.top_k = num(*d, "top_k", ok);
    const Json* th = d->get("rope_theta");
    const Json* eps = d->get("eps");
    const Json* causal = d->get("causal");
    const Json* t = d->get("target_layers");
    if (!ok || th == nullptr || eps == nullptr || causal == nullptr || t == nullptr || !t->is_array()) {
        err = "dflash2: meta.dflash2 lacks a setting";
        return false;
    }
    c.theta = (float) th->num();
    c.eps = (float) eps->num();
    c.causal = causal->b;
    c.targets.clear();
    if (t->count != t->items.size()) { err = "dflash2: more target layers than the engine reads"; return false; }
    for (const Json& x : t->items) {
        if (!dflash2_target_ok(x, g.n_layers)) { err = "dflash2: a target layer outside the model"; return false; }
        c.targets.push_back((int) x.u);
    }
    if (c.block < 2 || c.block > 16 || c.layers < 1 || c.head_dim != 128 || c.n_kv < 1 || c.n_head % c.n_kv != 0 ||
        c.conv_group < 1 || g.n_embd % c.conv_group != 0 || c.top_k < 1 || c.top_k > kernels::kLogprobMaxTop ||
        c.rank < 1 || c.window < 1 || c.targets.empty()) {
        err = "dflash2: a drafter shape the engine does not run";
        return false;
    }
    if (!dflash2_shapes_bounded(g.n_embd, c.n_head, c.n_kv, c.head_dim, c.ff, c.conv_group, (int64_t) c.targets.size(),
                                c.rank, c.window)) {
        err = "dflash2: a drafter shape past the engine's limits";
        return false;
    }
    if (!dflash2_shapes_fit(g.n_embd, c.layers, c.n_head, c.n_kv, c.head_dim, c.ff, c.conv_group, (int64_t) c.targets.size(),
                            section_bytes)) {
        err = "dflash2: the drafter's shapes do not fit its section";
        return false;
    }
    return true;
}

void Dflash2Drafter::destroy_batch_graphs() {
    for (BatchGraph& g : batch_graphs_)
        if (g.exec != nullptr) cudaGraphExecDestroy(g.exec);
    batch_graphs_.clear();
    batch_warmed_ = false;
}

Dflash2Drafter::~Dflash2Drafter() {
    destroy_batch_graphs();
    for (void* p : allocs_) cudaFree(p);
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_conf_) cudaFreeHost(h_conf_);
    if (h_draws_) cudaFreeHost(h_draws_);
    if (pred_host_) cudaFreeHost(pred_host_);
    if (succ_host_) cudaFreeHost(succ_host_);
    for (Lane& ln : lane_)
        if (ln.h_pos) cudaFreeHost(ln.h_pos);
    if (own_) cudaStreamDestroy(own_);
    if (early_) cudaStreamDestroy(early_);
    if (early_done_) cudaEventDestroy(early_done_);
}

namespace {
/// Krater, BASALT_KRATER_DFPROF=1: the card's clock behind every launch of the solo draft and its context rows (medians
/// every 500 rounds; each step carries the stamp's own time, "stamp" shows it).  The draft's stamps lie in its graph, so
/// their places are fixed: the draft's from 64 on, the context rows' before.
struct DfProf {
    static constexpr int kN = 256, kDraft = 64;
    bool on = [] { const char* v = std::getenv("BASALT_KRATER_DFPROF"); return v != nullptr && std::atoi(v) != 0; }();
    unsigned long long* b = nullptr;
    const char* name[kN] = {};
    int at = 0, end = 0;
    std::map<std::string, std::vector<double>> sum;
    int rounds = 0;
    void put(const char* n, cudaStream_t s) {
        if (at >= kN) return;
        name[at] = n;
        kernels::gpu_stamp(b, at++, s);
    }
    bool ready() {
        if (on && b == nullptr) {
            if (cudaMallocHost((void**) &b, kN * 8) != cudaSuccess) { b = nullptr; on = false; return false; }
            std::fill(b, b + kN, 0ull);
        }
        return on;
    }
    void commit(cudaStream_t s) { if (ready()) { at = 0; put("", s); put("commit: stamp", s); } }
    void begin(cudaStream_t s) { if (ready()) { at = kDraft; put("", s); put("stamp", s); } }
    void stamp(const char* n, cudaStream_t s) { if (on && b != nullptr) put(n, s); }
    void done() { end = at; }        // the draft's own launches are through (recorded once, replayed since)
    void tail(const char* n, cudaStream_t s) { if (on && b != nullptr && end > 0) { at = end; put(n, s); } }
    void collect() {
        if (!on || b == nullptr) return;
        std::map<std::string, double> one;
        double all = 0;
        for (int i = 1; i < kN; ++i) {
            if (i == kDraft || b[i] == 0 || b[i - 1] == 0 || b[i] < b[i - 1] || name[i] == nullptr) continue;
            const double us = (double) (b[i] - b[i - 1]) * 1e-2;
            one[name[i]] += us;
            all += us;
        }
        std::fill(b, b + kN, 0ull);
        for (const auto& [k, v] : one) sum[k].push_back(v);
        sum["= all"].push_back(all);
        if (++rounds < 500) return;
        std::string out = "krater drafter (us a round, median):";
        for (auto& [k, v] : sum) {
            std::sort(v.begin(), v.end());
            char t[96];
            std::snprintf(t, sizeof t, " %s %.1f;", k.c_str(), v[v.size() / 2]);
            out += t;
        }
        basalt::log::info("basalt", "%s", out.c_str());
        sum.clear();
        rounds = 0;
    }
};
DfProf kr_df;
}  // namespace

void* Dflash2Drafter::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        (void) cudaGetLastError();
        return nullptr;
    }
    allocs_.push_back(p);
    return p;
}

uint64_t Dflash2Drafter::plan_bytes(const Dflash2Config& c, const ModelGeometry& g, int sessions, int window_rows,
                                    uint64_t section_bytes, uint64_t head_bytes) {
    const uint64_t cap = (uint64_t) c.window + 64;
    const uint64_t rings = (uint64_t) c.layers * 2 * cap * c.n_kv * c.head_dim * 2;   // session 0's; the others' come on use
    // the draft scratch for a block per batch slot
    const int64_t rows = (int64_t) c.block * std::min(std::max(sessions, 1), kBatchSlots);
    const uint64_t taps = lane_bytes(c, g.n_embd, lane_size(c, g.n_embd, std::max(window_rows, 1), rows)) +
                          lane_bytes(c, g.n_embd, lane_size(c, g.n_embd, kTapRows, 0));
    const int64_t N = g.n_embd, AQ = (int64_t) c.n_head * c.head_dim, groups = N / c.conv_group;
    const uint64_t per_row = (uint64_t) (4 * N + 4 * groups + 3 * AQ + 3 * (int64_t) c.ff + c.rank + kernels::kLogprobStride) * 4 + 2 * N;
    // the solo draft's mask-token rows and candidate_path's pair scores
    const uint64_t solo = (uint64_t) (c.block - 1) * N * 4 + kernels::candidate_path_pair_floats(c.block - 1, c.top_k) * 4;
    const uint64_t att = kernels::gqa_decode_scratch_floats(cap + c.block, (int) rows, c.n_head, c.head_dim) * 4;
    // the head's top-k scratch (rows of an int8 head of these bytes, at most)
    const uint64_t topk = kernels::head_topk::scratch_bytes((int64_t) (head_bytes / (uint64_t) g.n_embd), (int) rows);
    return section_bytes + rings + taps + topk + solo + (uint64_t) rows * per_row + att + (64ull << 20);
}

int Dflash2Drafter::tap_slot(int64_t l) const {
    for (size_t k = 0; k < c_.targets.size(); ++k)
        if (c_.targets[k] == l) return (int) k;
    return -1;
}

bool Dflash2Drafter::map_selector_codebooks(const uint16_t* pred, const uint16_t* succ, size_t bytes) {
    void* pred_device = nullptr;
    void* succ_device = nullptr;
    auto map = [&](void*& host, void*& device) {
        void* block = nullptr;
        if (cudaHostAlloc(&block, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
        host = block;
        return cudaHostGetDevicePointer(&device, host, 0) == cudaSuccess;
    };
    void* pred_host = nullptr;
    void* succ_host = nullptr;
    if (!map(pred_host, pred_device) || !map(succ_host, succ_device)) {
        (void) cudaGetLastError();
        if (pred_host) cudaFreeHost(pred_host);
        if (succ_host) cudaFreeHost(succ_host);
        return false;
    }
    std::memcpy(pred_host, pred, bytes);
    std::memcpy(succ_host, succ, bytes);
    pred_host_ = pred_host;
    succ_host_ = succ_host;
    pred_all_ = static_cast<const uint16_t*>(pred_device);
    succ_all_ = static_cast<const uint16_t*>(succ_device);
    return true;
}

bool Dflash2Drafter::shortlist_selector(const uint16_t* pred, const uint16_t* succ, const std::vector<int32_t>& listed,
                                        std::string& err) {
    const size_t rank = (size_t) c_.rank, n = listed.size();
    // the listed tokens' rows on the device, and each token's row there (-1: not listed)
    std::vector<int32_t> col((size_t) sel_rows_, -1);
    std::vector<uint16_t> rows(n * rank);
    bool ok = true;
    uint16_t* dp = (uint16_t*) dev(n * rank * 2, ok);
    uint16_t* ds = (uint16_t*) dev(n * rank * 2, ok);
    int32_t* dc = (int32_t*) dev(col.size() * 4, ok);
    for (size_t i = 0; i < n; ++i) col[(size_t) listed[i]] = (int32_t) i;
    for (auto [src, dst] : {std::pair{pred, dp}, std::pair{succ, ds}}) {
        for (size_t i = 0; i < n; ++i) std::memcpy(&rows[i * rank], src + (size_t) listed[i] * rank, rank * 2);
        ok = ok && cudaMemcpy(dst, rows.data(), rows.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    ok = ok && cudaMemcpy(dc, col.data(), col.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    if (!ok) { err = "dflash2: out of device memory for the selector's shortlist"; return false; }
    pred_ = dp;
    succ_ = ds;
    col_of_ = dc;
    basalt::log::info("basalt dflash2", "selector rows of %zu listed tokens on the device, the whole codebooks in %.1f MiB of "
                      "pinned host memory", n, (double) ((size_t) sel_rows_ * rank * 4) / 1048576.0);
    return true;
}

bool Dflash2Drafter::load(const FileRange& section, const FileRange& vocab, const Json& meta, const ModelGeometry& g, int sessions,
                          int window_rows, std::string& err) {
    if (!Dflash2Config::from_meta(meta, g, section.bytes, c_, err)) return false;
    vocab_ = vocab;
    const Json* tens = meta.get("dflash2")->get("tensors");
    if (tens == nullptr || !tens->is_object()) { err = "dflash2: meta.dflash2 has no tensor table"; return false; }
    n_embd_ = g.n_embd;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int NT = (int) c_.targets.size();
    std::vector<uint8_t> host((size_t) section.bytes);
    if (!read_range_at(section, 0, host.data(), section.bytes, err)) return false;
    bool ok = true;
    // a tensor's place in the section; `type` its stored type (BF16 when the record names none)
    auto find_as = [&](const std::string& name, int64_t elems, uint64_t& off, std::string& type, uint64_t& bytes) {
        const Json* t = tens->get(name);
        const Json* ty = t ? t->get("type") : nullptr;
        type = ty != nullptr && ty->is_string() ? ty->s : "BF16";
        bytes = type == "BF16"          ? (uint64_t) elems * 2
                : type == "Q8_0"         ? (uint64_t) elems / 32 * 34
                : type == "NVFP4_PLANES" ? (uint64_t) elems / 64 * 36
                                         : 0;
        if (bytes == 0 || !dflash2_span(t, bytes, section.bytes, off)) {
            err = "dflash2: tensor " + name + " is missing or has the wrong size or type";
            return false;
        }
        return true;
    };
    auto find = [&](const std::string& name, int64_t elems, uint64_t& off) {
        std::string type;
        uint64_t bytes = 0;
        if (!find_as(name, elems, off, type, bytes)) return false;
        if (type != "BF16") { err = "dflash2: tensor " + name + " is not BF16"; return false; }
        return true;
    };
    // the selector's codebooks, [vocab][rank] each (the vocabulary checked at bind).  With a draft vocabulary the device
    // holds the listed tokens' rows only (kernels::SelectorRows): the whole tables stay in mapped host memory for the
    // other tokens.
    const std::string pred_name = "candidate_selector.predecessor_codebook";
    const std::string succ_name = "candidate_selector.successor_codebook";
    {
        const Json* t = tens->get(pred_name);
        const Json* b = t ? t->get("bytes") : nullptr;
        sel_rows_ = b ? (int64_t) (b->u64() / 2 / (uint64_t) c_.rank) : 0;
    }
    const uint64_t table_bytes = (uint64_t) sel_rows_ * c_.rank * 2;
    uint64_t pred_off = 0, succ_off = 0;
    if (!find(pred_name, sel_rows_ * c_.rank, pred_off) || !find(succ_name, sel_rows_ * c_.rank, succ_off)) return false;
    const auto* pred_data = reinterpret_cast<const uint16_t*>(host.data() + pred_off);
    const auto* succ_data = reinterpret_cast<const uint16_t*>(host.data() + succ_off);
    const uint64_t cut[2] = {std::min(pred_off, succ_off), std::max(pred_off, succ_off)};   // in the section's order
    std::vector<int32_t> listed;
    // The mapped tables must be aligned in size and disjoint.
    bool shortlist = dflash2_head_mode(vocab_.empty() ? 0 : vocab_.size()) == Dflash2Head::Listed &&
                     table_bytes % 256 == 0 && cut[0] + table_bytes <= cut[1];
    if (shortlist) {
        if (!dflash2_read_list(vocab_, sel_rows_, c_.top_k, listed, err)) return false;
        if (!map_selector_codebooks(pred_data, succ_data, table_bytes)) {
            basalt::log::warn("basalt dflash2", "selector codebooks could not be mapped; using device tables");
            shortlist = false;
        }
    }
    auto in_cut = [&](uint64_t off, uint64_t bytes) {
        for (uint64_t c : cut)
            if (shortlist && off < c + table_bytes && c < off + bytes) return true;
        return false;
    };
    auto upload = [&](const void* src, size_t bytes) -> uint8_t* {
        auto* dst = static_cast<uint8_t*>(dev(bytes, ok));
        if (!ok || cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: the weights do not fit on the device";
            return nullptr;
        }
        return dst;
    };
    if (!shortlist) {
        pred_ = reinterpret_cast<const uint16_t*>(upload(pred_data, table_bytes));
        succ_ = reinterpret_cast<const uint16_t*>(upload(succ_data, table_bytes));
        if (!pred_ || !succ_) return false;
    } else if (!shortlist_selector(pred_data, succ_data, listed, err)) {
        return false;
    }
    auto f32 = [&](const std::string& name, int64_t elems) -> float* {
        uint64_t off = 0;
        if (!err.empty() || !find(name, elems, off)) return nullptr;
        std::vector<float> v((size_t) elems);
        const uint16_t* src = (const uint16_t*) (host.data() + off);
        for (int64_t i = 0; i < elems; ++i) v[(size_t) i] = bf16_to_f32(src[i]);
        return reinterpret_cast<float*>(upload(v.data(), v.size() * sizeof(float)));
    };
    // Plan aligned projections in their final formats. Keep the compact weights in one
    // allocation so that allocator rounding is paid once, even for small K and V matrices.
    struct Projection {
        Mat* dst;
        int64_t rows, K;
        uint64_t src, bytes, offset;
    };
    // Destinations are members of this drafter and the layer vector, sized once below.
    std::vector<Projection> projections;
    uint64_t total = 0, q8_cap = 0;
    int64_t dq_k = 0;
    auto mat = [&](Mat& m, const std::string& name, int64_t rows, int64_t K) {
        uint64_t off = 0, bytes = 0;
        std::string type;
        if (!err.empty() || !find_as(name, rows * K, off, type, bytes)) return;
        if (in_cut(off, bytes)) {
            err = "dflash2: tensor " + name + " overlaps the selector's codebooks";
            return;
        }
        if (type == "NVFP4_PLANES") {
            const Json* sc = tens->get(name)->get("scale");
            if (sc == nullptr || !sc->is_number() || !kernels::nvfp4p::fits(rows, K)) {
                err = "dflash2: NVFP4 tensor " + name + " lacks its scale or has a shape the engine does not run";
                return;
            }
            const float v = (float) sc->num();
            m.scale = reinterpret_cast<float*>(upload(&v, sizeof v));
            m.fmt = wg::Format::Nvfp4;
        } else if (type == "Q8_0") {
            m.fmt = wg::Format::Q8;
            static const bool dq_o = [] { const char* e = std::getenv("BASALT_KRATER_DQO"); return e && std::atoi(e) != 0; }();
            if (name.find("_proj.weight") != std::string::npos && (dq_o || name.find("o_proj") == std::string::npos) &&
                kernels::q8mma::dq_takes(K, rows)) {
                // Only the draft MLP uses these weights. dq4_run supports these two widths.
                const bool pack4 = kernels::q8mma::dq_bits() == 4 && c_.block <= 8 && (K == 2048 || K == 6144) &&
                                   name.find(".mlp.") != std::string::npos;
                m.dq = pack4 ? 4 : 8;
                dq_k = std::max(dq_k, K);
            }
            q8_cap = std::max(q8_cap, m.dq == 4 ? 2 * bytes : bytes);
        }
        const uint64_t stored = m.dq == 4 ? kernels::q8mma::dq4_bytes(rows, K) : bytes;
        projections.push_back({&m, rows, K, off, bytes, total});
        total += (stored + 255) / 256 * 256;
    };
    const int groups = (int) (N / c_.conv_group);
    mat(fc_, "fc.weight", N, N * NT);
    hidden_norm_ = f32("hidden_norm.weight", N);
    norm_ = f32("norm.weight", N);
    mat(sel_h_, "candidate_selector.hidden_projection.weight", c_.rank, N);
    L_.resize((size_t) c_.layers);
    for (int l = 0; l < c_.layers && err.empty(); ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Layer& D = L_[(size_t) l];
        mat(D.q, p + "self_attn.q_proj.weight", AQ, N);
        mat(D.k, p + "self_attn.k_proj.weight", KV, N);
        mat(D.v, p + "self_attn.v_proj.weight", KV, N);
        mat(D.o, p + "self_attn.o_proj.weight", N, AQ);
        mat(D.gate, p + "mlp.gate_proj.weight", c_.ff, N);
        mat(D.up, p + "mlp.up_proj.weight", c_.ff, N);
        mat(D.down, p + "mlp.down_proj.weight", N, c_.ff);
        mat(D.conv_a, p + "attention_conv.kernel_projection.weight", 4LL * groups, N);
        mat(D.conv_f, p + "mlp_conv.kernel_projection.weight", 4LL * groups, N);
        // a call's matrices share one format (q, k and v; gate and up; the commit's k and v)
        if (err.empty() && (D.k.fmt != D.q.fmt || D.v.fmt != D.q.fmt || D.up.fmt != D.gate.fmt))
            err = "dflash2: layer " + std::to_string(l) + "'s projections of one product are stored in different types";
        D.attn_norm = f32(p + "input_layernorm.weight", N);
        D.post_norm = f32(p + "post_attention_layernorm.weight", N);
        D.q_norm = f32(p + "self_attn.q_norm.weight", c_.head_dim);
        D.k_norm = f32(p + "self_attn.k_norm.weight", c_.head_dim);
        D.base_a = f32(p + "attention_conv.base_kernel", 4 * N);
        D.base_f = f32(p + "mlp_conv.base_kernel", 4 * N);
    }
    if (!err.empty()) return false;
    w_ = static_cast<uint8_t*>(dev(total, ok));
    void* q8_tmp = nullptr;
    if (!ok || (q8_cap && cudaMalloc(&q8_tmp, q8_cap) != cudaSuccess)) {
        err = "dflash2: out of device memory for projections";
        return false;
    }
    for (const auto& p : projections) {
        Mat& m = *p.dst;
        auto* w = w_ + p.offset;
        m.w = w;
        const bool q8 = m.fmt == wg::Format::Q8;
        if (cudaMemcpy(q8 ? q8_tmp : w, host.data() + p.src, p.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: load failed";
            break;
        }
        if (!q8) continue;
        // A four-bit projection only needs Q8 planes while it is being packed.
        auto* planes = m.dq == 4 ? static_cast<uint8_t*>(q8_tmp) + p.bytes : w;
        wg::q8_planes(q8_tmp, p.rows, p.K, planes, nullptr);
        if (m.dq == 4) kernels::q8mma::dq4_pack(planes, p.rows, p.K, w, nullptr);
        if (m.dq == 8) kernels::q8mma::dq_row_scales(w, p.rows, p.K, nullptr);
    }
    if (q8_tmp) cudaFree(q8_tmp);
    if (!err.empty()) return false;
    if (kernels::krmix::takes(N, c_.conv_group, c_.block)) {
        for (Layer& D : L_) {
            for (int f = 0; f < 2; ++f) {
                const Mat& m = f ? D.conv_f : D.conv_a;
                if (m.fmt == wg::Format::Nvfp4) continue;
                void* d = dev(kernels::krmix::kWeightBytes, ok);
                if (!ok) break;
                const bool q8 = m.fmt == wg::Format::Q8;
                kernels::krmix::weights(m.w, q8 ? (const uint8_t*) m.w + 4LL * groups * N : nullptr, d, nullptr);
                (f ? D.mix_f : D.mix_a) = d;
            }
        }
    }
    if (!ok) { err = "dflash2: out of device memory for convolution weights"; return false; }
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: load failed on the device"; return false; }
    host.clear();
    host.shrink_to_fit();
    // the rings: a window and a block past it, so a block's own cells never cover a position the window still reads
    cap_ = c_.window + 64;
    rings_.assign((size_t) std::max(sessions, 1), std::vector<Ring>((size_t) c_.layers));
    from_.assign(rings_.size(), 0);
    if (!rings_for(0, err)) return false;
    const int B = c_.block;
    // the draft scratch: a block per batch slot (draft takes the first block's rows)
    const int RB = B * std::min(std::max(sessions, 1), kBatchSlots);
    rows_max_ = RB;
    // lane 0: a window's rows and the drafts' (it holds the draft's activations and K/V rows); lane 1: a prompt chunk's
    const LaneSize zs[2] = {lane_size(c_, N, std::max(window_rows, 1), RB), lane_size(c_, N, kTapRows, 0)};
    for (int k = 0; k < 2; ++k) {
        Lane& ln = lane_[k];
        const LaneSize& z = zs[k];
        ln.rows = (int) z.rows;
        ln.kv_rows = (int) z.kv;
        void* taps = dev((size_t) z.tap_bytes, ok);
        if (k == 0) window_taps_ = static_cast<float*>(taps);
        else prompt_taps_ = static_cast<uint16_t*>(taps);
        // zeroed: the start's warm commit reads row 0 before any window has written the taps (solo.cpp)
        if (ok && cudaMemset(taps, 0, (size_t) z.tap_bytes) != cudaSuccess) ok = false;
        ln.act = dev((size_t) z.act * 2, ok);
        ln.ctx = (float*) dev((size_t) z.rows * N * 4, ok);
        ln.kb = (float*) dev((size_t) z.kv * KV * 4, ok);
        ln.vb = (float*) dev((size_t) z.kv * KV * 4, ok);
        ln.pos3 = (int32_t*) dev((size_t) z.rows * 3 * 4, ok);
        if (ok && cudaHostAlloc((void**) &ln.h_pos, (size_t) kStages * z.rows * 3 * 4, cudaHostAllocDefault) != cudaSuccess)
            ok = false;
    }
    act_ = lane_[0].act;
    kb_ = lane_[0].kb;
    vb_ = lane_[0].vb;
    xn_ = (float*) dev((size_t) RB * N * 4, ok);
    if (ok && cudaStreamCreateWithFlags(&own_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
    if (ok && cudaStreamCreateWithFlags(&early_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
    if (ok && cudaEventCreateWithFlags(&early_done_, cudaEventDisableTiming) != cudaSuccess) ok = false;
    x_ = (float*) dev((size_t) RB * N * 4, ok);
    dyn_ = (float*) dev((size_t) RB * 4 * groups * 4, ok);
    if (kernels::krmix::takes(N, c_.conv_group, B)) {
        x2_ = (float*) dev((size_t) B * N * 4, ok);
        dyn2_ = (float*) dev((size_t) B * 4 * groups * 4, ok);
    }
    if (dq_k && B <= 8) dq_ = dev((size_t) kernels::q8mma::dq_bytes(dq_k, B), ok);
    q_ = (float*) dev((size_t) RB * AQ * 4, ok);
    qo_ = (float*) dev((size_t) RB * AQ * 4, ok);
    tmp_ = (float*) dev((size_t) RB * N * 4, ok);
    g_ = (float*) dev((size_t) RB * c_.ff * 4, ok);
    u_ = (float*) dev((size_t) RB * c_.ff * 4, ok);
    att_cells_ = cap_ + 64;
    att_scr_ = (float*) dev(kernels::gqa_decode_scratch_floats(att_cells_ + B, RB, c_.n_head, c_.head_dim) * 4, ok);
    selh_ = (float*) dev((size_t) RB * c_.rank * 4, ok);
    mask_x_ = (float*) dev((size_t) (B - 1) * N * 4, ok);
    mask_x_set_ = false;
    pairs_ = (float*) dev(kernels::candidate_path_pair_floats(B - 1, c_.top_k) * 4, ok);
    hq_ = dev((size_t) RB * N * 2 + 4096, ok);
    lp_ = (float*) dev((size_t) RB * kernels::kLogprobStride * 4, ok);
    tok_ = (int32_t*) dev((size_t) (4 * RB + 64) * 4, ok);   // draft_batch: the tokens, then 3 positions a row
    picks_ = (int32_t*) dev((size_t) (RB + 64) * 4, ok);
    ids_ = (int32_t*) dev((size_t) (RB + 64) * 4, ok);
    conf_ = (float*) dev((size_t) (RB + 64) * 4, ok);
    solo_ids_ = (int32_t*) dev((size_t) (B - 1) * sizeof(int32_t), ok);
    const size_t q_cells = bank_offset(kBatchSlots + 1, B - 1, c_.top_k);
    q_ids_ = (int32_t*) dev(q_cells * sizeof(int32_t), ok);
    q_p_ = (float*) dev(q_cells * sizeof(float), ok);
    d_draws_ = (kernels::CandidateDraw*) dev((size_t) kBatchSlots * sizeof(kernels::CandidateDraw), ok);
    if (!ok || cudaHostAlloc((void**) &h_meta_, (size_t) (4 * RB + 64) * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_ids_, (size_t) (RB + 64) * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_conf_, (size_t) (RB + 64) * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_draws_, (size_t) kBatchSlots * sizeof(kernels::CandidateDraw), cudaHostAllocDefault) !=
            cudaSuccess) {
        err = "dflash2: out of device memory for its rings and scratch";
        return false;
    }
    cudaMemset(picks_, 0, (size_t) (RB + 64) * 4);
    // the window gemm's workspace: every call shape, for the most rows a call takes
    size_t need_p = 0, need_t = 0;
    auto need = [&](int64_t K, std::initializer_list<int64_t> rows, int T) {
        for (wg::Format f : {wg::Format::Bf16, wg::Format::Q8, wg::Format::Nvfp4}) {
            wg::Call cl;
            cl.fmt = f;
            cl.K = K;
            cl.n = 0;
            for (int64_t r : rows) cl.m[cl.n++].rows = r;
            size_t p = 0, t = 0;
            wg::workspace_need(cl, p, t);
            const size_t gr = (size_t) (T + wg::kRows - 1) / wg::kRows;
            need_p = std::max(need_p, p * gr);
            need_t = std::max(need_t, t * gr);
        }
    };
    // a lane's own: a commit's shapes (kv_project's K and V products, up to kMaxMatrices a call), lane 0's also a draft's
    for (int k = 0; k < 2; ++k) {
        Lane& ln = lane_[k];
        need_p = need_t = 0;
        // Q8 MMA returns from gemm without using the split-K workspace. Check every commit
        // width since some backends fall back to window GEMM only at intermediate sizes.
        using Table = kernels::q8mma::Table;
        auto always_mma = [&](Table table, int64_t K) {
            for (int t = 1; t <= ln.rows; ++t)
                if (!kernels::q8mma::takes(table, K, t)) return false;
            return true;
        };
        if (fc_.fmt != wg::Format::Q8 || !always_mma(Table::Fc, N * NT)) need(N * NT, {N}, ln.rows);
        const bool q8_kv = std::all_of(L_.begin(), L_.end(), [](const Layer& l) {
            return l.k.fmt == wg::Format::Q8 && l.v.fmt == wg::Format::Q8;
        });
        if (!q8_kv || !always_mma(Table::Split, N)) {
            need(N, {KV, KV}, ln.rows);
            if (c_.layers > 1) need(N, {KV, KV, KV}, ln.rows);
        }
        if (k == 0) {
            need(N, {4LL * groups}, RB);
            need(N, {AQ, KV, KV}, RB);
            need(AQ, {N}, RB);
            need(N, {c_.ff, c_.ff}, RB);
            need(c_.ff, {N}, RB);
            need(N, {c_.rank}, RB);
        }
        if (need_p == 0 && need_t == 0) continue;
        ln.ws.partial = (float*) dev(need_p * 4, ok);
        ln.ws.tickets = (int32_t*) dev(need_t * 4, ok);
        ln.ws.partial_floats = need_p;
        ln.ws.tickets_n = need_t;
        if (ok) cudaMemset(ln.ws.tickets, 0, need_t * 4);
    }
    if (!ok) { err = "dflash2: out of device memory for its workspace"; return false; }
    for (int k = 0; k < 2; ++k) {
        const uint64_t bytes = lane_bytes(c_, N, zs[k]) + (lane_[k].ws.partial_floats + lane_[k].ws.tickets_n) * 4;
        basalt::log::info("basalt dflash2", "lane %d: %d tap rows, %.1f MiB on the device", k, lane_[k].rows,
                          (double) bytes / 1048576.0);
    }
    // the block's input rows: the anchor (set per draft), then the mask token
    std::vector<int32_t> tk((size_t) RB, c_.mask_id);
    cudaMemcpy(tok_, tk.data(), (size_t) RB * 4, cudaMemcpyHostToDevice);
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: load failed on the device"; return false; }
    kernels::gqa_warmup();   // opt HD=256 NTL=2 into extended dynamic SMEM before draft graph capture
    df_batch_graph_on_ = basalt::core::exp_flag("df_batch_graph", 1) != 0;
    return true;
}

// the native head's logits for `rows` quantized rows: a Q8_0 head held as bit planes is read by its own kernel
void Dflash2Drafter::head_logits(const void* x_q8_1, int rows, cudaStream_t s) {
    if (head_->planes())
        kernels::q80p_mmvq(head_->weights(), x_q8_1, logits_, (int) n_embd_, (int) n_vocab_, rows, s);
    else
        kernels::native_mmvq(head_->type(), head_->weights(), x_q8_1, logits_, (int) n_embd_, (int) n_vocab_, rows, s);
}

uint64_t Dflash2Drafter::bind_bytes(const NativeHead& head, int64_t n_vocab) const {
    if (head.i8p() != nullptr && n_embd_ == kernels::head_topk::kHidden && c_.top_k <= kernels::head_topk::kTop)
        return Dflash2VocabMap::plan_bytes(vocab_, n_vocab, c_.top_k, rows_max_);
    return (uint64_t) c_.block * (uint64_t) n_vocab * 4 + kernels::row_logprobs_scratch_floats(c_.block, (int) n_vocab) * 4;
}

bool Dflash2Drafter::bind(const NativeHead* head, int64_t n_vocab, std::string& err) {
    if (head == nullptr || !head->loaded() || (head->i8p() == nullptr && !kernels::native_mmvq_supported(head->type()))) {
        err = "dflash2: the target's head is not in a form the drafter reads";
        return false;
    }
    if (native_embed() == nullptr) { err = "dflash2: the target's embedding is not the native table"; return false; }
    if (sel_rows_ != n_vocab) { err = "dflash2: the selector's vocabulary is not the target's"; return false; }
    head_ = head;
    destroy_batch_graphs();
    mask_x_set_ = false;   // the mask rows again from the embedding bound now
    n_vocab_ = n_vocab;
    bool ok = true;
    const int B = c_.block;
    if (head->i8p() != nullptr && n_embd_ == kernels::head_topk::kHidden && c_.top_k <= kernels::head_topk::kTop) {
        // the int8 rows' 16 best per column, no logits: over the draft vocabulary's rows and the context rows when the pack
        // lists one, else over every row
        if (!vocab_map_.init(vocab_, n_vocab, c_.top_k, "dflash2", err)) return false;
        const int64_t scored = vocab_map_.on() ? vocab_map_.rows() : n_vocab;
        topk_scr_ = dev(kernels::head_topk::scratch_bytes(scored, rows_max_), ok);
        if (!ok) { err = "dflash2: out of device memory for the head's top-k scratch"; return false; }
        i8_planes_ = static_cast<const uint8_t*>(head->i8p());
        i8_scales_ = reinterpret_cast<const float*>(i8_planes_ + (((size_t) n_vocab * (size_t) n_embd_ + 15) & ~(size_t) 15));
        return true;
    }
    if (head->weights() == nullptr) { err = "dflash2: the int8 head's top-k takes a 2048-wide model and top_k 16 or less"; return false; }
    logits_ = (float*) dev((size_t) B * n_vocab * 4, ok);
    lp_scr_ = (float*) dev(kernels::row_logprobs_scratch_floats(B, (int) n_vocab) * 4, ok);
    if (!ok) { err = "dflash2: out of device memory for the head's rows"; return false; }
    return true;
}

void Dflash2Drafter::note_prompt(const int32_t* ids, int64_t n) {
    vocab_map_.note_prompt(ids, n);
}

// act_'s T rows through the int8 matrix kernels, a block's rows at a time; false: not these matrices
bool Dflash2Drafter::dq_product(const Mat* const* w, const int64_t* rows, float* const* y, int n, int64_t K, int T, cudaStream_t s) {
    for (int i = 0; i < n; ++i)
        if (w[i]->dq == 0 || w[i]->dq != w[0]->dq) return false;
    if (dq_ == nullptr) return false;
    kernels::q8mma::Seg sg[kernels::q8mma::kMaxSegs];
    for (int t = 0; t < T; t += c_.block) {
        const int B = std::min(c_.block, T - t);
        for (int i = 0; i < n; ++i)
            sg[i] = {w[i]->w, w[i]->w + rows[i] * K / (w[0]->dq == 4 ? 2 : 1), (int) rows[i], y[i] + t * rows[i], rows[i]};
        kernels::q8mma::dq_quant(static_cast<const uint16_t*>(act_) + t * K, K, B, dq_, s);
        if (w[0]->dq == 4) kernels::q8mma::dq4_run(sg, n, K, dq_, B, s);
        else kernels::q8mma::dq_run(sg, n, K, dq_, B, s);
    }
    return true;
}
void Dflash2Drafter::gemm(const Mat* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act,
                          int T, const kernels::wgemm::Workspace& ws, cudaStream_t s, kernels::q8mma::Table table) const {
    if (w[0]->fmt == wg::Format::Q8 && kernels::q8mma::takes(table, K, T)) {
        for (int i0 = 0; i0 < n; i0 += kernels::q8mma::kMaxSegs) {   // each matrix's rows are its own in any group
            const int m = std::min(kernels::q8mma::kMaxSegs, n - i0);
            kernels::q8mma::Seg sg[kernels::q8mma::kMaxSegs];
            for (int i = 0; i < m; ++i)
                sg[i] = {w[i0 + i]->w, w[i0 + i]->w + rows[i0 + i] * K, (int) rows[i0 + i], y[i0 + i], rows[i0 + i]};
            kernels::q8mma::run(table, sg, m, K, static_cast<const uint16_t*>(act), T, s);
        }
        return;
    }
    for (int i0 = 0; i0 < n; i0 += wg::kMaxMatrices) {   // each matrix's rows are its own in any group
        wg::Call cl;
        cl.fmt = w[0]->fmt;
        cl.K = K;
        cl.n = std::min(wg::kMaxMatrices, n - i0);
        for (int i = 0; i < cl.n; ++i) cl.m[i] = {w[i0 + i]->w, rows[i0 + i], w[i0 + i]->scale, y[i0 + i], rows[i0 + i]};
        wg::gemm(cl, act, T, ws, s);
    }
}

// layers l0 .. l1 - 1's K and V rows of the committed context (ln.act, T rows) in one launch: layer l's at kb / vb +
// (l - l0) * T * KV.  kv_layers(ln, T): the layers whose rows fit the lane's buffers together, at most kTapRows rows.
int Dflash2Drafter::kv_layers(const Lane& ln, int T) const {
    const int t = std::max(T, 1);
    return std::max(1, std::min({c_.layers, kTapRows / t, ln.kv_rows / t}));
}
void Dflash2Drafter::kv_project(Lane& ln, int T, int l0, int l1, cudaStream_t s) const {
    const int64_t KV = (int64_t) c_.n_kv * c_.head_dim;
    const size_t m = 2 * (size_t) (l1 - l0);
    std::vector<const Mat*> w(m);
    std::vector<int64_t> r(m, KV);
    std::vector<float*> y(m);
    for (int l = l0; l < l1; ++l) {
        const size_t i = 2 * (size_t) (l - l0);
        w[i] = &L_[(size_t) l].k;
        w[i + 1] = &L_[(size_t) l].v;
        y[i] = ln.kb + (size_t) (l - l0) * T * KV;
        y[i + 1] = ln.vb + (size_t) (l - l0) * T * KV;
    }
    gemm(w.data(), r.data(), y.data(), (int) m, n_embd_, ln.act, T, ln.ws, s);
}

uint64_t Dflash2Drafter::ring_set_bytes() const {
    return (uint64_t) c_.layers * 2 * (uint64_t) cap_ * (uint64_t) c_.n_kv * (uint64_t) c_.head_dim * 2;
}

void Dflash2Drafter::forget_before(int sess, int64_t pos) {
    std::lock_guard<std::mutex> guard(from_mu_);
    if (sess >= 0 && (size_t) sess < from_.size()) from_[(size_t) sess] = std::max<int64_t>(pos, 0);
}

void Dflash2Drafter::skip_prompt_gap(int sess, int64_t tail) {
    std::lock_guard<std::mutex> guard(from_mu_);
    if (sess >= 0 && (size_t) sess < from_.size() && from_[(size_t) sess] > 0)
        from_[(size_t) sess] = std::max(from_[(size_t) sess], tail);
}

bool Dflash2Drafter::rings_for(int sess, std::string& err) {
    if (sess < 0 || (size_t) sess >= rings_.size()) {
        err = "dflash2: rings for a session the drafter does not hold";
        return false;
    }
    if (has_rings(sess)) return true;
    // one allocation a set: a ring's bytes alone would each round up to the driver's page
    const uint64_t one = (uint64_t) cap_ * (uint64_t) c_.n_kv * (uint64_t) c_.head_dim * 2, bytes = ring_set_bytes();
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        err = std::string("dflash2: a session's rings: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaMemset(p, 0, bytes) != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess) {
        err = std::string("dflash2: zeroing a session's rings: ") + cudaGetErrorString(cudaGetLastError());
        cudaFree(p);
        return false;
    }
    allocs_.push_back(p);
    uint8_t* base = (uint8_t*) p;
    std::vector<Ring>& rs = rings_[(size_t) sess];
    for (size_t l = 0; l < rs.size(); ++l) {
        rs[l].k = (uint16_t*) (base + (2 * l) * one);
        rs[l].v = (uint16_t*) (base + (2 * l + 1) * one);
    }
    if (sess > 0)
        basalt::log::info("basalt dflash2", "session %d's ring set: %.1f MiB on the device", sess, (double) bytes / 1048576.0);
    return true;
}

bool Dflash2Drafter::commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err) {
    if (n <= 0) return true;
    if (lane < 0 || lane > 1 || sess < 0 || (size_t) sess >= rings_.size() || row0 < 0 || row0 + n > lane_[lane].rows) {
        err = "dflash2: a commit outside the drafter's rows";
        return false;
    }
    if (!has_rings(sess)) { err = "dflash2: a commit for a session without its rings"; return false; }
    { std::lock_guard<std::mutex> guard(from_mu_); from_[(size_t) sess] = std::min(from_[(size_t) sess], pos); }
    Lane& ln = lane_[lane];
    if (lane == 1) s = own_;
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    // the staging is a ring: lane 0's stream is synced each round (take), lane 1's commits return once run, and the rows
    // committed between two syncs are far fewer than the ring holds
    if (ln.at + n > (int64_t) kStages * ln.rows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += n;
    for (int t = 0; t < n; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = (int32_t) (pos + t);
    if (lane == 0) kr_df.commit(s);
    cudaMemcpyAsync(ln.pos3, hp, (size_t) n * 3 * 4, cudaMemcpyHostToDevice, s);
    if (lane == 0) kr_df.stamp("commit: positions", s);
    std::optional<kernels::PdlScope> pdl(std::in_place, true, true);
    const void* fc_input = ln.act;
    if (lane == 0) {
        wg::pack(window_taps_ + (size_t) row0 * K, K, K, n, ln.act, s);
        kr_df.stamp("commit: pack", s);
    } else {
        fc_input = prompt_taps_ + (size_t) row0 * K;
    }
    {
        const Mat* w[1] = {&fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(w, r, y, 1, K, fc_input, n, ln.ws, s, kernels::q8mma::Table::Fc);
    }
    if (lane == 0) kr_df.stamp("commit: fc", s);
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, n, ln.act, nullptr, s);
    if (lane == 0) kr_df.stamp("commit: norm", s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    const int per = kv_layers(ln, n);
    for (int l0 = 0; l0 < c_.layers; l0 += per) {
        const int l1 = std::min(c_.layers, l0 + per);
        kv_project(ln, n, l0, l1, s);
        if (lane == 0) kr_df.stamp("commit: kv", s);
        for (int l = l0; l < l1; ++l) {
            const Layer& D = L_[(size_t) l];
            const Ring& rg = rings_[(size_t) sess][(size_t) l];
            kernels::attn_qk_prepare(nullptr, ln.kb + (size_t) (l - l0) * n * KV, ln.vb + (size_t) (l - l0) * n * KV, nullptr,
                                     D.k_norm, c_.eps, rope, ln.pos3, n, 0, c_.n_kv, nullptr, rg.k, rg.v, pos, s, c_.head_dim,
                                     false, cap_);
        }
    }
    if (lane == 0) kr_df.stamp("commit: rings", s);
    pdl.reset();
    if (lane == 1 && cudaStreamSynchronize(s) != cudaSuccess) { err = "dflash2: a prompt commit failed"; return false; }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::commit_after(cudaEvent_t after, int sess, int n, int64_t pos, cudaStream_t s, std::string& err) {
#if defined(BASALT_BACKEND_HIP)
    if (after && cudaStreamWaitEvent(s, after, 0) != cudaSuccess) { err = "dflash2: an early commit could not wait"; return false; }
    return commit(0, sess, 0, n, pos, s, err);
#else
    if (cudaStreamWaitEvent(early_, after, 0) != cudaSuccess) { err = "dflash2: an early commit could not wait"; return false; }
    if (!commit(0, sess, 0, n, pos, early_, err)) return false;
    if (cudaEventRecord(early_done_, early_) != cudaSuccess || cudaStreamWaitEvent(s, early_done_, 0) != cudaSuccess) {
        err = "dflash2: an early commit could not be joined";
        return false;
    }
    return true;
#endif
}

bool Dflash2Drafter::commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count,
                                   cudaStream_t s, std::string& err) {
    int T = 0;
    for (int i = 0; i < count; ++i) {
        if (sess[i] < 0 || (size_t) sess[i] >= rings_.size() || row0[i] < 0 || n[i] < 0 || row0[i] + n[i] > lane_[0].rows) {
            err = "dflash2: a commit outside the drafter's rows";
            return false;
        }
        if (!has_rings(sess[i])) { err = "dflash2: a commit for a session without its rings"; return false; }
        T = std::max(T, row0[i] + n[i]);
    }
    if (T == 0) return true;
    {
        std::lock_guard<std::mutex> guard(from_mu_);
        for (int i = 0; i < count; ++i)
            if (n[i] > 0) from_[(size_t) sess[i]] = std::min(from_[(size_t) sess[i]], pos[i]);
    }
    Lane& ln = lane_[0];
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    if (ln.at + T > (int64_t) kStages * ln.rows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += T;
    for (int t = 0; t < T; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = 0;   // rows no slot keeps: projected, not stored
    for (int i = 0; i < count; ++i)
        for (int t = 0; t < n[i]; ++t) {
            int32_t* h = hp + (size_t) (row0[i] + t) * 3;
            h[0] = h[1] = h[2] = (int32_t) (pos[i] + t);
        }
    cudaMemcpyAsync(ln.pos3, hp, (size_t) T * 3 * 4, cudaMemcpyHostToDevice, s);
    const kernels::PdlScope pdl(true, true);
    wg::pack(window_taps_, K, K, T, ln.act, s);
    {
        const Mat* w[1] = {&fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(w, r, y, 1, K, ln.act, T, ln.ws, s, kernels::q8mma::Table::Fc);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, T, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    const int per = kv_layers(ln, T);
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const int l0 = l - l % per;
        if (l == l0) kv_project(ln, T, l0, std::min(c_.layers, l0 + per), s);
        const float* kb = ln.kb + (size_t) (l - l0) * T * KV;
        const float* vb = ln.vb + (size_t) (l - l0) * T * KV;
        for (int i = 0; i < count; ++i) {
            if (n[i] <= 0) continue;
            const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
            kernels::attn_qk_prepare(nullptr, kb + (size_t) row0[i] * KV, vb + (size_t) row0[i] * KV, nullptr, D.k_norm,
                                     c_.eps, rope, ln.pos3 + (size_t) row0[i] * 3, n[i], 0, c_.n_kv, nullptr, rg.k, rg.v,
                                     pos[i], s, c_.head_dim, false, cap_);
        }
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

void Dflash2Drafter::emit_solo_draft(int sess, int64_t pos, bool use_pos_dev, cudaStream_t s) {
    const int B = c_.block, D1 = B - 1;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    kr_df.begin(s);
    // the anchor, then 3 positions a row, in one copy (the mask rows' ids at tok_ + 1 are used once, above)
    cudaMemcpyAsync(tok_, h_meta_, (size_t) (1 + 3 * B) * 4, cudaMemcpyHostToDevice, s);
    const int32_t* pos3 = tok_ + 1;
    cudaMemcpyAsync(x_ + N, mask_x_, (size_t) D1 * N * 4, cudaMemcpyDeviceToDevice, s);
    native_embed()->gather_dev(tok_, 1, x_, s);
    kr_df.stamp("inputs", s);
    kernels::WindowSegs segs;
    segs.n = 1;
    segs.row0[1] = B;
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    // the block's kernels start as programmatic dependents (each stages its weights while the one before it finishes)
    std::optional<kernels::PdlScope> pdl(std::in_place, true, true);
    // Krater: the end of one sublayer's convolution, the norm and the start of the next one's in one launch; the residual rows
    // and the kernels then alternate between two buffers
    bool mix = x2_ != nullptr;
    for (const Layer& D : L_) mix = mix && D.mix_a != nullptr && D.mix_f != nullptr;
    float *x = x_, *x2 = x2_, *dyn = dyn_, *dyn2 = dyn2_;
    auto open = [&](const void* w, const float* norm, const float* base, const float* closes) {
        kernels::krmix::Args a;
        a.x = x;
        a.norm = norm;
        a.eps = c_.eps;
        a.w = w;
        a.base = base;
        a.act = act_;
        if (closes != nullptr) {
            a.y = tmp_;
            a.y_dyn = dyn;
            a.y_base = closes + 2 * N;
            a.x_out = x2;
            std::swap(x, x2);
            std::swap(dyn, dyn2);
        }
        a.dyn = dyn;
        kernels::krmix::run(a, B, s);
        kr_df.stamp("mix", s);
    };
    auto product = [&](const Mat* const* w, const int64_t* r, float* const* y, int n, int64_t K, kernels::q8mma::Table t) {
        if (!dq_product(w, r, y, n, K, B, s)) gemm(w, r, y, n, K, act_, B, lane_[0].ws, s, t);
    };
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const Ring& rg = rings_[(size_t) sess][(size_t) l];
        // attention, between the convolution's two halves
        if (mix) {
            open(D.mix_a, D.attn_norm, D.base_a, l > 0 ? L_[(size_t) l - 1].base_f : nullptr);
        } else {
            wg::norm_pack(x_, D.attn_norm, c_.eps, N, B, act_, xn_, s);
            kr_df.stamp("norm", s);
            {
                const Mat* w[1] = {&D.conv_a};
                const int64_t r[1] = {4LL * groups};
                float* y[1] = {dyn_};
                gemm(w, r, y, 1, N, act_, B, lane_[0].ws, s); kr_df.stamp("conv gemm", s);
            }
            kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_a, act_, B, N, c_.conv_group, s, &segs);
            kr_df.stamp("dynconv", s);
        }
        {
            const Mat* w[3] = {&D.q, &D.k, &D.v};
            const int64_t r[3] = {AQ, KV, KV};
            float* y[3] = {q_, kb_, vb_};
            product(w, r, y, 3, N, kernels::q8mma::Table::Split); kr_df.stamp("qkv", s);
        }
        if (use_pos_dev) {
            kernels::PrepSegs ps;
            ps.n = 1;
            ps.row0[0] = 0;
            ps.row0[1] = B;
            ps.kc[0] = rg.k;
            ps.vc[0] = rg.v;
            ps.cell0[0] = pos3;
            ps.cell_host[0] = 0;
            kernels::attn_qk_prepare_segs(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3, c_.n_head, c_.n_kv, qo_, ps, s,
                                          c_.head_dim, false, cap_);
        } else {
            kernels::attn_qk_prepare(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3, B, c_.n_head, c_.n_kv, qo_, rg.k, rg.v,
                                     pos, s, c_.head_dim, false, cap_);
        }
        kr_df.stamp("qk prep", s);
        kernels::GqaWindowSeg gs;
        gs.k_cache = rg.k;
        gs.v_cache = rg.v;
        gs.pos0 = use_pos_dev ? 0 : pos;
        gs.T = B;
        gs.hi = use_pos_dev ? B : pos + B;
        gs.window = c_.window;
        gs.cap = cap_;
        gs.causal = c_.causal;
        { std::lock_guard<std::mutex> guard(from_mu_); gs.min_pos = use_pos_dev ? 0 : std::min(from_[(size_t) sess], pos); }
        gs.pos_dev = use_pos_dev ? pos3 : nullptr;
        // one segment: every split of the context the plain layout gives (a batch draft's many segments take the wide one)
        kernels::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, &gs, 1, att_scr_, att_cells_, nullptr, s, false,
                                      static_cast<uint16_t*>(act_));
        kr_df.stamp("attention", s);
        {
            const Mat* w[1] = {&D.o};
            const int64_t r[1] = {N};
            float* y[1] = {tmp_};
            product(w, r, y, 1, AQ, kernels::q8mma::Table::Projection); kr_df.stamp("o", s);
        }
        if (!mix) {
            kernels::dyn_conv2_add(tmp_, dyn + 2 * groups, 4LL * groups, D.base_a + 2 * N, x, B, N, c_.conv_group, s, &segs);
            kr_df.stamp("dynadd", s);
        }
        // the MLP, likewise
        if (mix) {
            open(D.mix_f, D.post_norm, D.base_f, D.base_a);
        } else {
            wg::norm_pack(x_, D.post_norm, c_.eps, N, B, act_, xn_, s);
            kr_df.stamp("norm", s);
            {
                const Mat* w[1] = {&D.conv_f};
                const int64_t r[1] = {4LL * groups};
                float* y[1] = {dyn_};
                gemm(w, r, y, 1, N, act_, B, lane_[0].ws, s); kr_df.stamp("conv gemm", s);
            }
            kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_f, act_, B, N, c_.conv_group, s, &segs);
            kr_df.stamp("dynconv", s);
        }
        {
            const Mat* w[2] = {&D.gate, &D.up};
            const int64_t r[2] = {c_.ff, c_.ff};
            float* y[2] = {g_, u_};
            product(w, r, y, 2, N, kernels::q8mma::Table::SwiGLU); kr_df.stamp("gate+up", s);
        }
        kernels::swiglu_bf16(g_, u_, act_, B, c_.ff, c_.ff, s);
        kr_df.stamp("swiglu", s);
        {
            const Mat* w[1] = {&D.down};
            const int64_t r[1] = {N};
            float* y[1] = {tmp_};
            product(w, r, y, 1, c_.ff, kernels::q8mma::Table::Projection); kr_df.stamp("down", s);
        }
        if (!mix || l + 1 == c_.layers) {
            kernels::dyn_conv2_add(tmp_, dyn + 2 * groups, 4LL * groups, D.base_f + 2 * N, x, B, N, c_.conv_group, s, &segs);
            kr_df.stamp("dynadd", s);
        }
    }
    // rows 1 .. B - 1: the head's candidates, the selector's projection, one path through them
    wg::norm_pack(x + N, norm_, c_.eps, N, D1, act_, xn_, s);
    kr_df.stamp("norm", s);
    if (topk_scr_ != nullptr) {
        kernels::head_topk::run(static_cast<const uint16_t*>(act_), D1, D1, D1, i8_planes_, i8_scales_, vocab_map_.map(),
                                vocab_map_.on() ? vocab_map_.rows() : n_vocab_, lp_, kernels::kLogprobStride, topk_scr_, s);
        kr_df.stamp("head", s);
    } else {
        kernels::native_quantize_q8_1(xn_, hq_, (int) N, D1, s);
        head_logits(hq_, D1, s);
        kernels::row_logprobs(logits_, D1, (int) n_vocab_, picks_, c_.top_k, lp_, lp_scr_, s);
    }
    {
        const Mat* w[1] = {&sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {selh_};
        gemm(w, r, y, 1, N, act_, D1, lane_[0].ws, s); kr_df.stamp("sel", s);
    }
    kr_df.done();
    pdl.reset();
}

bool Dflash2Drafter::retire_scratch(std::string& err) {
    if (!scratch_in_flight_) return true;
    scratch_in_flight_ = false;
    batch_failed_ = !draft_ok(cudaStreamSynchronize(scratch_stream_), err);
    return !batch_failed_;
}

bool Dflash2Drafter::draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err,
                           const kernels::CandidateDraw* draw_in) {
    if (!retire_scratch(err)) return false;
    ++launch_gen_;
    batch_count_ = 0;
    batch_failed_ = false;
    if (sess < 0 || (size_t) sess >= rings_.size() || head_ == nullptr) {
        err = "dflash2: a draft for a session the drafter does not hold";
        return false;
    }
    if (!has_rings(sess)) { err = "dflash2: a draft for a session without its rings"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const int B = c_.block, D1 = B - 1;
    scratch_in_flight_ = true;
    scratch_stream_ = s;
    h_meta_[0] = anchor;
    for (int t = 0; t < B; ++t) h_meta_[1 + 3 * t] = h_meta_[2 + 3 * t] = h_meta_[3 + 3 * t] = (int32_t) (pos + t);
    if (!mask_x_set_) {   // the mask rows once: a draft gathers only its anchor
        const std::vector<int32_t> mk((size_t) D1, c_.mask_id);
        if (!draft_ok(cudaMemcpyAsync(tok_ + 1, mk.data(), (size_t) D1 * 4, cudaMemcpyHostToDevice, s), err)) return false;
        native_embed()->gather_dev(tok_ + 1, D1, mask_x_, s);
        mask_x_set_ = true;
    }
    // a window keeps drafts (scored tokens), then the anchor: the one kept token the rows may lack
    if (vocab_map_.on() && !vocab_map_.send(&anchor, 1, s, "dflash2", err)) return false;
    bool pos_ok = (pos >= 0 && pos + B <= INT_MAX);
    if (pos_ok) {
        std::lock_guard<std::mutex> guard(from_mu_);
        if (from_[(size_t) sess] > 0 && pos - c_.window < from_[(size_t) sess]) pos_ok = false;
    }
    bool launched_graph = false;
    if (df_batch_graph_on_ && pos_ok && topk_scr_ != nullptr) {
        const std::vector<int> key{-1, sess};
        BatchGraph* bg = nullptr;
        for (BatchGraph& g : batch_graphs_)
            if (g.key == key) { bg = &g; break; }
        if (bg == nullptr && batch_graphs_.size() < 16) {
            batch_graphs_.push_back(BatchGraph{key, nullptr, false});
            bg = &batch_graphs_.back();
        }
        if (bg != nullptr && bg->exec != nullptr) {
            if (cudaGraphLaunch(bg->exec, s) == cudaSuccess) {
                launched_graph = true;
            } else {
                const cudaError_t le = cudaGetLastError();
                basalt::log::warn("basalt dflash2", "solo draft graph launch failed (%s); falling back to eager",
                                  cudaGetErrorString(le));
                cudaGraphExecDestroy(bg->exec);
                bg->exec = nullptr;
            }
        } else if (!batch_warmed_) {
            batch_warmed_ = true;
        } else if (bg != nullptr && !bg->tried) {
            bg->tried = true;
            size_t vfree = 0, vtot = 0;
            const int64_t min_mb = (int64_t) basalt::core::exp_flag("df_graph_min_mb", 450);
            const bool vram_ok = basalt::core::gpu_mem_info(&vfree, &vtot) == cudaSuccess &&
                                 (min_mb <= 0 || vfree >= (size_t) min_mb * 1048576ull);
            if (!vram_ok) {
                (void) cudaGetLastError();
            } else if (cudaStreamSynchronize(s) == cudaSuccess &&
                       cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                kernels::pdl_count() = 0;
                emit_solo_draft(sess, pos, true, s);
                const long pdl_n = kernels::pdl_count();
                cudaGraph_t graph = nullptr;
                const cudaError_t ce = cudaStreamEndCapture(s, &graph);
                cudaGraphExec_t exec = nullptr;
                size_t nnodes = 0;
                if (ce == cudaSuccess && graph != nullptr) {
                    (void) cudaGraphGetNodes(graph, nullptr, &nnodes);
                    const cudaError_t ie = cudaGraphInstantiateWithFlags(&exec, graph, 0);
                    cudaGraphDestroy(graph);
                    graph = nullptr;
                    if (ie == cudaSuccess && exec != nullptr &&
                        cudaGraphUpload(exec, s) == cudaSuccess &&
                        cudaStreamSynchronize(s) == cudaSuccess) {
                        bg->exec = exec;
                        basalt::log::info("basalt dflash2", "captured solo draft graph (sess=%d, %zu nodes, %ld PDL)",
                                          sess, nnodes, pdl_n);
                        if (cudaGraphLaunch(exec, s) == cudaSuccess) launched_graph = true;
                    } else {
                        (void) cudaGetLastError();
                        if (exec != nullptr) cudaGraphExecDestroy(exec);
                    }
                } else {
                    if (graph != nullptr) cudaGraphDestroy(graph);
                    (void) cudaGetLastError();
                }
            } else {
                (void) cudaGetLastError();
            }
        }
    }
    if (!launched_graph) emit_solo_draft(sess, pos, false, s);
    kernels::CandidateDraw draw;
    if (draw_in != nullptr && draw_in->temperature > 0.0f) {
        draw = *draw_in;
        bind_draw_bank(draw, nullptr, 0, D1, c_.top_k, q_ids_, q_p_);
    }
    kernels::candidate_path(lp_, kernels::kLogprobStride, c_.top_k, selh_, pred_, succ_, c_.rank, tok_, D1, solo_ids_, conf_, draw, s,
                            nullptr, nullptr, pairs_, {col_of_, pred_all_, succ_all_});
    if (!draft_ok(cudaMemcpyAsync(h_ids_, solo_ids_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s), err) ||
        !draft_ok(cudaMemcpyAsync(h_conf_, conf_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s), err)) return false;
    kr_df.tail("path+copy", s);
    kr_wait_.mark(s);
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: draft failed on the device"; return false; }
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++rounds;
    return true;
}

bool Dflash2Drafter::draft_batch(const int* sess, const int32_t* anchor, const int64_t* pos, int count, cudaStream_t s,
                                 std::string& err, const kernels::CandidateDraw* draws) {
    if (head_ == nullptr || !batch_plan_valid(sess, count)) {
        err = "dflash2: invalid batch draft slots or missing head";
        return false;
    }
    for (int i = 0; i < count; ++i)
        if ((size_t) sess[i] >= rings_.size() || !has_rings(sess[i])) {
            err = "dflash2: a draft for a session without its rings";
            return false;
        }
    if (!retire_scratch(err)) return false;
    ++launch_gen_;
    batch_count_ = 0;
    batch_failed_ = batch_synced_ = false;
    scratch_in_flight_ = true;
    scratch_stream_ = s;
    const auto t0 = std::chrono::steady_clock::now();
    if (vocab_map_.on() && !vocab_map_.send(anchor, count, s, "dflash2", err)) return false;   // every pass's anchors in one upload
    const int pass = pass_slots();
    for (int i0 = 0; i0 < count; i0 += pass)
        if (!draft_pass(sess + i0, anchor + i0, pos + i0, std::min(pass, count - i0), i0, s, err,
                        draws != nullptr ? draws + i0 : nullptr))
            return false;
    batch_count_ = count;
    kr_wait_.mark(s);
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    rounds += count;
    return true;
}

// Static-shaped body of draft_pass up through sel_h + head_topk: captured per active slot-set key `[out0, sess[0..count-1]]`
// when use_pos_dev is true (reading each slot's position from the uploaded device pos3 buffer).
bool Dflash2Drafter::emit_draft_pass(const int* sess, const int64_t* pos, int count, int out0, bool use_pos_dev,
                                     cudaStream_t s, std::string& err) {
    const int B = c_.block, D1 = B - 1, RB = B * count;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    int32_t* ht = h_meta_ + (size_t) 4 * B * out0;
    if (!draft_ok(cudaMemcpyAsync(tok_, ht, (size_t) RB * 4 * 4, cudaMemcpyHostToDevice, s), err)) return false;   // tokens, then positions (3 a row)
    native_embed()->gather_dev(tok_, RB, x_, s);
    const int32_t* pos3 = tok_ + RB;
    kernels::WindowSegs segs;
    segs.n = count;
    for (int i = 0; i <= count; ++i) segs.row0[i] = i * B;
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    kernels::GqaWindowSeg gs[kernels::kWindowSegsMax];
    std::optional<kernels::PdlScope> pdl(std::in_place, true, true);
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        wg::norm_pack(x_, D.attn_norm, c_.eps, N, RB, act_, xn_, s);
        {
            const Mat* w[1] = {&D.conv_a};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn_};
            gemm(w, r, y, 1, N, act_, RB, lane_[0].ws, s);
        }
        kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_a, act_, RB, N, c_.conv_group, s, &segs);
        {
            const Mat* w[3] = {&D.q, &D.k, &D.v};
            const int64_t r[3] = {AQ, KV, KV};
            float* y[3] = {q_, kb_, vb_};
            gemm(w, r, y, 3, N, act_, RB, lane_[0].ws, s);
        }
        kernels::PrepSegs ps;   // the blocks' q/k preparation and ring writes in one launch
        ps.n = count;
        for (int i = 0; i <= count; ++i) ps.row0[i] = i * B;
        for (int i = 0; i < count; ++i) {
            const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
            ps.kc[i] = rg.k;
            ps.vc[i] = rg.v;
            if (use_pos_dev) {
                ps.cell0[i] = pos3 + (size_t) (i * B) * 3;
                ps.cell_host[i] = 0;
            } else {
                ps.cell_host[i] = pos[i];
            }
            kernels::GqaWindowSeg& g = gs[i];
            g = kernels::GqaWindowSeg{};
            g.k_cache = rg.k;
            g.v_cache = rg.v;
            g.pos0 = use_pos_dev ? 0 : pos[i];
            g.T = B;
            g.hi = use_pos_dev ? B : pos[i] + B;
            g.window = c_.window;
            g.cap = cap_;
            g.causal = c_.causal;
            { std::lock_guard<std::mutex> guard(from_mu_);
              g.min_pos = use_pos_dev ? 0 : std::min(from_[(size_t) sess[i]], pos[i]); }
            g.pos_dev = use_pos_dev ? pos3 + (size_t) (i * B) * 3 : nullptr;
        }
        kernels::attn_qk_prepare_segs(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3, c_.n_head, c_.n_kv, qo_, ps, s,
                                      c_.head_dim, false, cap_);
        kernels::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, gs, count, att_scr_, att_cells_, nullptr, s, true,
                                      static_cast<uint16_t*>(act_));
        {
            const Mat* w[1] = {&D.o};
            const int64_t r[1] = {N};
            float* y[1] = {tmp_};
            gemm(w, r, y, 1, AQ, act_, RB, lane_[0].ws, s, kernels::q8mma::Table::Projection);
        }
        kernels::dyn_conv2_add(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_a + 2 * N, x_, RB, N, c_.conv_group, s, &segs);
        wg::norm_pack(x_, D.post_norm, c_.eps, N, RB, act_, xn_, s);
        {
            const Mat* w[1] = {&D.conv_f};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn_};
            gemm(w, r, y, 1, N, act_, RB, lane_[0].ws, s);
        }
        kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_f, act_, RB, N, c_.conv_group, s, &segs);
        {
            const Mat* w[2] = {&D.gate, &D.up};
            const int64_t r[2] = {c_.ff, c_.ff};
            float* y[2] = {g_, u_};
            if (!dq_product(w, r, y, 2, N, RB, s)) gemm(w, r, y, 2, N, act_, RB, lane_[0].ws, s, kernels::q8mma::Table::SwiGLU);
        }
        kernels::swiglu_bf16(g_, u_, act_, RB, c_.ff, c_.ff, s);
        {
            const Mat* w[1] = {&D.down};
            const int64_t r[1] = {N};
            float* y[1] = {tmp_};
            if (!dq_product(w, r, y, 1, c_.ff, RB, s)) gemm(w, r, y, 1, c_.ff, act_, RB, lane_[0].ws, s, kernels::q8mma::Table::Projection);
        }
        kernels::dyn_conv2_add(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_f + 2 * N, x_, RB, N, c_.conv_group, s, &segs);
    }
    // every row through the head's norm (rows 1 .. B - 1 of each block are the candidates), the selector's projection
    wg::norm_pack(x_, norm_, c_.eps, N, RB, act_, xn_, s);
    {
        const Mat* w[1] = {&sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {selh_};
        gemm(w, r, y, 1, N, act_, RB, lane_[0].ws, s);
    }
    if (topk_scr_ != nullptr) {   // rows 1 .. B - 1 of each block
        kernels::head_topk::run(static_cast<const uint16_t*>(act_), count * D1, B, D1, i8_planes_, i8_scales_, vocab_map_.map(),
                                vocab_map_.on() ? vocab_map_.rows() : n_vocab_, lp_, kernels::kLogprobStride, topk_scr_, s);
    } else {   // the head's logits a block at a time (its rows are one block's)
        for (int i = 0; i < count; ++i) {
            const size_t r1 = (size_t) i * B + 1;
            kernels::native_quantize_q8_1(xn_ + r1 * N, hq_, (int) N, D1, s);
            head_logits(hq_, D1, s);
            kernels::row_logprobs(logits_, D1, (int) n_vocab_, picks_, c_.top_k, lp_ + r1 * kernels::kLogprobStride, lp_scr_, s);
        }
    }
    pdl.reset();
    return true;
}

// One pass of draft_batch: the blocks of slots out0 .. out0 + count - 1 of the call.  Each pass stages its tokens and
// positions in its own part of the pinned metadata and lands its drafts in its own part of the pinned drafts, so no pass
// waits for the one before it on the host.
bool Dflash2Drafter::draft_pass(const int* sess, const int32_t* anchor, const int64_t* pos, int count, int out0, cudaStream_t s,
                                std::string& err, const kernels::CandidateDraw* draws) {
    const int B = c_.block, D1 = B - 1, RB = B * count;
    if (count < 1 || RB > rows_max_ || count > kernels::kWindowSegsMax || out0 + count > kBatchSlots) {
        err = "dflash2: a batch draft past the drafter's rows";
        return false;
    }
    // the blocks' tokens (the anchor, then the mask token) and positions, one upload
    int32_t* ht = h_meta_ + (size_t) 4 * B * out0;
    int32_t* hp = ht + RB;
    bool pos_ok = true;
    for (int i = 0; i < count; ++i) {
        if (pos[i] < 0 || pos[i] + B > INT_MAX) pos_ok = false;
        // pos_ok gates the unclamped graph path (emit_draft_pass runs with min_pos=0 there), so this
        // read must hold from_mu_ like every other from_ access: a concurrent skip_prompt_gap (read
        // worker) or forget_before (slot checkpoint) can raise from_[sess] for the same session.
        { std::lock_guard<std::mutex> guard(from_mu_);
          if (from_[(size_t) sess[i]] > 0 && pos[i] - c_.window < from_[(size_t) sess[i]]) pos_ok = false; }
        for (int t = 0; t < B; ++t) {
            ht[i * B + t] = t == 0 ? anchor[i] : c_.mask_id;
            int32_t* p3 = hp + (size_t) (i * B + t) * 3;
            p3[0] = p3[1] = p3[2] = (int32_t) (pos[i] + t);
        }
    }
    bool launched_graph = false;
    if (df_batch_graph_on_ && pos_ok && topk_scr_ != nullptr) {
        std::vector<int> key;
        key.reserve((size_t) count + 1);
        key.push_back(out0);
        for (int i = 0; i < count; ++i) key.push_back(sess[i]);
        BatchGraph* bg = nullptr;
        for (BatchGraph& g : batch_graphs_)
            if (g.key == key) { bg = &g; break; }
        if (bg == nullptr && batch_graphs_.size() < 16) {
            batch_graphs_.push_back(BatchGraph{key, nullptr, false});
            bg = &batch_graphs_.back();
        }
        if (bg != nullptr && bg->exec != nullptr) {
            if (cudaGraphLaunch(bg->exec, s) == cudaSuccess) {
                launched_graph = true;
            } else {
                const cudaError_t le = cudaGetLastError();
                basalt::log::warn("basalt dflash2", "batch draft graph launch failed (%s); falling back to eager",
                                  cudaGetErrorString(le));
                cudaGraphExecDestroy(bg->exec);
                bg->exec = nullptr;
            }
        } else if (!batch_warmed_) {
            batch_warmed_ = true;
        } else if (bg != nullptr && !bg->tried) {
            bg->tried = true;
            size_t vfree = 0, vtot = 0;
            const int64_t min_mb = (int64_t) basalt::core::exp_flag("df_graph_min_mb", 450);
            const bool vram_ok = basalt::core::gpu_mem_info(&vfree, &vtot) == cudaSuccess &&
                                 (min_mb <= 0 || vfree >= (size_t) min_mb * 1048576ull);
            if (!vram_ok) {
                (void) cudaGetLastError();
            } else if (!draft_ok(cudaStreamSynchronize(s), err)) {
                return false;
            } else if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                kernels::pdl_count() = 0;
                const bool emitted = emit_draft_pass(sess, pos, count, out0, true, s, err);
                const long pdl_n = kernels::pdl_count();
                cudaGraph_t graph = nullptr;
                const cudaError_t ce = cudaStreamEndCapture(s, &graph);
                if (!emitted) {
                    if (graph != nullptr) cudaGraphDestroy(graph);
                    return false;
                }
                cudaGraphExec_t exec = nullptr;
                size_t nnodes = 0;
                if (ce == cudaSuccess && graph != nullptr) {
                    (void) cudaGraphGetNodes(graph, nullptr, &nnodes);
                    const cudaError_t ie = cudaGraphInstantiateWithFlags(&exec, graph, 0);
                    cudaGraphDestroy(graph);
                    graph = nullptr;
                    if (ie == cudaSuccess && exec != nullptr && cudaGraphUpload(exec, s) == cudaSuccess) {
                        if (!draft_ok(cudaStreamSynchronize(s), err)) {
                            cudaGraphExecDestroy(exec);
                            return false;
                        }
                        bg->exec = exec;
                        basalt::log::info("basalt dflash2", "captured batch draft graph (count=%d, %zu nodes, %ld PDL)",
                                          count, nnodes, pdl_n);
                        if (cudaGraphLaunch(exec, s) == cudaSuccess) launched_graph = true;
                    } else {
                        (void) cudaGetLastError();
                        if (exec != nullptr) cudaGraphExecDestroy(exec);
                    }
                } else {
                    if (graph != nullptr) cudaGraphDestroy(graph);
                    (void) cudaGetLastError();
                }
            } else {
                (void) cudaGetLastError();
            }
        }
    }
    if (!launched_graph && !emit_draft_pass(sess, pos, count, out0, false, s, err)) return false;
    const kernels::CandidateDraw* d_draws = nullptr;
    if (draws != nullptr) {
        kernels::CandidateDraw* hd = h_draws_ + out0;
        for (int i = 0; i < count; ++i) {
            hd[i] = draws[i];
            bind_draw_bank(hd[i], sess, i, D1, c_.top_k, q_ids_, q_p_);
        }
        if (!draft_ok(cudaMemcpyAsync(d_draws_ + out0, hd, (size_t) count * sizeof(*hd), cudaMemcpyHostToDevice, s), err)) return false;
        d_draws = d_draws_ + out0;
    }
    int32_t* pass_ids = ids_ + (size_t) out0 * (size_t) D1;
    float* pass_conf = conf_ + (size_t) out0 * (size_t) D1;
    kernels::candidate_path_slots(lp_ + (size_t) kernels::kLogprobStride, kernels::kLogprobStride, c_.top_k, selh_ + (size_t) c_.rank,
                                  pred_, succ_, c_.rank, tok_, D1, pass_ids, pass_conf, count, (int64_t) B * kernels::kLogprobStride,
                                  (int64_t) B * c_.rank, B, D1, s, {col_of_, pred_all_, succ_all_}, d_draws);
    if (!draft_ok(cudaMemcpyAsync(h_ids_ + (size_t) out0 * D1, pass_ids, (size_t) count * D1 * 4, cudaMemcpyDeviceToHost, s), err) ||
        !draft_ok(cudaMemcpyAsync(h_conf_ + (size_t) out0 * D1, pass_conf, (size_t) count * D1 * 4, cudaMemcpyDeviceToHost, s), err)) return false;
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: batch draft failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::take_batch(uint64_t gen, int i, cudaStream_t s, int32_t* ids, float* conf, int max_n, int& out_n, std::string& err) {
    out_n = 0;
    if (gen == 0 || gen != launch_gen_ || batch_failed_ || i < 0 || i >= batch_count_) {
        err = "dflash2: unavailable batch draft readback";
        return false;
    }
    if (!batch_synced_) {
        scratch_in_flight_ = false;
        batch_failed_ = !draft_ok(kr_wait_.wait(s), err);
        if (batch_failed_) return false;
        batch_synced_ = true;
    }
    const int D1 = drafts(), n = std::min(D1, max_n);
    std::copy(h_ids_ + (size_t) i * D1, h_ids_ + (size_t) i * D1 + n, ids);
    std::copy(h_conf_ + (size_t) i * D1, h_conf_ + (size_t) i * D1 + n, conf);
    out_n = n;
    return true;
}

bool Dflash2Drafter::take(cudaStream_t s, int32_t* ids, float* conf, int max_n, int& out_n, std::string& err) {
    out_n = 0;
    scratch_in_flight_ = false;
    if (!draft_ok(kr_wait_.wait(s), err)) return false;
    kr_df.collect();
    const int n = std::min(drafts(), max_n);
    std::copy(h_ids_, h_ids_ + n, ids);
    std::copy(h_conf_, h_conf_ + n, conf);
    out_n = n;
    return true;
}

}  // namespace basalt::core
