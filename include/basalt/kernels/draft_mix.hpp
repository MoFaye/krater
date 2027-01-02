// include/basalt/kernels/draft_mix.hpp - gfx11: the block drafter's convolution around a sublayer, one launch.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::draft_mix {

inline constexpr int kIn = 2048, kGroups = 128, kRows = 4 * kGroups;   // the one shape it takes

/// On this card, for this shape.
bool takes(int64_t n_embd, int conv_group, int T);

/// The bytes of a kernel projection as the launch reads it, and that form of one held as Q8 planes (codes, then an FP16
/// scale per 32) or, `scales` null, as BF16 rows.
inline constexpr size_t kWeightBytes = (size_t) kRows * kIn * 2;
void weights(const void* w, const void* scales, void* dst, void* stream);

struct Args {
    const float* x = nullptr;         ///< [T][N] the residual rows
    // the sublayer before, closed first (null: nothing to close, x is taken as it is)
    const float* y = nullptr;         ///< [T][N] its output, convolved and added to x
    const float* y_dyn = nullptr;     ///< [T][kRows] the kernels its own launch wrote (the second half is read)
    const float* y_base = nullptr;    ///< [2 N] the second convolution's base kernel
    float* x_out = nullptr;           ///< [T][N] the new residual rows (not x: a row reads the one before it)
    // the next sublayer, opened
    const float* norm = nullptr;      ///< [N]
    float eps = 0.0f;
    const void* w = nullptr;          ///< weights()
    const float* base = nullptr;      ///< [2 N] the first convolution's base kernel
    float* dyn = nullptr;             ///< [T][kRows]: the second half, for the launch that closes it (not y_dyn)
    void* act = nullptr;              ///< [T][N] BF16, the sublayer's input
};
/// dyn_conv2_add, wgemm::norm_pack, the kernel projection and dyn_conv2_bf16 in one launch, a work group a row (which works
/// the row before out again, so none waits for another).  The norm is theirs bit for bit, the projection rounds differently.
void run(const Args& a, int T, void* stream);

}  // namespace basalt::kernels::draft_mix
