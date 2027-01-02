# Changes from Caldera

Krater is based on Caldera commit `b1a4e80`.

## Optimizations

- **RDNA 3 kernels:** kernels translated from CUDA are replaced by native `gfx1100` versions that use WMMA and fit the card's cache sizes. This covers attention, dense products, experts, output head and vision encoder.
- **Fewer dispatches:** chains of small kernels are merged, because launching a kernel is expensive on Windows.
- **Drafters:** Qwen4 uses an average of three public DFlash 2 fine-tunes. Mistral 5 Nano uses its MTP block blended with an EAGLE-3 fine-tune. Sampling keeps the target model's distribution.
- **Mistral 5 Nano on GPU and CPU:** expert down matrices are stored by column, so columns with a zero activation (about five in six) are skipped. Prompt processing is split between CPU and GPU by measured cost, and frequently used experts stay in VRAM. Its matrix products take unrounded FP16 inputs where the buffer allows.
- **More Mistral 5 Nano experts in VRAM:** Windows often has no room for one large block when the video memory is fragmented. The idle VRAM is now filled with several smaller blocks, each checked to be on the card. They are released while a prompt is read, which adds 0.1 to 0.3 s to a prompt of more than a few hundred new tokens.
- **Wider matrix kernels for Mistral 5 Nano:** windows of five to eight tokens read each FP8 matrix once, or in two passes that share the cache, with the same results bit for bit.
- **Muse Glimmer weight layout:** at load, the NVFP4 matrices are rearranged in place into strips of 16 rows that a kernel reads front to back, and activations are FP16 instead of BF16. This takes about 0.15 s and no additional VRAM afterwards.
- **Muse Glimmer copy windows:** long stretches of copied text, such as an edited file, are verified 32 tokens at a time, also inside tool calls. Every token is still checked against the grammar.
- **Muse Glimmer at long context:** from 65,536 tokens on, the attention splits a row's keys into up to 72 slices with rounded lengths, which spreads the work more evenly across the GPU. The last slice can be shorter.
- **Qwen4 decode, prefill & NVFP4 KV:** fused post-RMSNorm/head-RMSNorm/RoPE/KV-store, batched SwiGLU+Q8_1 and expert down-reduce, WMMA `qsa_prompt_union` with compile-time `PART` split on `gfx1100`, single-buffer DFlash 2 lane-1 staging (halving lane-1 VRAM to 68 MiB), and direct FP16 WMMA NVFP4 KV attention.
- **Mistral 5 Nano RDNA 3 / RDNA 4 tuning:** off-card expert share prior in `DraftPolicy` for partial GPU/RAM offload, opt-in 4-in-1 fused GDP decode (`BASALT_GDP_FUSED=1` for `rows == 1`: 12.5 µs vs 15.2–19.7 µs on 96-CU `gfx1100`, off by default to preserve bitwise decode identity across solo/speculative/batched/replayed windows), and exact sampled-threshold filtered SDSA indexer for RDNA 4 (`gfx12xx`, keeping hardware FP16 WMMA `idx_scores_wmma_kernel` on RDNA 3).
- **Zero-spin Windows wait & exact UTF-8 prompt sizing:** eliminates the 200 µs CPU busy-spin on Windows while keeping low-latency wake-ups, and caches exact UTF-8 byte lengths for non-ASCII prompts.
- **Native RDNA 3 STQ-Trellis (PAIR1) kernels (`stq_pair1_g11.cuh`):** model-agnostic `gfx1100` wave32 WMMA decode (`T = 1..64`, paired 2-codeword-per-32-bit-window extraction, 8-codeword interleaved inline-asm decoder, neighbor-lane parity unpacking via `v_permlane16_b32`, deferred 4096× scale, balanced 3-way split-K, 0 register spills; warm `STQ60` `T=1` `90 µs` / `T=12` `93–106 µs` matching NVFP4 and `T=64` 30–43% faster than NVFP4) and zero-spill LDS-cached prompt GEMM with fused RMSNorm+Hadamard+normalize input and fused output-Hadamard/SwiGLU/down-input epilogue (`BM = 128/256`, up to `103.4 TFLOPS`, replacing emulated FP8 on RDNA 3), plus last-layer KV-only slice (`qgkv` + `attn_prep`), `attn_prompt_g11`, and NVFP4 striping of the LM head and DFlash 2 drafter on STQ packs (`glimmer-stq`).

## Fixes

- **GPU loss on the first prompt (LiveKernelEvent 141):** registered host memory could alias device addresses in HIP on Windows. See [`host_alias.hpp`](../../include/basalt/gpu/host_alias.hpp).
- **NaN in Qwen4 prompt chunks of 255 to 1023 tokens:** avoided with `FP4_MIN_TOKENS = 64`.
- **Crash in Mistral 5 Nano with several images in one message:** experts could move between GPU and CPU while a prompt was still being read, and the request failed. They now keep their places until the prompt is finished.
- **Slow prompts above about 100K tokens in Mistral 5 Nano:** the largest work buffer could end up in system RAM although the card had room. The chunk size now follows the memory that is really available on the card, with a retry in smaller chunks.
- **Slow wake-ups while waiting for the GPU on Windows:** replaced by a custom wait.
- **Multi-slot sampled DFlash 2 decoding (Basalt #2284):** per-physical-slot proposal banks (`kBatchSlots + 1`) and drawn-row binding prevent cross-slot proposal contamination during concurrent sampled requests, and propagate GPU wait errors cleanly.
- **Stability & platform hardening (Caldera #113, #131, #135, #136, BOM config):** Linux HIP `< 7.14` VMM guard, INT8 KV group-scale overflow/non-finite guard, idle KV slot disk streaming when the RAM tier is off, non-finite count filtering in totals, and UTF-8 BOM config reading.

## Known issues

- Performance is tuned for a single request at a time. Batching works but is not optimized.
- Qwen4 generation is about 20 % slower when not all experts fit in VRAM. This is decided when the model loads, and the server window and the engine log report it.
- Mistral 5 Nano at 256K context generates only 70 to 80 tok/s directly after a very long prompt, until its experts are back in VRAM.
- Without the `.mtp` file beside its pack, Mistral 5 Nano falls back to a slower drafter without a warning.
- The `moe_ffn_parity` test can hang the GPU. It is not registered with CTest.
- Other model families supported by Caldera are included but untested.

## Source code

Most new files are named `krater_*`, `*_g11.*`, `*_mx*` or `mxfp4_*`, and changes in existing files are marked with `Krater` comments. `BASALT_KRATER_*` environment variables disable individual optimizations or print timings. They are intended for development only.

The GPU tests use the first HIP device, which on a Ryzen is often the integrated GPU. Set `HIP_VISIBLE_DEVICES` to the number of the `gfx1100` card (often `1`) before running `ctest`.
