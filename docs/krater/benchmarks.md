# Benchmarks

## Setup

| | |
| --- | --- |
| GPU | Radeon RX 7900 XTX 24 GB, stock settings, Adrenalin 26.12.1 |
| CPU and RAM | Ryzen 7 9800X3D, 64 GB DDR5-6400 |
| System | Windows 11 Pro |
| Date | Krater: January 1–2, 2027 (Qwen4, Mistral 5 Nano, Muse Glimmer STQ) and December 30, 2026 (Muse Glimmer NVFP4). llama.cpp and Caldera: earlier in December 2026 |
| Method | One request at a time, 128K context, timed at the client over the streamed reply |

| Model | Krater | llama.cpp |
| --- | --- | --- |
| Qwen4-35B-A3B | NVFP4, DFlash 2 | UD-IQ4_XS, MTP |
| Mistral 5 Nano 95B-A7B | MXFP4, MTP/EAGLE-3 | MXFP4, no drafter (slower with one) |
| Muse Glimmer 1.5 30B | NVFP4 (official and Heretic) or STQ 3.50 bpw / Attn 4.00 bpw, DFlash 2 | Heretic Q4_K_M, DFlash 2 |

For Qwen4 and Muse Glimmer the quantization formats differ, which may account for part of the difference.

## Generation

| Model | llama.cpp (tok/s) | Krater (tok/s) | Speedup |
| --- | ---: | ---: | ---: |
| Qwen4-35B-A3B | 145 | 374 | 2.6x |
| Mistral 5 Nano 95B-A7B | 34 | 165 | 4.9x |
| Muse Glimmer 1.5 30B | 73 ¹ | 149 | not comparable ¹ |
| Muse Glimmer 1.5 30B STQ (3.50 bpw) | 73 ¹ | 142 | not comparable ¹ |
| Muse Glimmer 1.5 30B Heretic | 73 ¹ | 152 | not comparable ¹ |

The Krater figures are averages over the six tasks in `krater\bench.py`, 400 tokens each, and over runs 2 to 5. The text is sampled, so runs differ: 367 to 381 tok/s for Qwen4, 159 to 168 for Mistral 5 Nano, 142 to 160 for Muse Glimmer NVFP4, 135 to 146 for Muse Glimmer STQ and 144 to 160 for Heretic.

¹ The llama.cpp figure for Muse Glimmer is an average over a separate set of 14 tasks with the Heretic model. On that set, an earlier Krater version reached 108 tok/s (1.5x). It has not been repeated with the current version.

With speculative decoding, speed depends on how predictable the output is. Krater by task, in tok/s:

| Task | Qwen4 | Mistral 5 Nano | Muse Glimmer (NVFP4) | Muse Glimmer STQ | Muse Glimmer Heretic |
| --- | ---: | ---: | ---: | ---: | ---: |
| Editing a file | 762 | 215 | 268 | 290 | 285 |
| New code | 463 | 181 | 139 | 139 | 160 |
| JSON | 476 | 168 | 275 | 274 | 294 |
| Reasoning | 296 | 155 | 122 | 111 | 118 |
| Prose | 271 | 136 | 107 | 103 | 107 |

Qwen4 compared with the other engines:

| Task | llama.cpp (tok/s) | Caldera (tok/s) | Krater (tok/s) |
| --- | ---: | ---: | ---: |
| Editing a file | 219 | 440 | 762 |
| New code | 181 | 300 | 463 |
| JSON | 169 | 330 | 476 |
| Reasoning | 124 | 196 | 296 |
| Prose | 109 | 178 | 271 |

The Caldera figures are from commit `b1a4e80`, the version Krater is based on.

## December 30 update

The previous and the current version, both built from this repository and measured with `krater\bench.py` on the same day. Generation is the average of runs 2 to 5, the prompt has about 25K tokens:

| Model | Generation before (tok/s) | After (tok/s) | Prompt before (tok/s) | After (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Mistral 5 Nano 95B-A7B | 156 | 162 | 4,610 | 4,409 |
| Muse Glimmer 1.5 30B | 116 | 149 | 1,586 | 1,617 |

Mistral 5 Nano reads prompts of this length about 4 % slower (one run each after warm-up), probably because the additional expert copies are released first.

The remaining figures in this section compare development builds of the same code with each change off and on. They use different prompts from `bench.py`, so they cannot be compared with the tables above. Values after ± are standard errors.

Mistral 5 Nano, long prompts. The largest work buffer no longer ends up in system RAM:

| Prompt | Context | Before (tok/s) | After (tok/s) |
| --- | --- | ---: | ---: |
| 122K tokens | 128K | 754 | 4,171 |
| 235K tokens | 256K | 627 | 3,397 |

With the additional expert blocks, Mistral 5 Nano keeps 957 instead of 551 expert copies in VRAM and generates 5.6 % ± 0.9 % faster over 16 mixed tasks (three runs each: 171 to 173 tok/s before, 180 to 183 tok/s after). Prompts of the lengths above are read 1 to 2 % slower with them. In the current version, the server reported 986 copies at 128K context and 957 at 256K.

Muse Glimmer 1.5 30B, official NVFP4 pack, one task each:

| Task | Before (tok/s) | After (tok/s) |
| --- | ---: | ---: |
| Prose | 65 | 79 |
| Code | 160 | 180 |
| Editing a file | 473 | 704 |
| Tool call | 383 | 535 |

The prose and code tasks produced different text after the change. The strip layout alone cut their time per round by about 20 %.

## January 1, 2027 update

Official `krater\bench.py` comparison against the December 30, 2026 baseline (same Windows 11 / RX 7900 XTX setup, runs 2 to 5 average, 100% needle retrieval, zero quality loss):

| Model | Generation Dec 30 (tok/s) | Jan 1 (tok/s) | Prompt Dec 30 (tok/s) | Jan 1 (tok/s) | TTFT |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B (`qwen4-128k`) | 368 | **374** (+1.6%) | 7,286 | **8,182** (+12.3%) | **3.1 s** |
| Mistral 5 Nano 95B-A7B (`mistral5-nano-128k`) | 162 | **165** (+1.9%) | 4,409 | **4,662** (+5.7%) | **5.2 s** |

Additional long-context & KV checks on the same build:

| Preset | Prompt length | Prompt (tok/s) | TTFT | Notes |
| --- | ---: | ---: | ---: | --- |
| `qwen4-128k` (INT8 KV) | 69,574 | 7,846–7,870 | 8.84–8.87 s | 4/4 greedy SHAs bit-exact, 100% needle retrieval |
| `qwen4-nvfp4-128k` (NVFP4 KV) | 26,044 | 8,159–8,190 | 3.18–3.20 s | +600 MiB free VRAM vs INT8 KV; DFlash 2 lane-1 halved to 68 MiB |
| `mistral5-nano-128k` | 24,787 | 4,839–4,850 (server) / 4,683–4,699 (client) | 5.28–5.29 s | Opt-in `BASALT_GDP_FUSED=1` `rows=1` fused GDP 12.5 µs vs 15.2–19.7 µs |
| `glimmer-stq-128k` (STQ 3.50 bpw / Attn 4.00 bpw, Jan 2) | 24,004 | 1,536 (peak 1,538) | 15.62 s | Native `gfx1100` STQ-PAIR1 decode (`141.6 tok/s`, range `135.3–146.1`, warm `STQ60` `T=1` `90 µs` / `T=12` `93–106 µs`, `T=64` 30–43% faster than NVFP4) + fused-input/epilogue prompt (up to `103.4 TFLOPS` on `gate`) + last-layer KV-only slice + `attn_prompt_g11` + striped head/drafter; `13.67 GiB` weights (`6.9 GiB` free VRAM), 5/5 needle retrieval |

## Prompt processing

Prompt of about 25K tokens:

| Model | llama.cpp (tok/s) | Krater (tok/s) | Speedup | TTFT llama.cpp | TTFT Krater |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | 3,077 | 8,182 | 2.7x | 8.7 s | 3.1 s |
| Mistral 5 Nano 95B-A7B | 800 | 4,662 | 5.8x | 31.8 s | 5.2 s |
| Muse Glimmer 1.5 30B | 1,012 ¹ | 1,617 | 1.6x | 24.9 s | 14.9 s |
| Muse Glimmer 1.5 30B STQ (3.50 bpw) | 1,012 ¹ | 1,536 | 1.5x | 24.9 s | 15.6 s |
| Muse Glimmer 1.5 30B Heretic | 1,012 | 1,616 | 1.6x | 24.9 s | 14.9 s |

¹ Measured with the Heretic model, which has the same architecture and size.

Long prompts with Mistral 5 Nano:

| Prompt | Preset | Krater (tok/s) | TTFT |
| --- | --- | ---: | ---: |
| 121,589 tokens | `mistral5-nano-128k` | 4,317 | 28.2 s |
| 236,970 tokens | `mistral5-nano-256k` | 3,477 | 68.1 s |

Caldera `b1a4e80` processes the Qwen4 prompt at 7,196 tok/s.

## Quality

Values after ± are standard errors of the mean difference per token.

- **Qwen4:** the optimized kernels change the loss by +0.0007 ± 0.0009 nats per token over 40K tokens, which is within measurement error. The reference is an earlier build of the same engine; there is no comparison with llama.cpp.
- **Mistral 5 Nano:** KL divergence from llama.cpp is about 0.02.
- **Muse Glimmer:** the strip layout with FP16 activations changes the loss by -0.00001 ± 0.00012 nats per token over 24.5K tokens. The reference is the same build and official NVFP4 pack with the previous plane layout and BF16 activations; there is no comparison with llama.cpp. Generated text can differ from earlier versions because FP16 activations are rounded less than BF16.

## Demo

In the [demo video](demo.mp4), both engines run Qwen4 with the same prompt in real time. Krater generates 9,513 tokens in 21.9 s and llama.cpp 9,288 tokens in 53.7 s.

## Reproducing

```powershell
.venv\Scripts\python.exe krater\bench.py qwen4-128k
```

The script works with any OpenAI-compatible server through `--url`. Close other programs that use the GPU before the model loads. When not all Qwen4 experts fit in VRAM, the server prints a note and generation drops to about 300 tok/s.
