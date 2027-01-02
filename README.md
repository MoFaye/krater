<p align="center">
  <img src="docs/krater/banner.svg" width="880" alt="Krater: local LLM inference engine for AMD Radeon RX 7900 XTX. Qwen4-35B-A3B: 374 tok/s generation, 8,182 tok/s prompt. Mistral 5 Nano 95B: 165 tok/s generation, 4,662 tok/s prompt. Muse Glimmer 1.5 30B: 149 tok/s generation, 1,617 tok/s prompt.">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/GPU-RX%207900%20XTX-ED1C24?logo=amd" alt="GPU: RX 7900 XTX">
  <img src="https://img.shields.io/badge/OS-Windows%2011-0078D4" alt="OS: Windows 11">
  <img src="https://img.shields.io/badge/ROCm-7.10.0-555555" alt="ROCm 7.10.0">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
</p>

<p align="center">
  <b><a href="#quick-start">Quick start</a></b> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#models">Models</a> ·
  <a href="#api">API</a> ·
  <a href="#documentation">Documentation</a>
</p>

Krater is a local inference engine and OpenAI- and Anthropic-compatible server for large language models, optimized for the AMD Radeon RX 7900 XTX (RDNA 3, `gfx1100`). It runs Qwen4-35B-A3B, Mistral 5 Nano 95B and Muse Glimmer 1.5 30B with native HIP/WMMA kernels, 3.5- to 4-bit weights, speculative decoding, image input and up to 256K context.

Forked from [Caldera](https://github.com/yassinsolim/caldera), the AMD port of [Basalt](https://github.com/jesdga95/basalt).

<p align="center">
  <a href="docs/krater/demo.mp4"><img src="docs/krater/demo.jpg" alt="Krater and llama.cpp generating the same program side by side" width="760"></a>
</p>

> [!NOTE]
> This project is provided as is and is not actively maintained. Linux support covers only the RX 7900 XTX. For other Radeon GPUs, use [Caldera](https://github.com/yassinsolim/caldera).

## Features

- **Native RDNA 3 kernels:** WMMA implementations of attention, dense layers (NVFP4 and STQ-Trellis PAIR1), experts, output head and vision encoder.
- **Speculative decoding:** tuned DFlash 2 and MTP/EAGLE-3 drafters, enabled by default. Sampling keeps the target model's distribution.
- **Hybrid GPU and CPU inference:** the 95B Mistral 5 Nano runs on a 24 GB card with 64 GB of system RAM.
- **OpenAI and Anthropic APIs:** streaming, tool calls, reasoning levels and images, plus a built-in web chat.
- **Conversation cache:** long chats continue without being processed again, even after a restart.
- **Scripted setup:** builds the engine, downloads the models and verifies them by SHA-256. On Windows, the toolchain is installed into the repository folder.

## Benchmarks

RX 7900 XTX, Ryzen 7 9800X3D, 64 GB DDR5-6400, Windows 11, single request, 128K context. Prompt speed and time to first token (TTFT) are measured with a prompt of about 25K tokens.

| Model | Engine | Generation (tok/s) | Prompt (tok/s) | TTFT |
| --- | --- | ---: | ---: | ---: |
| Qwen4-35B-A3B | **Krater** | **374** | **8,182** | **3.1 s** |
| | llama.cpp | 145 | 3,077 | 8.7 s |
| Mistral 5 Nano 95B-A7B | **Krater** | **165** | **4,662** | **5.2 s** |
| | llama.cpp | 34 | 800 | 31.8 s |
| Muse Glimmer 1.5 30B (NVFP4) | **Krater** | **149** | **1,617** | **14.9 s** |
| | llama.cpp | 73 ¹ | 1,012 ² | 24.9 s ² |
| Muse Glimmer 1.5 30B STQ (3.50 bpw) | **Krater** | **142** | **1,536** | **15.6 s** |
| Muse Glimmer 1.5 30B Heretic (NVFP4) | **Krater** | **152** | **1,616** | **14.9 s** |

Krater was measured with `krater\bench.py`: Qwen4 and Mistral 5 Nano on January 1, 2027, Muse Glimmer STQ on January 2, 2027, and both Muse Glimmer NVFP4 packs on December 30, 2026. The llama.cpp figures are from earlier in December 2026. Quantization formats differ between the engines for Qwen4 and Muse Glimmer, which may account for part of the difference.

¹ Measured with the Heretic model on a different set of tasks, so it cannot be divided into the Krater figure. On that set, an earlier Krater version reached 108 tok/s (1.5x).<br>
² Measured with the Heretic model, which has the same architecture and size.

With speculative decoding, generation speed depends on how predictable the output is. Krater by task, in tok/s:

| Task | Qwen4 | Mistral 5 Nano | Muse Glimmer (NVFP4) | Muse Glimmer STQ | Muse Glimmer Heretic |
| --- | ---: | ---: | ---: | ---: | ---: |
| Editing a file | 762 | 215 | 268 | 290 | 285 |
| New code | 463 | 181 | 139 | 139 | 160 |
| JSON | 476 | 168 | 275 | 274 | 294 |
| Reasoning | 296 | 155 | 122 | 111 | 118 |
| Prose | 271 | 136 | 107 | 103 | 107 |

See [benchmarks](docs/krater/benchmarks.md) for formats, settings, run-to-run ranges, quality checks and the comparison with Caldera.

## Architecture

Most of Krater's changes replace kernels translated from CUDA with `gfx1100` versions that use WMMA and fit the card's cache sizes. Chains of small kernels are merged, because launching a kernel is expensive on Windows. The full list is in [changes from Caldera](docs/krater/changes.md).

### STQ-Trellis (PAIR1) on RDNA 3

STQ packs store weights after a Hadamard-128 rotation as trellis codes, selected block by block with a Viterbi search. For Muse Glimmer, this lowers the KL divergence from BF16 with fewer bits than NVFP4, but every weight has to be decoded during the matrix product. RDNA 3 has no FP8 WMMA, so the prompt path previously emulated it. Krater adds native kernels in [`stq_pair1_g11.cuh`](include/basalt/kernels/stq_pair1_g11.cuh) (`basalt::kernels::stq_g11`).

Muse Glimmer 1.5 30B, both packs on Krater:

| | NVFP4 (Meta) | STQ 3.50 bpw (attention 4.00 bpw) | Difference |
| --- | ---: | ---: | ---: |
| KL divergence from BF16 ³ | 0.0491 | 0.0353 | −28.2% |
| Weights in VRAM | 16.33 GiB | 13.67 GiB | −2.7 GiB |
| Generation, average | 149 tok/s | 142 tok/s | −5% |
| Generation, editing a file | 268 tok/s | 290 tok/s | +8% |
| Prompt, about 25K tokens | 1,617 tok/s | 1,536 tok/s | −5% |

³ From the [pack card](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt), evaluated on 417 conversations.

The smaller weights leave more of the 24 GB for 128K to 256K context, image input and other programs on the desktop. In the benchmark at 128K context, 6.9 GiB of VRAM remained free.

- **Decode (1 to 64 tokens):** wave32 WMMA kernels extract two codewords from each 32-bit window, decode eight interleaved, and exchange values between neighboring lanes with `v_permlane16_b32`. They need no register spills. In microbenchmarks at 64 tokens, they are 30 to 43% faster than the NVFP4 kernels.
- **Prompt:** the matrix product includes its neighboring steps. RMSNorm and the input Hadamard transform form one kernel; the output Hadamard transform, SwiGLU and the next input transform run inside the product. The `gate` product reaches up to 103.4 TFLOPS in microbenchmarks.
- **Reuse:** the kernels contain no model-specific code. Muse Glimmer is currently the only model connected to them; other models with dense projections in the standard PAIR1 layout can call the same decode and prompt kernels.

### Dense, expert and attention kernels

- **NVFP4 (Muse Glimmer):** at load, the matrices are rearranged in place into strips of 16 rows that a kernel reads front to back. Activations are FP16 instead of BF16. This takes about 0.15 s and no additional VRAM afterwards.
- **MXFP4/FP8 (Mistral 5 Nano):** expert down matrices are stored by column, so columns with a zero activation (about five in six) are skipped. Windows of five to eight tokens read each FP8 matrix once, or in two passes that share the cache, with bit-identical results.
- **Attention and KV cache (Qwen4):** RMSNorm, RoPE and the KV store are fused, and prompt attention uses a WMMA kernel (`qsa_prompt_union`). The KV cache is INT8 at 128K and NVFP4 at 256K.
- **Long context (Muse Glimmer):** from 65,536 tokens on, attention splits each row's keys into up to 72 slices, which spreads the work more evenly across the GPU.

### Speculative decoding

| Model | Drafter | Krater's changes |
| --- | --- | --- |
| Qwen4 | DFlash 2 | Weighted average of three public fine-tunes. A single staging buffer halves the VRAM of drafter lane 1 to 68 MiB |
| Mistral 5 Nano | MTP and EAGLE-3 | MTP block blended with an EAGLE-3 fine-tune. `DraftPolicy` takes the share of experts outside VRAM into account when it chooses the draft length |
| Muse Glimmer | DFlash 2 | Drafter weights in the NVFP4 strip layout. Copied text is verified 32 tokens at a time, also inside tool calls, with every token checked against the grammar |

### Hybrid execution and runtime

- **Prompt processing on GPU and CPU:** for Mistral 5 Nano, the work is split by measured cost. The 256K preset reads a prompt of 237K tokens at 3,477 tok/s.
- **Expert cache in fragmented VRAM:** idle VRAM is filled with several smaller blocks instead of one large one. Mistral 5 Nano keeps 986 expert copies in VRAM at 128K context and 957 at 256K.
- **GPU wait on Windows:** a custom wait replaces the 200 µs CPU busy-spin and keeps wake-ups fast.
- **Memory on Windows and Linux:** freed GPU memory is returned immediately on Windows, and HIP runtimes before 7.14 on Linux use flat allocations. See the notes in [quick start](#quick-start).

### Limitations

- Performance is tuned for a single request at a time. Batching works but is not optimized.
- Qwen4 generation is about 20% slower when not all experts fit in VRAM. This is decided when the model loads.
- Mistral 5 Nano at 256K context generates only 70 to 80 tok/s directly after a very long prompt, until its experts are back in VRAM.

More in [known issues](docs/krater/changes.md#known-issues).

## Requirements

- AMD Radeon RX 7900 XTX (24 GB) with a current driver (Adrenalin on Windows)
- Windows 11, or Linux with ROCm
- 64 GB of system RAM
- [Python](https://www.python.org/downloads/) 3.12 or newer (64-bit) and [Git](https://git-scm.com)
- On Windows: [Visual Studio 2022 Build Tools](krater/SETUP.md#1-tools) with the C++ workload
- 15 GB of disk space for the toolchain and build, plus the [models](#models)

Other `gfx1100` cards and smaller amounts of RAM are untested.

## Quick start

### Windows (PowerShell)

```powershell
git clone https://github.com/syntstar/krater.git
cd krater

# Install the ROCm SDK and Python packages into this folder and build the engine
powershell -ExecutionPolicy Bypass -File krater\install.ps1

# Download and prepare a model
.venv\Scripts\python.exe krater\models.py qwen4

# Start the server (stop with krater\stop.ps1, run the same way)
powershell -ExecutionPolicy Bypass -File krater\start.ps1
```

The [setup guide](krater/SETUP.md) covers each step on Windows and troubleshooting.

> **Process commit on Windows:** The HIP runtime keeps freed GPU memory for reuse, and Windows counts it toward the process commit. Krater sets `GPU_RESOURCE_CACHE_SIZE=0` when the variable is unset so long-prompt buffers are released immediately; set the variable to choose another limit (in MiB).

**Coding agents:** open the repository and ask the agent to read [AGENTS.md](AGENTS.md) and set up Krater.

### Linux (ROCm)

Requires ROCm (including `hipcub` and `rocprim` headers), `cmake`, `ninja`, and Python 3.12+:

```bash
git clone https://github.com/syntstar/krater.git
cd krater

# Create .venv, install Python dependencies, and build the engine for gfx1100
./krater/install.sh

# Download and prepare a model
.venv/bin/python krater/models.py qwen4

# Start the server (stop with ./krater/stop.sh)
./krater/start.sh
```

> **ROCm 7.x on Linux:** HIP runtimes before 7.14 do not wait for the page-table update of a virtual memory map, so Krater defaults to flat allocations on them (`BASALT_DISABLE_VMM=0` opts into virtual memory anyway; ROCm 10 / HIP 7.14+ enables it by default).

### First run

Open `http://127.0.0.1:8085` for the web chat. The model loads on the first request. Close other programs that use the GPU before that: Qwen4 reaches full speed only when all of its experts fit in VRAM.

## Models

| Model | `models.py` name | Presets | Pack | Disk space | License |
| --- | --- | --- | --- | ---: | --- |
| Qwen4-35B-A3B | `qwen4` | `qwen4-128k`, `qwen4-256k` | [NVFP4](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) | 35 GB | Apache-2.0 |
| Mistral 5 Nano 95B-A7B | `mistral` | `mistral5-nano-128k`, `mistral5-nano-256k` | [MXFP4](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | 60 GB | [Mistral 5 Ecosystem](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) |
| Muse Glimmer 1.5 30B | `glimmer-official` | `glimmer-official-128k`, `glimmer-official-256k` | [NVFP4](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) | 20 GB | Apache-2.0, [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/blob/main/USAGE_POLICY.md) |
| Muse Glimmer 1.5 30B STQ (lower KL divergence, −2.7 GiB VRAM) | `glimmer-stq` | `glimmer-stq-128k`, `glimmer-stq-256k` | [STQ 3.50 bpw](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) | 16 GB | Apache-2.0, [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/blob/main/USAGE_POLICY.md) |
| Muse Glimmer 1.5 30B Heretic (uncensored) | `glimmer` | `glimmer-128k`, `glimmer-256k` | [NVFP4](https://huggingface.co/L3Digital/Muse-Glimmer-1.5-30B-Heretic-NVFP4-Basalt) | 20 GB | Apache-2.0 |
| Qwen4-35B-A3B Heretic v3 (uncensored) | `qwen4-uncensored` | `qwen4-uncensored-128k`, `qwen4-uncensored-256k` | [NVFP4](https://huggingface.co/Delamain21/Qwen4-35B-A3B-Uncensored-Heretic-v3-NVFP4-Basalt) | 45 GB | Apache-2.0 |

- `models.py` accepts several names at once. Models can also be added later.
- All models support image input.
- The Qwen4 models temporarily need twice the listed disk space during setup.
- `qwen4-128k-busy` is an additional Qwen4 preset that reserves more VRAM for other programs.
- The server loads one model at a time and switches when a request names another preset.

## API

Use any OpenAI-compatible client with the base URL `http://127.0.0.1:8085/v1`, any API key and a preset name as the model:

```powershell
$body = @{ model = "qwen4-128k"; messages = @(@{ role = "user"; content = "Hello" }) } | ConvertTo-Json -Depth 5
(Invoke-RestMethod http://127.0.0.1:8085/v1/chat/completions -Method Post -ContentType "application/json" -Body $body).choices[0].message.content
```

```bash
curl http://127.0.0.1:8085/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen4-128k", "messages": [{"role": "user", "content": "Hello"}]}'
```

The Anthropic Messages API is available at `/v1/messages`. An example configuration for the [pi](https://github.com/earendil-works/pi) coding agent is in [krater/pi-models.example.json](krater/pi-models.example.json).

## Documentation

| Page | Content |
| --- | --- |
| [Setup guide](krater/SETUP.md) | Installation, settings and troubleshooting |
| [Benchmarks](docs/krater/benchmarks.md) | Method, formats and detailed results |
| [Changes from Caldera](docs/krater/changes.md) | Optimizations, fixes and known issues |
| [Configuration](docs/configuration/index.md) | All server and engine options (upstream) |
| [Running and API](docs/running.md) | API reference and features (upstream) |

The other pages in `docs/` are inherited from Caldera and Basalt and may not apply to Krater.

## Credits

- [Caldera](https://github.com/yassinsolim/caldera) (MIT): HIP port and RDNA kernels
- [Basalt](https://github.com/jesdga95/basalt) (MIT): engine, server, `.basalt` format and model packs
- [Strata](https://github.com/Niko1221/Strata) (MIT), [Infernix](https://github.com/Wallawalla47/Infernix) (Apache-2.0), [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0), [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT): code and kernels used by Basalt
- [spark.cu](https://github.com/andginja/spark.cu) (MIT): EAGLE-3 drafter for Mistral 5 Nano
- [Valinor](https://github.com/chaples55/Avalon-TP) (MIT): column layout for Mistral 5 Nano's expert matrices
- DFlash 2 drafters by [dari-ai](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent), [quant-mind](https://huggingface.co/quant-mind/Qwen4-35B-A3B-Dflash2-Uncensored-Agent) and [omkardamame](https://huggingface.co/omkardamame/Qwen4-35B-A3B-DFlash2-v3)
- Model packs by [jesdga](https://huggingface.co/jesdga), [L3Digital](https://huggingface.co/L3Digital), [Delamain21](https://huggingface.co/Delamain21) and [florian862-art](https://huggingface.co/florian862-art)

## License

[MIT](LICENSE). Third-party notices, including the separately licensed Mistral chat template, are in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Models are subject to their own licenses.
