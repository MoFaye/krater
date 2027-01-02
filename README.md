<h1 align="center">Caldera</h1>

<p align="center">
  <a href="https://huggingface.co/collections/yassinsolim/caldera-models"><img src="https://img.shields.io/badge/Hugging%20Face-Caldera%20Models-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000" alt="Hugging Face Caldera Models"></a>
  <a href="https://github.com/yassinsolim/caldera/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/yassinsolim/caldera/ci.yml?branch=main&style=for-the-badge&label=CI" alt="CI Status"></a>
</p>

<p align="center">
  <a href="#will-it-run-on-my-gpu"><img src="https://img.shields.io/badge/GPU-RDNA%204%20%7C%20RDNA%203.5%20%7C%20RDNA%203%20%7C%20RDNA%202-ED1C24?logo=amd" alt="AMD Radeon RDNA 4, RDNA 3.5, RDNA 3, and RDNA 2"></a>
  <a href="#getting-started"><img src="https://img.shields.io/badge/OS-Linux%20%7C%20Windows-0078D4" alt="Linux and Windows"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ea44f" alt="MIT License"></a>
</p>

<p align="center">
  <b><a href="#getting-started">Getting Started</a></b> ·
  <a href="#models">Models</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#will-it-run-on-my-gpu">Hardware</a> ·
  <a href="#documentation">Documentation</a>
</p>

Caldera runs large language models locally on AMD Radeon GPUs in a single, zero-dependency binary. Built on native ROCm/HIP and architecture-tuned WMMA kernels for RDNA 4, RDNA 3.5, RDNA 3, and RDNA 2, it ships with an OpenAI-compatible API server and an embedded web chat UI for Linux and Windows.

<p align="center">
  <img src="docs/img/frontend.gif" alt="Caldera built-in web chat UI" width="800"><br>
  <sub>Built-in web UI at <code>http://127.0.0.1:8080</code> with streaming chat, vision/video input, and OpenAI-compatible API endpoints.</sub>
</p>

---

## Models

Pre-packed `.caldera` and `.basalt` models are available in the **[Caldera Models Hugging Face Collection](https://huggingface.co/collections/yassinsolim/caldera-models)** (and on [@yassinsolim](https://huggingface.co/yassinsolim)). `.caldera` is the default extension, and existing `.basalt` packs remain 100% compatible.

| Model | Params (Active) | Recommended Pack | Min VRAM | Docs | Precision |
| --- | --- | --- | ---: | --- | --- |
| **[Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md)** | 35B (3B MoE) | `STQ-3.000bpw-16GB` / `NVFP4` | 16 / 24 GB | [Model](docs/models/qwen4-35b-a3b.md) | [Quality](docs/precision/qwen4-35b-a3b.md) |
| **[Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md)** | 122B (10B MoE) | `UD-IQ1_S` (hybrid GPU+DRAM) | 16 GB + 36 GB RAM | [Model](docs/models/qwen38-flash-next.md) | [Quality](docs/precision/qwen38-flash-next.md) |
| **[Gemma-4-26B-A4B](docs/models/gemma4.md)** | 26B (4B MoE) | `NVFP4-F8` | 16 GB | [Model](docs/models/gemma4.md) | [Quality](docs/precision/gemma4.md) |
| **[Gemma-4-12B](docs/models/gemma4.md)** | 12B Dense | `F8` | 16 GB | [Model](docs/models/gemma4.md) | [Quality](docs/precision/gemma4.md) |
| **[Qwen3.8-27B](docs/models/qwen38-27b.md)** | 27B Dense | `QUASAR-NVFP4` | 24 GB | [Model](docs/models/qwen38-27b.md) | [Quality](docs/precision/qwen38-27b.md) |
| **[Muse-Glimmer-1.5-30B](docs/models/museglimmer.md)** | 30B Dense | `STQ-3.00bpw` / `NVFP4` | 16 / 24 GB | [Model](docs/models/museglimmer.md) | [Quality](docs/precision/museglimmer.md) |
| **[Inkling-2-Mini](docs/models/inkling2.md)** | MoE | `NVFP4-MX8` | 16 GB | [Model](docs/models/inkling2.md) | [Quality](docs/precision/inkling2.md) |
| **[All Supported Models](docs/models/index.md)** | DeepSeek, GLM, HY4, ERNIE, Qwen 3.6 | Various | - | [Index](docs/models/index.md) | [Index](docs/precision/index.md) |

Supported models handle chat, tool calling, structured JSON, reasoning, and multimodal image/video input (FFmpeg CPU frame decode on HIP; see [docs/running.md#video](docs/running.md#video)). See [docs/model-file.md](docs/model-file.md) for how packs are built and verified.

---

## Benchmarks

Measured on AMD Radeon GPUs with `bin/basalt-bench` (`pp4096` / `pp16384` prompt tok/s, `tg` speculative decode tok/s, Peak VRAM, and Peak host DRAM).

| GPU | Model / Pack | pp4096 | pp16384 | tg (conv / struct) | Peak VRAM | Peak DRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Radeon AI PRO R9700 (32 GB)** | `Qwen4-35B-A3B` (`NVFP4`) | **6,478** | **7,081** | **115 / 320** | 22.86 GiB | 7.76 GiB |
| **Radeon RX 9070 XT (16 GB)** | `Qwen4-35B-A3B` (`STQ 3-bit`) | **4,435** | **6,309** | **159 / 322** | 15.54 GiB | 9.38 GiB |
| **Radeon RX 7900 XTX (24 GB)** | `Qwen4-35B-A3B` (`NVFP4`) | **4,113** | **5,831** | **158 / 336** | 19.77 GiB | 9.05 GiB |
| **Radeon RX 7800 XT (16 GB)** | `Qwen4-35B-A3B` (`STQ 3-bit`) | **2,734** | **3,603** | **131 / 254** | 15.51 GiB | 8.08 GiB |
| **Radeon RX 9060 XT (16 GB)** | `Qwen4-35B-A3B` (`STQ 3-bit`) | **2,301** | **3,236** | **60 / 181** | 15.34 GiB | 8.64 GiB |
| **Ryzen AI 9 HX 370 (890M)** | `Qwen4-35B-A3B` (`STQ 3-bit`) | **439** | **507** | **29 / 57** | UMA | 8.19 GiB |
| **Radeon AI PRO R9700 (32 GB)** | `Qwen3.8-Flash-Next` (`UD-IQ1_S`) | **315** | **403** | **68 / 82** | 29.83 GiB | 20.85 GiB |
| **Radeon RX 7900 XTX (24 GB)** | `Qwen3.8-Flash-Next` (`UD-IQ1_S`) | **383** | **506** | **67 / 83** | 23.97 GiB | 26.44 GiB |
| **Radeon RX 9070 XT (16 GB)** | `Qwen3.8-Flash-Next` (`UD-IQ1_S`) | **267** | **389** | **55 / 70** | 15.91 GiB | 34.93 GiB |

On 16 GB Radeon cards (`RX 9070 XT`, `RX 7800 XT`), `Qwen4-35B-A3B` (`STQ-3.000bpw-16GB`) fits completely in VRAM with only **8.1-9.4 GiB** host DRAM, running **+44% to +67% faster prefill**, **1.7x to 3.7x faster decode**, and **2.6x to 3.0x lower DRAM** than Strata `0.1.83`.

**[All Multi-GPU Benchmarks](docs/benchmarks/index.md)** · [vs Strata](docs/benchmarks/vs-strata.md) · [vs llama.cpp](docs/benchmarks/vs-llamacpp.md) · [Precision & Quality](docs/precision/index.md)

---

## Will It Run on My GPU?

| Status | Family | Targets | Tested Hardware |
| --- | --- | --- | --- |
| **Full Support** | **RDNA 4** | `gfx1201`, `gfx1200` | Radeon AI PRO R9700 (32 GB), RX 9070 XT (16 GB), RX 9060 XT (16 GB) |
| **Full Support** | **RDNA 3** | `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103` | RX 7900 XTX (24 GB), RX 7900 XT (20 GB), RX 7800 XT (16 GB); RX 7600 / 7600 XT (`gfx1102`) and Radeon 780M (`gfx1103`) community-tested |
| **Supported** | **RDNA 3.5** | `gfx1151`, `gfx1150` | Ryzen AI 9 HX 370 / Radeon 890M, Strix Halo (UMA iGPU) |
| **Supported** | **RDNA 2** | `gfx1030` (`gfx1031`, `gfx1032` in `hip-rdna2`) | Radeon PRO V620 (32 GB), RX 6800 / 6800 XT / 6900 XT (`gfx1030`); RX 6700 XT (`gfx1031`) and RX 6600 XT (`gfx1032`) build targets included |

---

## Getting Started

### Linux (ROCm 6.3+ / 7.x / Core SDK 10.x)

Auto-detects your local `gfx*` GPU via `rocminfo` and builds Caldera in one command:

```sh
git clone https://github.com/yassinsolim/caldera.git
cd caldera
./scripts/install.sh
```

Start the server and open **`http://127.0.0.1:8080`** (or point any OpenAI-compatible client at `http://127.0.0.1:8080/v1`):

```sh
./build/bin/basalt serve models/Qwen4-35B-A3B-STQ-3.000bpw-16GB.caldera --port 8080
```

### Windows (AMD HIP SDK)

```powershell
cmake -S . -B build -G Ninja -DBASALT_BACKEND=HIP -DBASALT_MODELS=all -DBASALT_HIP_ARCHES="gfx1201;gfx1100"
cmake --build build --target basalt basalt-bench basalt-device
.\build\bin\basalt.exe serve models\Qwen4-35B-A3B-STQ-3.000bpw-16GB.caldera --port 8080
```

<details>
<summary><b>CMake workflow presets and manual multi-arch builds</b></summary>
<br>

Requires CMake 3.30+, Ninja, and `hipcub`/`rocprim` headers (on Ubuntu 24.04 you can install newer CMake and Ninja without root via `pipx install cmake` and `pipx install ninja`).

Use a CMake workflow preset (`hip-rdna4`, `hip-rdna35`, `hip-rdna3`, `hip-rdna2`, or `hip-all-rdna`):

```sh
cmake --workflow --preset hip-rdna4
```

Or configure manually (pass `-DBASALT_HIP_ARCHES`; `-DAMDGPU_TARGETS` is also accepted as an alias):

```sh
cmake -S . -B build -G Ninja -DBASALT_BACKEND=HIP -DBASALT_MODELS=all -DBASALT_HIP_ARCHES="gfx1201;gfx1200;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1030"
cmake --build build --target basalt basalt-bench basalt-device -j
```

</details>

<details>
<summary><b>Platform notes (RDNA 2, Linux ROCm 7.x, Windows HIP SDK)</b></summary>
<br>

- **RDNA 2 (`gfx1030`, RX 6000) on Linux ROCm:** If weight loading or prompt processing stalls waiting on HIP transfers, launch with `HSA_ENABLE_SDMA=0`. For long-running `serve` workloads, Caldera defaults `GPU_MAX_HW_QUEUES=1` and `GPU_PINNED_MIN_XFER_SIZE=1048576` on `gfx103*` when unset to prevent cross-queue event handoff stalls and KFD userptr reclaim hangs.
- **ROCm 7.x on Linux:** HIP runtimes before 7.14 do not wait for page-table updates on virtual memory maps, which can cause `hipErrorIllegalAddress`. Caldera automatically uses flat allocation on those runtimes (`BASALT_DISABLE_VMM=0` overrides); ROCm 10 (HIP 7.15+) uses virtual memory by default.
- **Windows HIP SDK 7.2.3:** If a source-built `basalt.exe` fails at startup with `hipMalloc` `0xC0000005` or `Couldn't create blit kernels!` (tracked in `ROCm/TheRock#10710`), copy or run `basalt.exe` from inside `%HIP_PATH%\bin`.
- **Process commit on Windows:** Caldera defaults `GPU_RESOURCE_CACHE_SIZE=256` (MiB) when unset so long-prompt buffers are returned to Windows promptly instead of holding process commit.

</details>

---

## Good to Know

- **Built for 16 GB Radeon cards:** `Qwen4-35B-A3B` (`STQ-3.000bpw-16GB`) fits completely in 16 GB VRAM with only 8-9 GiB host DRAM, avoiding heavy CPU-RAM expert thrashing.
- **Architecture-tuned HIP kernels:** Native RDNA 4 FP8/FP4 WMMA prefill, RDNA 3 adaptive WMMA tiling and quantized KV attention, and RDNA 2 `v_dot2_f32_f16` GEMMs + direct LDS FlashAttention.
- **Speculative decode without quality loss:** Fast multi-token speculative verification keeps outputs exact while boosting conversational and code/structured generation throughput.
- **Single binary, zero runtime dependencies:** Built-in web chat UI, OpenAI-compatible `/v1` API, vision & video support, and multi-slot serving out of the box.
- **Private and local:** Everything runs on your machine. Connect coding tools, chat clients, or scripts to `http://127.0.0.1:8080/v1`.

---

## Documentation

| Guide | What It Covers |
| --- | --- |
| [Building Caldera](docs/building.md) | CMake flags, ROCm/HIP setup, presets, cross-arch builds |
| [Running & API](docs/running.md) | CLI flags, serving options, OpenAI API, vision & video |
| [Platforms](docs/platforms.md) | Linux ROCm, Windows HIP SDK, RDNA 2/3/3.5/4 specifics |
| [Multi-GPU Benchmarks](docs/benchmarks/index.md) | Full GPU tables, [vs Strata](docs/benchmarks/vs-strata.md), [vs llama.cpp](docs/benchmarks/vs-llamacpp.md) |
| [Precision & Quality](docs/precision/index.md) | Per-model accuracy and quantization verification |
| [Model Files](docs/model-file.md) | `.caldera` and `.basalt` container format and packing |
| [About & Community](docs/about.md) | Project background, [Community](docs/community.md), [Contributing](CONTRIBUTING.md), [Security](SECURITY.md) |

---

## Contributing

Bug reports, GPU test reports (especially RDNA 2, RDNA 3.5, and Windows HIP), and kernel PRs are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and [GitHub Discussions](https://github.com/yassinsolim/caldera/discussions).

## Credits & License

Caldera is forked from **[Basalt](https://github.com/jesdga95/basalt)** (MIT) and builds on the open-source local inference community: **[Strata](https://github.com/Niko1221/Strata)** (MIT), **[Infernix](https://github.com/Wallawalla47/Infernix)** (Apache-2.0), **[ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT), and **[NInfer](https://github.com/Neroued/ninfer)** (Apache-2.0). See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) for full notices.

Open source under the **[MIT License](LICENSE)**.
