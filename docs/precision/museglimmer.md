# Muse Glimmer 1.5 precision

Where Muse Glimmer 1.5 rounds and how its output compares. Method: the [quality suite](quality-suite.md). Guide:
[Muse Glimmer 1.5](../models/museglimmer.md). Formats: [model file](../model-file/museglimmer.md).

## Where each stage rounds

| Stage | Arithmetic |
| --- | --- |
| Projections, decode | the pack's weights against 16-bit activations, fp32 sums |
| Projections, prompt chunks | the activations by pack and card: [arithmetic](../models/museglimmer.md#arithmetic) |
| Attention, decode on RDNA 3 and 3.5 | products in fp16, scores, softmax and sums in fp32; the output goes to an STQ projection in its input blocks, without a BF16 rounding between |
| Norms, residual | fp32 |

A decoded row's bits depend on nothing beside it: not on the width of the window, and not on the other conversations of a batch
window (`museglimmer_stq_dense_parity`).

## Quality suite

Against Meta's BF16 model, all 417 conversations and 322,164 assistant rows, read through the prompt path and verify windows as a request is.
RX 7900 XT (`gfx1100`), Windows, `--kv fp16`, `--max-context 36864`; conversation-bootstrap error bars. Reference:
`muse-glimmer-1.5-30b/ref_glimmer15_bf16_assistant.safetensors` of
[basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2).

| Pack | KLD mean | KLD median | Top-1 | PPL ratio |
| --- | ---: | ---: | ---: | ---: |
| `Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00` | 0.0357 ± 0.0009 | 0.0012 | 94.26 ± 0.14% | 1.0392 ± 0.0012 |

The other packs, and RDNA 4, have not been measured.

## Decode attention on RDNA 3

An STQ pack's decode attention runs on the matrix units (`attn_g11.cu`), as the NVFP4 pack's does. Against the shared kernel it
replaced there, same pack and rows, paired:

| | Shared kernel | `attn_g11` | Paired difference |
| --- | ---: | ---: | ---: |
| KLD mean | 0.035640 | 0.035656 | +0.000016 ± 0.000006 |
| Top-1 | 94.2604% | 94.2616% | +0.0012 ± 0.0063 points |

Attention and the projection after it against an fp64 reference, random inputs at the model's 32 heads: relative rms error 4.0e-4,
against 2.1e-4 with the shared kernel.
