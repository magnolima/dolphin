# Dolphin migration to a GPT-3-style model format

**Status:** Proposed, 2026-12-16. Begin with G1 below.

## Target

Add an opt-in Dolphin architecture with alternating full and sliding-window causal attention. Keep the Dolphin bundle built on `model.safetensors`, `config.json`, and `tokenizer.json`. The GPT-3 paper describes a GPT-2-derived architecture with alternating full and locally banded attention and a 2,048-token context. This plan adopts that attention pattern for Dolphin-trained models. OpenAI checkpoint import, GPT-3-scale training, and GGUF export are outside the initial migration. [Brown et al., §2.1 and Table 2.1](https://arxiv.org/abs/2005.14165)

Today Dolphin exports a custom Hugging Face model with `model_type: pascalgpt`, its own tensor names and tokenizer, and a separate language-model head. Its position modes include sinusoidal encoding and interleaved RoPE. The runner plan calls this architecture `dolphin` and handles stock Hugging Face `gpt2` independently. Keep both loader paths available during rollout. See [the runner plan](Demos/PLAN_RUNNER.md) and [the trainer review](Demos/PLAN_REVIEW.md).

If the migration is driven by a third-party checkpoint, identify its repository, revision, license, and tensor layout in G1. GPT-Neo 125M is a candidate for a separate import adapter. Its config and attention semantics provide an external reference for that adapter. [GPT-Neo documentation](https://huggingface.co/docs/transformers/model_doc/gpt_neo), [125M checkpoint config](https://huggingface.co/EleutherAI/gpt-neo-125m/blob/main/config.json)

## Proposed model contract

| Area | Initial contract |
|---|---|
| Architecture | Use a distinct model identifier and explicit schema version in `config.json`. Require causal pre-norm blocks with LayerNorm and GELU. Reuse Dolphin's projections, biases, untied output head, and tokenizer. Keep the first preset's existing position mode fixed and record it explicitly. |
| Attention | Store one `global` or `local` entry per layer and a local window width `W` in tokens. The preset alternates from `global` at layer 0. A local query at position `q` can see keys `k` where `0 <= q - k < W`, including itself. Both modes also enforce padding and sequence boundaries. |
| Validation | Require a schedule of exactly `NumLayers` entries and `1 <= W <= MaxSeqLength` for local layers. Reject unsupported versions, invalid fields, and mismatched or missing tensors before allocating GPU buffers. Fail explicitly if the consumer lacks support for the new architecture. |
| Storage | Reuse the existing tensor names and shapes for attention-only changes. Put the architecture and schedule in the config and cross-check the architecture identifier and version in SafeTensors metadata. Publish the tokenizer and matching Python model files with the bundle. |
| Context | Start with a small fixture whose context exceeds `W`. Qualify 2,048 tokens after measuring training RAM, inference VRAM, and throughput on the supported hardware. |

## Implementation steps

| Step | Work | Exit check |
|---|---|---|
| G1 | Freeze a small legacy export, its tokenizer and parity probes, and a resumable legacy checkpoint. Choose the first preset, position mode, window, test hardware, and performance budget. Confirm whether an external checkpoint adapter is required. | Legacy export loads and passes `parity_check.py` and `hf_check.py`. Record baseline loss, logits, token IDs, and throughput. |
| G2 | Add the model identity, schedule, and validation to [`TTransformerConfig`](Lib/PascalGPT.Types.pas) and [`PascalGPT.Helper.Configuration`](Lib/PascalGPT.Helper.Configuration.pas). Define the matching Python config. Thread the selected attention mode through model construction and add a direct NumPy reference. | Delphi and Python round-trip the same config. Legacy configs still resolve to their existing behavior. Malformed or unsupported configs fail with a specific error. |
| G3 | Implement the mask in [`PascalGPT.Attention.Training`](Lib/PascalGPT.Attention.Training.pas) and the model's evaluation paths. Apply the same allowed-key rule in forward and backward on CPU and CUDA, including packed batches and activation recomputation. Start with dense masked scores for correctness. | Per-layer traces and logits match the reference. Gradcheck passes for local attention on CPU and CUDA. Tests cover `W=1`, distances `W-1` and `W`, padding, and packed sequence boundaries. |
| G4 | Update [`TPascalGPTModel`](Lib/PascalGPT.Model.pas) export and load, [`TrainerCheckpoint`](Demos/trainer/TrainerCheckpoint.pas), and the [`Python HF model`](Python/hf/modeling_pascalgpt.py). Wire up trainer selection and qualify the finetuner and embedder load paths before enabling the new preset for them. | A CPU and CUDA smoke run each train, interrupt, resume, export, and reload. Change the schedule or tokenizer on a same-shape run and verify that resume is rejected. Check tensor round-trip, logits, loss, tokenizer IDs, padded batches, and HF cached generation. |
| G5 | Extend the GPU-only runner after R2–R4 in the [runner plan](Demos/PLAN_RUNNER.md). Dispatch using model metadata and apply the exact local window during prefill and decode. Start with full KV storage and add eviction for local layers only after parity. Preserve absolute token positions across eviction. | Full-sequence and incremental logits agree through the window boundary, including chunked prefill and cache reset. Greedy token IDs match HF. Legacy `dolphin` and stock `gpt2` pass their inference checks as their runner support lands. |
| G6 | Benchmark peak RAM/VRAM, prefill and decode tokens/s, and feasible training batch sizes at the small context and at 2,048 tokens. Use a windowed CUDA implementation if local layers need lower memory or compute. Audit parameter counts, tensor sizes, and offsets for 64-bit arithmetic before larger presets. | Publish parity and benchmark results. Enable the new preset by default for new runs only after compatibility and agreed resource targets pass. |

## Existing models and rollback

- Keep the legacy preset selectable and keep reading existing Dolphin exports and `dolphin-checkpoint/1` through their legacy paths. Store new runs in their own output and cache directories. Version new training checkpoints and validate model semantics, tokenizer identity, dataset identity, and tensor shapes before resume.
- Offer a separate warm-start path for matching legacy tensors if useful during rollout. Validate tensor names, shapes, and token IDs, then start a new run with its own optimizer and batch position. Attention changes the forward pass even when every weight has the same shape, so warm-start quality requires its own evaluation.
- Roll back by selecting the legacy preset and loading its original export or resuming from its original checkpoint. Verify this using the fixtures saved in G1 before changing the default.
