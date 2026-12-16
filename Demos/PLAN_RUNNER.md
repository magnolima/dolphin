# Runner plan: a new Dolphin runner for Dolphin, HF and GGUF models

Status (2026-12-16): **planned, decisions taken** (see the end); next: R1. Started from finding S22 in
`PLAN_REVIEW.md`.

## Direction (decided 2026-12-16)

- **A new runner, written from scratch**, with Dolphin (`Lib/`) as its library. The current
  `Demos/runner` is replaced, not repaired.
- **Formats it loads for inference:**
  - Dolphin's own exports (`model.safetensors` + `config.json` + `tokenizer.json`);
  - HF-compatible models (safetensors + `config.json` + `tokenizer.json`);
  - GGUF files.
- **GGUF loading is learned from VectaLM** (`VectaLM/`, a separate inference-only Delphi engine) and
  improved where needed.
- **Inference runs on the GPU only** (NVIDIA, CUDA). There is no CPU inference path.
- **No MrMath in the runner** unless it proves worth it.
- **VectaLM is a source to port and learn from; it is never changed.** Fixes and improvements live only
  in Dolphin's copies.

## Training engine vs. trained model

Two different things:

- **The trained model** is the export: `model.safetensors` + `config.json` + `tokenizer.json`, the weights
  Dolphin learned. **The runner loads exactly these files.** Running Dolphin's own models is its first job
  (R2–R4).
- **The training engine** is the Delphi class `TPascalGPTModel`, the code that held the weights in memory
  while training them. It is not the runner's engine:
  - it keeps FP64 masters, FP16 copies, gradient buffers and the optimizer layout;
  - it depends on MrMath and on the trainer's SQLite caches;
  - it has no KV cache, so every new token re-runs the whole sequence;
  - it only knows Dolphin's own architecture.

The runner's engine reads the same weights straight from the file onto the GPU, keeps a KV cache, and
knows more than one architecture. The two engines must agree: R2 checks that the runner's logits for a
Dolphin export equal `parity_logits.f64`, which the trainer writes from `TPascalGPTModel`'s own forward
pass.

The training engine can already run inference on its own: the trainer's forward pass is what parity
checks after every run, and `LoadSafetensors` loads an export back correctly (F32, gradcheck 4e). Only
the old runner demo around it was broken (S22).

## What VectaLM brings

| VectaLM unit | What it does | Use in Dolphin |
|---|---|---|
| `VectaLM.GGUF` | GGUF v2/v3 parser, memory-mapped, tensors point into the map | Port as `PascalGPT.IO.GGUF`. Improve: bounds checks on every offset and size, `general.alignment`, clear errors on truncated or unsupported files |
| `VectaLM.Quant` | F16/BF16, Q4_0…Q8_0, Q4_K/Q5_K/Q6_K, IQ4 dequant and dot kernels | Port when GGUF quantized models are in scope. Its own README says the K-quants are not yet validated against llama.cpp: validate them here |
| `VectaLM.Tokenizer` | Byte-level BPE and SentencePiece from GGUF metadata, special tokens, chat templates | Model for the GGUF tokenizer source |
| `VectaLM.Model` | Llama/Qwen forward (RMSNorm, GQA, RoPE, SwiGLU), F16 KV cache, prefix cache, batched prompt | Model for the Llama-family architecture and the KV cache |
| `VectaLM.Sampler` | temperature, top-k, top-p, repeat penalty, seed | Port as is |
| `VectaLM.Cuda`, `cuda/vectalm_kernels.cu` | CUDA driver-API binding, mat-vec and attention kernels (F16 and quantized) | Learn from for R2/R6; Dolphin already has its own CUDA layer (`PascalGPT.CUDA*`, kernels in `Lib/Cuda/*.cu` compiled to PTX), which the runner builds on |
| `VectaLM.Pool` | CPU worker pool | Not needed (GPU only) |

## Design

New units in `Lib/`, free of the training code. They keep plain `Single` arrays and do not use MrMath or
FireDAC; see decision 3.

- `PascalGPT.IO.GGUF`: GGUF reader (from VectaLM).
- `PascalGPT.IO.SafeTensors`: the existing loader, extended with memory mapping, F16/BF16 and
  sharded models (`model.safetensors.index.json`).
- `PascalGPT.Inference.Weights`: one tensor store for every source (name, shape, type, pointer), and
  name mapping per architecture (Dolphin/HF names ↔ GGUF names).
- `PascalGPT.Inference.Tokenizer`: one interface, three sources:
  - Dolphin `tokenizer.json`: byte-level BPE plus Dolphin's normalizer and pre-tokenizer;
  - HF `tokenizer.json`: GPT-2 / Llama 3 / Qwen2 byte-level BPE;
  - GGUF metadata: BPE and SentencePiece.
- `PascalGPT.Inference.Model`: forward pass on the GPU, weights uploaded once, KV cache in GPU memory.
  New kernels as needed: LayerNorm, RMSNorm, the activations, RoPE, attention over the cache, sampling
  helpers. Only the token ids and the final logits cross to the host. Architectures:
  - `dolphin`: the GPT-2-style family Dolphin trains, i.e. LayerNorm with bias, six activations,
    sinusoidal positions or interleaved RoPE, pre/post-norm, biases;
  - `gpt2`;
  - `llama` / `qwen2`.
- `PascalGPT.Inference.Sampler`: from VectaLM.
- `Demos/runner`: rewritten.
  - Command: `runner --model <folder | file.safetensors | file.gguf>`.
  - Modes: REPL and one-shot `infer`, with sampling options.
  - Output: streaming tokens.

## Steps

| Step | Work | Check |
|---|---|---|
| R0 | *Optional, not scheduled:* a minimal runner on `TPascalGPTModel` + `LoadSafetensors` + the exported `tokenizer.json`, no KV cache, no GGUF (about a day). It would run Dolphin models before R4 and serve as a second reference. | Greedy output equals `hf_check.py`'s greedy `generate` |
| R1 | Readers: `PascalGPT.IO.GGUF` (port + hardening), SafeTensors memory mapping and F16/BF16, the tensor store | Every tensor of `model\reddit-posts_gpu\model.safetensors` equals the file read by Python; the tensor list and metadata of a small GGUF (e.g. Qwen2.5-0.5B Q8_0) equal Python `gguf`'s |
| R2 | `dolphin` architecture on the GPU with KV cache, from a Dolphin export (kernels, upload, cache) | Logits of the trainer's probe sequences equal `parity_logits.f64` (as `hf_check.py`); post-norm, RoPE and all activations via random-weight variants (as in Phase 3); token-by-token with cache equals full sequence |
| R3 | Tokenizer from a Dolphin `tokenizer.json` | 315/315 texts of `tokenizer_probe.json` give the same ids |
| R4 | Runner v1 for Dolphin models (REPL, `infer`, sampling) | Greedy output equals `hf_check.py`'s greedy `generate` |
| R5 | HF-compatible models: `gpt2` and `llama`/`qwen2` from safetensors (F16/BF16), HF `tokenizer.json` | Logits and token ids on fixed prompts equal Python `transformers` / `tokenizers` |
| R6 | GGUF: same architectures from GGUF, quantized formats (port `VectaLM.Quant`), GGUF tokenizer | Each quant type's GPU dequant/dot against a dequantized reference (Python `gguf` + NumPy); greedy text vs llama.cpp at temperature 0 |
| R7 | Optional: Dolphin → GGUF export from the trainer (as `gpt2` when the model matches GPT-2, otherwise `dolphin`) | The runner gives the same logits from `.gguf` as from `.safetensors` |
| R8 | Performance: batched prompt processing, fused kernels, F16 KV cache, CUDA graphs; learn from VectaLM's kernels | tok/s measured before and after; logits unchanged |
| R9 | `Demos/finetuner` and `Demos/embedder` (training side, stay on `TPascalGPTModel` with the fixed `LoadSafetensors`): cache-folder and config-override problems as in S22 | Each loads `model\reddit-posts_gpu` and reproduces its probe loss |

R2–R4 give a working runner for Dolphin models. R5 and R6 add the outside formats, each with an
outside reference to check against.

## Working rules (for whoever implements a step)

- **Never touch:** the `backup` folder; the `VectaLM/` folder (read and port only, never edit); the
  patched MrMath (the runner does not use it).
- **Where changes go:** source changes go in `Lib/` and `Demos/` only. New inference units must not use
  the training units (`PascalGPT.Model`, `Training`, `Storage`, FireDAC, MrMath).
- **The trainer must keep working:**
  - after any change to an existing `Lib/` unit, `Demos\trainer\build_trainer.bat` and
    `Demos\gradcheck\build_gradcheck.bat` must build, and `output\gradcheck.exe` must PASS;
  - do not rebuild into `output\` while a training run is active (check that `pascalgpt.trainer.exe` is
    not running), or build elsewhere with `set OUTDIR=...`.
- **`output\` is the sandbox:**
  - `output\model\reddit-posts_cpu`, `output\model\reddit-posts_gpu`, `output\datasets` and
    `output\config.json` are the baselines: read them, do not change them;
  - make copies for experiments.
- **Commits:** nothing is committed unless the user asks.
- **Done means checked:** each step is done when its "Check" column passes, with the numbers written
  under "Step log" below. A step that cannot meet its check stops there and reports why; it does not
  loosen the check.

## Review

Each finished step is reviewed before the next one starts:

- **The diff:**
  - correctness: bounds, sizes, error paths, GPU memory freed;
  - the rules above;
  - no change to training behaviour.
- **The step's check:** re-run where possible.
- **The result:** approved, or a list of required changes, recorded in the step log.

## Step log

| Step | Date | Result (numbers) | Review |
|---|---|---|---|

## Decisions (2026-12-16)

1. **Outside architectures in round 1:** `gpt2` + `llama`/`qwen2` (as recommended).
2. **Hardware:** GPU first and only; no CPU inference path. Reference numbers come from the parity
   files, Python `transformers` / NumPy and llama.cpp, not from a CPU path in the runner.
3. **MrMath:** not used by the runner unless it proves worth it.
4. **VectaLM:** port its units into `Lib/` and learn from them; VectaLM itself is never changed.
