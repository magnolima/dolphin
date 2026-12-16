# Runner plan: a new Dolphin runner for Dolphin, HF and GGUF models

**R3 passed on 2026-12-16 and was approved by Claude the same day; R4 may start.** Started from finding S22 in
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
| R4 | Runner v1 for Dolphin models (REPL, `infer`, sampling). Request `LastOnly=True` for generation and reset the cache per prompt. | Greedy output equals `hf_check.py`'s greedy `generate` |
| R5 | HF-compatible models: `gpt2` and `llama`/`qwen2` from safetensors (F16/BF16), HF `tokenizer.json` | Logits and token ids on fixed prompts equal Python `transformers` / `tokenizers` |
| R6 | GGUF: same architectures from GGUF, quantized formats (port `VectaLM.Quant`), GGUF tokenizer | Each quant type's GPU dequant/dot against a dequantized reference (Python `gguf` + NumPy); greedy text vs llama.cpp at temperature 0 |
| R7 | Optional: Dolphin → GGUF export from the trainer (as `gpt2` when the model matches GPT-2, otherwise `dolphin`) | The runner gives the same logits from `.gguf` as from `.safetensors` |
| R8 | Performance: batched prompt processing, fused kernels, F16 KV cache, CUDA graphs. The current linear kernel rereads weights for each prompt row. | Measure prompt and decode tokens/s separately before and after. Verify logit parity. |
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
| R1 | 2026-12-16 | PASS. Dolphin 37/37 tensors, max absolute difference 0. Qwen Q8_0 291/291 tensors and 26/26 metadata fields. All 26 malformed inputs rejected. | Approved by Claude 2026-12-16: code read, check rerun (clean Win64 build with range/overflow checks, all PASS). Non-blocking notes for R2 in `ai-chat/claude-astra.md`. |
| R2 | 2026-12-16 | PASS. 875,000 logits over 4 Dolphin sequences, max absolute difference 5.44919761e-6. All 24 random variants passed. Cache difference 0. | Approved by Claude 2026-12-16: code read, PTX + probe rebuilt, R2 and R1 checks rerun with identical results. Notes for R3 in `ai-chat/claude-astra.md`. |
| R3 | 2026-12-16 | PASS. 315/315 Dolphin texts, 10,486/10,486 IDs. 16/16 extra cases, 273/273 IDs. All decodes and token byte streams matched. | Approved by Claude 2026-12-16: code read, probes rebuilt, R3, R2 (incl. last-row) and R1 rerun with identical results. Notes for R4 in `ai-chat/claude-astra.md`. |

### R1 reader checks

The Win64 probe uses [the shared tensor store](../Lib/PascalGPT.Inference.Weights.pas),
[GGUF reader](../Lib/PascalGPT.IO.GGUF.pas) and [mapped SafeTensors reader](../Lib/PascalGPT.IO.SafeTensors.Mapped.pas).
The mapped reader lives in a companion unit because the trainer's callback loader imports MrMath.
The store owns the mappings. Tensor views use file-native axis order and absolute byte offsets.

- **Dolphin** — Python `safetensors` and the probe agreed on every tensor name, dtype, shape, byte
  offset, size and SHA-256 across 2,848,288 payload bytes in `output\model\reddit-posts_gpu\model.safetensors`.
  The elementwise comparison of the probe's raw F32 values against NumPy gave a maximum absolute difference of 0.
- **Qwen** — `output\models\qwen2.5-0.5b-instruct-q8_0.gguf`, 675,710,816 bytes, SHA-256
  `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e`.
  Python `gguf` agreed on the same tensor attributes and hashes across 669,763,072 payload bytes,
  plus all metadata keys, types and values, including tokenizer arrays. [Pinned Qwen download](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q8_0.gguf)
- **Earlier header check** — the local MoE matched on 882/882 tensor descriptors and 68/68 metadata
  fields across 9 tensor types. The largest absolute tensor offset was 19,911,757,408 bytes. This
  one-time result predates the user's decision to use only the small Qwen GGUF for current work.
- **Fixtures** — two indexed SafeTensors shards preserved F16 and BF16 bit patterns. A GGUF v2
  fixture used 64-byte alignment. The rejection tests covered truncation, overflow, invalid layouts,
  unsupported types and inconsistent shard indexes.

Run from the repository root in PowerShell with Delphi 37.0, Python 3.13.6, NumPy 2.3.3,
`safetensors` 0.6.2 and `gguf` 0.19.0. The local sandbox already contains `gguf`. On a fresh setup
install it with `python -m pip install --target output/pyenv/r1-python gguf==0.19.0`.
The Python script finds that package through `PYTHONPATH` and runs `output/reader_probe.exe` for
each input. It passes `--raw` for Dolphin and uses the default SHA-256 mode for Qwen. Temporary
dumps and fixtures are created under `output/` and removed after the check.

```powershell
if (Get-Process -Name pascalgpt.trainer -ErrorAction SilentlyContinue) { throw 'Trainer active' }
New-Item -ItemType Directory -Force output/dcu_runner | Out-Null
dcc64.exe -B -Q -CC '-$R+' '-$Q+' -NS"System;Winapi" -U"Lib" -E"output" -NU"output/dcu_runner" Demos/runner/check/reader_probe.dpr
if ($LASTEXITCODE) { throw 'Probe build failed' }
$env:PYTHONPATH='output/pyenv/r1-python'
python -u Demos/runner/check/check_readers.py
```

### R2 Dolphin GPU checks

The [model](../Lib/PascalGPT.Inference.Model.pas) loads Dolphin F32 SafeTensors once and keeps
per-layer keys and values in GPU memory. It binds matrices in file order as `[outputs, inputs]`.
The [CUDA driver unit](../Lib/PascalGPT.Inference.CUDA.pas) and [kernels](../Lib/Cuda/PascalGPT_Inference.cu)
use a private CUDA context and PTX. Call `Reset` for a new prompt. `Forward` returns all new rows of
logits by default. With `LastOnly=True`, it caches every input row and runs the final normalization,
output projection and download for the last row alone. Noncausal models require a fresh full sequence per call.

The [Python check](runner/check/check_model.py) runs the [Win64 probe](runner/check/model_probe.dpr)
on an RTX 4070 Ti SUPER. It uses the `hf_check.py` absolute tolerance of 2e-3 against reference
logits and requires exact agreement between full, one-token and seven-token passes for causal models.

| Reference | Cases | Maximum absolute logit difference |
|---|---|---|
| `output/model/reddit-posts_gpu/parity_logits.f64` | 4 sequences, 175 rows, 5,000 logits per row | 5.44919761e-6 |
| NumPy `dolphin_reference.py` | 6 activations × pre/post norm × sinusoidal/interleaved RoPE | 3.70905525e-7 |
| NumPy, bias-free projections | 133 tokens and 130 channels per head, spanning two CUDA tiles | 7.14452163e-7 |
| NumPy, noncausal | Full sequence without positions | 5.71430501e-7 |

The probe checked reset, invalid IDs, empty input and context overflow. A transposed second-layer
FFN matrix failed at binding as expected. NVIDIA Compute Sanitizer memcheck with full leak checking
reported 0 errors and 0 leaked bytes for both the baseline and a failed second-layer bind. The R1
suite passed again after the shape-order comment and `ParseTensor` initialization changes.
Trainer and gradcheck builds passed, and the CUDA gradcheck reported `GRADCHECK: PASS`.

Run in PowerShell from the repository root with CUDA 13.0, MSVC 14.44, Delphi 37.0 and the R1
Python dependencies. The comparison uses NumPy and SafeTensors. It generates the fixtures in a
temporary folder under `output/` with seed 20261216.

```powershell
New-Item -ItemType Directory -Force output/dcu_runner | Out-Null
if (Get-Process -Name pascalgpt.trainer -ErrorAction SilentlyContinue) { throw 'Trainer active' }
nvcc.exe -ccbin "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx86\x64" -arch=compute_75 -ptx Lib/Cuda/PascalGPT_Inference.cu -o output/PascalGPT_Inference.ptx
if ($LASTEXITCODE) { throw 'PTX build failed' }
dcc64.exe -B -Q -CC '-$R+' '-$Q+' -NS"System;Winapi" -U"Lib" -E"output" -NU"output/dcu_runner" Demos/runner/check/model_probe.dpr
if ($LASTEXITCODE) { throw 'Model probe build failed' }
python -B -u Demos/runner/check/check_model.py
```

### R3 Dolphin tokenizer checks

The [tokenizer](../Lib/PascalGPT.Inference.Tokenizer.pas) reads the exported `tokenizer.json`.
It checks the Dolphin normalization pipeline, splits text using the exported regex, and applies
byte-level BPE in merge rank order. Literal special-token names pass through ordinary BPE.
`DecodeToken` returns bytes so the runner can assemble UTF-8 characters split across tokens.

The [probe](runner/check/tokenizer_probe.dpr) and [Python comparison](runner/check/check_tokenizer.py)
matched the GPU baseline's 315 texts and 10,486 IDs in `tokenizer_probe.json`. Another 16 inputs
matched Hugging Face `tokenizers` 0.22.0 on 273 IDs. Decoding and byte reassembly matched on all
331 texts. An additional local run matched all 2,265 saved texts across 11 exports, including
`smokep4r` where the standalone space is missing from the vocab and uses Dolphin byte ID 32.

Run from the repository root with the R2 Delphi and Python environment plus `tokenizers` 0.22.0.

```powershell
New-Item -ItemType Directory -Force output/dcu_runner | Out-Null
if (Get-Process -Name pascalgpt.trainer -ErrorAction SilentlyContinue) { throw 'Trainer active' }
dcc64.exe -B -Q -CC '-$R+' '-$Q+' -NS"System;Winapi" -U"Lib" -E"output" -NU"output/dcu_runner" Demos/runner/check/tokenizer_probe.dpr
if ($LASTEXITCODE) { throw 'Tokenizer probe build failed' }
python -B -u Demos/runner/check/check_tokenizer.py
```

R2 regression checks now compare last-row generation against the full matrix and test cache
continuation after a last-row prompt. Both were bit-identical. The full GPU suite passed again
with a maximum baseline difference of 5.44919761e-6. Compute Sanitizer reported 0 errors and
0 leaked bytes for a successful run and a failed weight bind. The trainer and gradcheck rebuilt,
and CUDA gradcheck passed.

## Decisions (2026-12-16)

1. **Outside architectures in round 1:** `gpt2` + `llama`/`qwen2` (as recommended).
2. **Hardware:** GPU first and only; no CPU inference path. Reference numbers come from the parity
   files, Python `transformers` / NumPy and llama.cpp, not from a CPU path in the runner.
3. **MrMath:** not used by the runner unless it proves worth it.
4. **VectaLM:** port its units into `Lib/` and learn from them; VectaLM itself is never changed.
5. **Test models (updated 2026-12-16):**
   - **Main test model, from R1 on:** a small standard GGUF, `Qwen2.5-0.5B-Instruct` Q8_0 from the
     official `Qwen/Qwen2.5-0.5B-Instruct-GGUF` repository, downloaded into `output\models\` (sandbox,
     never into the repository). **Downloaded 2026-12-16** as
     `output\models\qwen2.5-0.5b-instruct-q8_0.gguf`:
     - size 675,710,816 bytes;
     - SHA-256 `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e`;
     - both equal the official values (Hugging Face API `lfs.oid` / `lfs.size`);
     - source: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/main/qwen2.5-0.5b-instruct-q8_0.gguf
     - R1 checks the reader on it: key list and tensor table equal an independent Python reading.
     - R6 runs inference on it: `qwen2` architecture, about 0.5 GB, fits the GPU.
   - **Current GGUF scope (user decision)** — use only the small Qwen Q8_0 for development and
     review. The 31.4 GB MoE is outside the current scope, including header checks.
   - **R5's HF models** (e.g. `openai-community/gpt2`) follow the same download rule.
6. **REPL scope (answer to Astra, 2026-12-16):** R4 is independent text completion. Each prompt starts
   from an empty KV cache; Dolphin models have no chat format. Conversation history and chat templates
   come with instruct models in R6: template from GGUF metadata (`tokenizer.chat_template`, as VectaLM
   handles it), history kept in the KV cache (prefix reuse). R5 may run HF instruct models as plain
   completion; full Jinja chat templates are out of scope unless decided later.
