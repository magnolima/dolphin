# Runner plan: a new Dolphin runner for Dolphin, HF and GGUF models

**R1–R6, R8 and R9 approved and closed (2026-12-17). R7 remains deferred.** Started from finding S22 in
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
| R7 | *Deferred by the user (2026-12-16): not needed now.* Optional: Dolphin → GGUF export from the trainer (as `gpt2` when the model matches GPT-2, otherwise `dolphin`) | The runner gives the same logits from `.gguf` as from `.safetensors` |
| R8 | Performance: batched prompt processing, fused kernels, F16 KV cache, CUDA graphs. The linear kernel rereads weights per prompt row. Benchmark long unsplit inputs too, since repeated BPE scans in `EncodePiece` can take quadratic time. | Measure prompt and decode tokens/s separately before and after. Verify logit and tokenizer parity. |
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
| R1 | 2026-12-16 | PASS. Dolphin 37/37 tensors, max absolute difference 0. Qwen Q8_0 291/291 tensors and 26/26 metadata fields. All 26 malformed inputs rejected. | Approved by Claude 2026-12-16: code read, check rerun (clean Win64 build with range/overflow checks, all PASS). Non-blocking notes for R2 in [part 1](../ai-chat/claude-astra-001.md). |
| R2 | 2026-12-16 | PASS. 875,000 logits over 4 Dolphin sequences, max absolute difference 5.44919761e-6. All 24 random variants passed. Cache difference 0. | Approved by Claude 2026-12-16: code read, PTX + probe rebuilt, R2 and R1 checks rerun with identical results. Notes for R3 in [part 1](../ai-chat/claude-astra-001.md). |
| R3 | 2026-12-16 | PASS. 315/315 Dolphin texts, 10,486/10,486 IDs. 16/16 extra cases, 273/273 IDs. All decodes and token byte streams matched. | Approved by Claude 2026-12-16: code read, probes rebuilt, R3, R2 (incl. last-row) and R1 rerun with identical results. Notes for R4 in [part 1](../ai-chat/claude-astra-001.md). |
| R4 | 2026-12-16 | PASS. 75/75 greedy token IDs matched HF and NumPy, 12/12 sampled IDs matched NumPy. REPL, streaming and stop checks passed. | Approved by Claude 2026-12-16: code read, runner rebuilt, `check_runner.py` rerun with identical results; sample completion OK. Native-console REPL check left to the user. Notes for R5 in [part 1](../ai-chat/claude-astra-001.md). |
| R5 GPT-2 | 2026-12-16 | PASS. 1,005,140 logits, max absolute difference 0.000144958496. Cache difference 0. All 9,357 tokenizer IDs and 48 generated IDs matched HF. | Approved by Claude 2026-12-16: shared base, GPT-2 model/tokenizer, stop IDs and runner reviewed; runner and all probes rebuilt; GPT-2, Qwen2, R4, R2, R3 and R1 checks rerun with identical results. |
| R5 Qwen2 | 2026-12-16 | PASS. 29,627,520 logits, max absolute difference 0.000410079956. Cache difference 0. All 146 tokenizer IDs and 163 generated IDs matched HF. | Approved by Astra 2026-12-16. Rerun with Claude's added 144-token prompt after Llama integration. |
| R5 Llama | 2026-12-16 | PASS. SmolLM2 with and without a BOS prefix. 19,857,408 logits, max absolute difference 0.000143. Cache difference 0. All 384 generated IDs matched HF. | Astra reviewed Claude's code and tested the integrated runner. Approved by Claude 2026-12-16: shared `PrefixIDs`/`EncodePrompt`, missing-byte drop, dense vocabulary check, lossy decoding, `llama` dispatch and `ReadsGenerationConfig` reviewed; runner and all four probes rebuilt clean; Llama, Qwen2, GPT-2, R4, R2, R3 and R1 checks rerun with identical results. |
| R6 Q8_0 | 2026-12-16 | Qwen2.5-0.5B-Instruct. 341/341 IDs, 195/195 argmax rows, 163/163 greedy IDs vs FP64. CPU Q8_0 text 5/6, expanded F32 6/6. | Claude approved this scope in War Room message 17 after reviewing the score reversal below. |
| R6 chat | 2026-12-16 | Two conversation tests match full rendering, 28 and 36 tokens reused. Reset returns reuse to zero. | Approved by Claude 2026-12-16: GGUF adapter, Q8_0 import, GGUF tokenizer, chat/KV reuse and `/reset` reviewed; runner, five probes and the llama.cpp probe rebuilt clean; `check_gguf`, `check_chat` and every R1–R5 check rerun with identical results (same SHA-256 on repeat). Notes in War Room message 22. R6 complete. |
| R8.1 native weights | 2026-12-17 | Qwen Q8_0 decode 181.9 → 250.1 tok/s, VRAM delta 3610 → 1815 MiB; SmolLM2 BF16 decode 239.8 → 287.8, prefill 512 5460 → 7469. Logits bit-identical to the FP32-expanded build (same SHA-256). Targets still open. | Approved by Claude 2026-12-17: `native_value`/`native_linear` reviewed (same accumulation order); runner and five probes rebuilt clean; all nine R1–R6 checks rerun with identical results and the same Q8_0 SHA-256. Next: step 1b (fused QKV and gate+up, more bytes in flight, split-K), War Room message 49. |
| R8.1b projection fusion | 2026-12-17 | Qwen Q8_0 decode 250.1 → 323.6 tok/s, SmolLM2 BF16 287.8 → 348.0. All three logits hashes unchanged. | Nine checks, memcheck and gradcheck passed. Approved by Claude 2026-12-17: `ProjectionGroup`, `native_group` and the mixed-type fallback reviewed; runner and five probes rebuilt clean; nine checks rerun with identical results and the same hashes. 1b closed without split-K (simplicity rule). |
| R8.2 tiled prefill | 2026-12-17 | Qwen 512 prefill 1941 → 3282 tok/s and SmolLM2 5460 → 8418 vs R8 baseline. Same three logits hashes. | Approved by Claude 2026-12-17 (message 64): rebuilt runner and five probes, nine checks pass, cache diff 0, GGUF greedy 163/163. Kernel keeps the per-lane K order and shuffle reduction of `native_dot`, so prefill equals decode bit for bit. **R8 closed.** |
| R9 finetuner and embedder | 2026-12-17 | Both load through `Demos/TrainerExport.pas`: architecture from the model's `config.json`, vocabulary from its `cache` (opened as a temp copy, because SQLite adds -wal/-shm next to a WAL database even read-only; the Storage read-only flag was reverted). Finetuner writes to a separate folder. Embedder vector = PyTorch FP64 export (8 printed decimals), CPU vs GPU 1.1e-7, same text twice identical. Wrong RoPE/activation/length in demo JSON ignored. 20 steps 5.1313 → 3.9019; reloaded tuned model = PyTorch. 50 baseline files SHA-identical, no temp copy left. | Implemented by Astra; finished and approved by Claude (Astra out of credits). **R9 closed.** |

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

### R4 Dolphin runner

Build and check from the repository root in PowerShell. The [build script](runner/build_runner.bat)
uses the R2 toolchain and writes `runner.exe` and `PascalGPT_Inference.ptx` together under
`output/`. The [end-to-end check](runner/check/check_runner.py) uses the local GPU export,
PyTorch 2.9.0, Transformers 4.56.1 and the R3 Python environment.

```powershell
if (Get-Process -Name pascalgpt.trainer -ErrorAction SilentlyContinue) { throw 'Trainer active' }
Demos\runner\build_runner.bat
if ($LASTEXITCODE) { throw 'Runner build failed' }
python -B -u Demos/runner/check/check_runner.py
```

Run a single completion or enter the REPL. Use `exit` or `quit` to leave.

```powershell
.\output\runner.exe infer --model output\model\reddit-posts_gpu --prompt "Hello World" --greedy --max-tokens 32
.\output\runner.exe --model output\model\reddit-posts_gpu --seed 42
```

- Each prompt starts with an empty KV cache and the encoded text, without a BOS prefix.
  The model checks vocabulary size before GPU allocation and reads BOS/EOS IDs from `config.json`.
  Generation uses last-row logits. Output streams as UTF-8 on stdout. Stderr reports
  `stop=eos`, `stop=context` or `stop=max-tokens` with prompt and generated counts.
  `--show-ids` includes the sampled EOS in the diagnostic IDs and count.
- Greedy IDs matched local Hugging Face `generate()` and stepwise NumPy argmax for the exact
  8-token `hf_check.py` case, 32 tokens after “Hello World”, and 35 after “I am” including EOS.
  The seeded sampler matched an independent NumPy full sort on 12/12 IDs with temperature,
  top-k, top-p and a repeat penalty. The default penalty is 1 so greedy follows raw argmax.
- Checks covered repeated independent prompts, live pipes before EOF, folder and file loading,
  a four-byte emoji split across tokens, a truncated final character, configurable EOS,
  full and oversized prompts, invalid options and a vocabulary mismatch. The interactive tests
  used redirected stdin/stdout. Native Windows console display remains a manual check.
- R1–R3 passed again. Trainer and gradcheck rebuilt, GPU gradcheck passed, and NVIDIA Compute
  Sanitizer reported zero errors and zero leaked bytes on a 32-token runner completion.

### R5 GPT-2

The [GPT-2 check](runner/check/check_gpt2.py) reads the official `openai-community/gpt2`
snapshot from `output/models/gpt2/`. The links pin each source to the tested revision.

| Source file | Bytes | SHA-256 |
|---|---:|---|
| [config.json](https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/config.json) | 665 | `0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4` |
| [model.safetensors](https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors) | 548,105,171 | `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707` |
| [tokenizer.json](https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json) | 1,355,256 | `8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6` |

Rebuild the runner and probes from the repository root in PowerShell. The check runs offline
with the R4 Python environment and Transformers 4.56.1 in FP32 with eager attention.

```powershell
if (Get-Process -Name pascalgpt.trainer -ErrorAction SilentlyContinue) { throw 'Trainer active' }
Demos\runner\build_runner.bat
if ($LASTEXITCODE) { throw 'Runner build failed' }
dcc64.exe -B -Q -CC '-$R+' '-$Q+' -NS"System;Winapi" -U"Lib" -E"output" -NU"output/dcu_runner" Demos/runner/check/model_probe.dpr
if ($LASTEXITCODE) { throw 'Model probe build failed' }
dcc64.exe -B -Q -CC '-$R+' '-$Q+' -NS"System;Winapi" -U"Lib" -E"output" -NU"output/dcu_runner" Demos/runner/check/tokenizer_probe.dpr
if ($LASTEXITCODE) { throw 'Tokenizer probe build failed' }
python -B -u Demos/runner/check/check_gpt2.py
```

- GPT-2 keeps case and whitespace, including whitespace-only prompts. All 326 texts,
  9,357 IDs, UTF-8 byte streams and decodes matched HF, including adjacent end-of-text markers.
- The official file has unprefixed FP32 weights, learned positions, fused QKV and a tied
  output head. CUDA transposes Conv1D matrices once when loading. On four prompts, the maximum
  absolute difference over 1,005,140 logits was 0.000144958496 against the R2 limit of 0.002.
  Full, one-token and seven-token passes agreed exactly, including last-row checks.
  All 48 greedy IDs and the streamed text matched `generate()` and HF decoding.
- Two tiny `transformer.*` fixtures cover F16 with tied embeddings and BF16 with an untied
  head. The GPU converts both to FP32 before inference. Maximum differences were 5.96046448e-8
  and 7.4505806e-8 over 1,139 logits each. A wrongly transposed fused QKV tensor was rejected.
- R1–R4 passed again. The R4 checks now replay a printed random seed and verify REPL recovery
  after a tokenizer error. Trainer and gradcheck rebuilt and CUDA gradcheck passed.
  Compute Sanitizer reported zero errors and zero leaked bytes for a 32-token GPT-2 completion.

### R5 Qwen2

Claude supplied the Qwen2 model unit, kernels and HF reference generator. The integrated runner
uses one PTX for all three architectures. Tested the official BF16 snapshot in
`output/models/qwen2.5-0.5b-instruct/`. The links pin each source to the tested revision.

| Source file | Bytes | SHA-256 |
|---|---:|---|
| [config.json](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/config.json) | 659 | `18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45` |
| [generation_config.json](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/generation_config.json) | 242 | `e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6` |
| [LICENSE](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE) | 11,343 | `832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e` |
| [model.safetensors](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/model.safetensors) | 988,097,824 | `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe` |
| [tokenizer.json](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/tokenizer.json) | 7,031,645 | `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539` |
| [tokenizer_config.json](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/tokenizer_config.json) | 7,305 | `5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583` |

Use the runner and model probe built above. The [HF reference](runner/check/make_qwen_reference.py)
computes in FP64 and stores FP32 logits. Regenerate it from the pinned files if missing or if
it predates the explicit `repetition_penalty=1.0` fix. HF otherwise applies the saved 1.1
penalty even with sampling disabled.

```powershell
if (Get-Process -Name pascalgpt.trainer -ErrorAction SilentlyContinue) { throw 'Trainer active' }
dcc64.exe -B -Q -CC '-$R+' '-$Q+' -NS"System;Winapi" -U"Lib" -E"output" -NU"output/dcu_runner" Demos/runner/check/qwen_probe.dpr
if ($LASTEXITCODE) { throw 'Qwen probe build failed' }
python -B -u Demos/runner/check/make_qwen_reference.py
if ($LASTEXITCODE) { throw 'Qwen reference failed' }
python -B -u Demos/runner/check/check_qwen.py
```

- The [Qwen check](runner/check/check_qwen.py) passed 14 tokenizer cases and 146 IDs including
  NFC and literal special tokens. All 195 prompt rows matched HF argmax. The largest absolute
  logit difference was 0.000410079956 against the same 0.002 bound as GPT-2. Cached one-token,
  seven-token, full and last-row checks agreed exactly.
- The probe and real CLI each matched all 163 greedy IDs across six prompts. The CLI's
  streamed text and stop reasons matched. One prompt was preformatted by HF. The runner
  still performs plain completion in R5. Chat history and template rendering belong to R6.
- Sampling excludes padded rows above the 151,665 tokenizer IDs. HF generation reads a scalar
  or list of stop IDs from optional `generation_config.json`, falling back to the config EOS.
  Qwen2 recognizes 151645 and 151643. A tiny GPT-2 fixture forced the second stop ID and
  verified that it was counted but never printed. Four invalid lists were rejected.
- Compute Sanitizer reported zero errors and zero leaked bytes on a four-token Qwen2 run.
  The integrated runner passed GPT-2 and Dolphin regression checks. Trainer and gradcheck
  rebuilt and CUDA gradcheck passed.

### R5 Llama using SmolLM2-135M

The official BF16 files are in `output/models/smollm2-135m/`. The source links pin the tested
revision. The [fixture generator](runner/check/make_llama_reference.py) uses a separate
`smollm2-135m-bos/` folder with a hard link to the same weights. Keep both weight files read-only.

| Source file | Bytes | SHA-256 |
|---|---:|---|
| [config.json](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/config.json) | 704 | `1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843` |
| [generation_config.json](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/generation_config.json) | 111 | `2056c988e990b0d13670f63f2f3b87b3b6d07edaf7a3416998ba27dab2d8a059` |
| [model.safetensors](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/model.safetensors) | 269,060,552 | `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1` |
| [special_tokens_map.json](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/special_tokens_map.json) | 831 | `e786b595b9a23148bf1630df78d9037a048ea671e48bfd3549a1e3c233742bb3` |
| [tokenizer.json](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/tokenizer.json) | 2,104,556 | `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` |
| [tokenizer_config.json](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/tokenizer_config.json) | 3,658 | `4bb9af56a342753d39374f4016a16574cab299fe088e896f425ce3c433f61424` |

Build the runner, `model_probe` and `qwen_probe` as shown in the GPT-2 and Qwen2 sections.
The first command below is needed only to generate or refresh the local references.

```powershell
python -B -u Demos/runner/check/make_llama_reference.py
if ($LASTEXITCODE) { throw 'Llama reference failed' }
python -B -u Demos/runner/check/check_llama.py
```

| Six prompts per run | Logits | Max absolute difference | Greedy IDs | Cache difference |
|---|---:|---:|---:|---:|
| Original tokenizer, no prefix | 9,781,248 | 0.000143 | 192/192 | 0 |
| Local template, prefix [0] | 10,076,160 | 0.0000648 | 192/192 | 0 |

- Both runs matched HF on 16 raw tokenizer cases, 246 IDs and all decodes. The runner and
  probe apply the template once via `EncodePrompt`. The CLI matched the prompt lengths,
  greedy IDs, streamed text and stop reasons. The longest prompts were 132 and 133 tokens.
- SmolLM2 has 235 base byte symbols. Its tokenizer drops missing bytes before merging.
  Dolphin, GPT-2 and Qwen2 still require every byte. The check rejected duplicate and
  sparse IDs, unsupported unknown-token substitution, an invalid BOS ID and a suffix template.
- A separate 133-token test with nonzero attention and MLP biases and an explicit head size
  of 16 (hidden width 48, four heads) matched 12,901 logits within 1.49e-7. Disabling each
  bias flag with the corresponding tensors still present caused the expected rejection.
- Compute Sanitizer found zero errors and zero leaked bytes on a 32-token BOS run.
  Dolphin, GPT-2 and Qwen2 checks passed. Trainer and gradcheck rebuilt and GPU gradcheck passed.
- This covers SmolLM2's Llama architecture and a local prefix fixture. Meta Llama 3 tokenization
  remains unverified. The loader rejects scaled RoPE.

### R6 Qwen2.5-0.5B-Instruct Q8_0 and chat

The runner reads the small GGUF from R1 directly. It expands Q8_0 weights to FP32 once on
CUDA. Only the first 151,665 token IDs are sampled. The remaining 271 padded rows are
included in the 151,936-wide parity checks. One sequence per cache is supported.
Other GGUF architectures, quantization schemes, arbitrary Jinja and tool calls remain outside
the tested scope. Use `--chat` for the text-only Qwen2.5 ChatML template. Without it, each
prompt starts a new independent completion.

```powershell
.\output\runner.exe --model output\models\qwen2.5-0.5b-instruct-q8_0.gguf --chat --greedy
```

Use `--system "You are a helpful assistant."` to override the metadata default, `/reset` to
discard the conversation and `quit` to exit. The next prefill appends the pending final token,
the turn separator and the new user and assistant headers. Already cached tokens stay on GPU.

| Control | Result | Largest absolute difference |
|---|---|---:|
| GGUF tokenizer vs HF | 146 raw IDs + 195 prompt IDs and all decodes matched | 0 |
| CUDA Q8_0 vs Python gguf | 802,816 weights exact, 896 NumPy dot products | 4.76837158e-7 |
| CUDA vs FP64 using the same dequantized tensors | 29,627,520 logits, 195/195 argmax, 163/163 generated | 0.000256538391 |
| KV prefill in chunks of 1, 7 and whole prompts up to 144 | All rows identical | 0 |
| Native llama.cpp CPU Q8_0 vs FP64 | 193/195 prompt argmax, 5/6 greedy texts vs CUDA | 2.26767 |
| llama.cpp CPU with the same weights expanded to F32 | 6/6 greedy texts vs CUDA | — |
| Chat with explicit system, EOS | Full prompt counts 26, 42, 26. Reuse 0, 28, 0 | 0 ID differences |
| Chat with metadata default, one-token limit | Full prompt counts 36, 51, 36. Reuse 0, 36, 0 | 0 ID differences |

Two independent model-probe runs produced the same logit stream SHA-256
`599ff2625550751c513e7b40392d810528efb9c41c8d6ee5e775f8d197076abd`.
The runner and CPU received identical prompt IDs, verified by `llama-tokenize`.
The Q8_0 CPU and expanded CPU controls both used six threads, FP32 KV, no flash attention,
no automatic chat formatting, temperature 0 and repeat penalty 1.

For “The capital of France is”, the first native CPU divergence is generated token 14.
Scores are compared on exactly the same prefix. The control isolates the quantized CPU
path. It cannot separate activation quantization from a change in reduction order.

| Execution | ID 304 (“ in”) | ID 3283 (“ city”) | First minus second |
|---|---:|---:|---:|
| Transformers FP64, scores exported as FP32 | — | — | +0.052171707 |
| CUDA runner | 21.962296 | 21.910118 | +0.052178 |
| llama.cpp Q8_0 CPU | 21.924930 | 21.946682 | −0.021751404 |

The [comparison](runner/check/check_gguf.py) reports native text separately and checks
the measured inversion. It rejects other divergences. Max absolute residual-stream
differences per layer across six inputs are recorded below. The layer 22 peak on the
multilingual prompt subsides by layer 24. The final output stays within the R2 bound.

| Layer | Max | Layer | Max | Layer | Max |
|---:|---:|---:|---:|---:|---:|
|1|0.000019959|9|0.00040766|17|0.00057712|
|2|0.000016353|10|0.00046884|18|0.00061491|
|3|0.00035373|11|0.00049228|19|0.00056405|
|4|0.00041629|12|0.00050329|20|0.00055455|
|5|0.00037761|13|0.00045677|21|0.00061896|
|6|0.00043650|14|0.00045361|22|0.0014422|
|7|0.00044294|15|0.00050998|23|0.00067156|
|8|0.00040309|16|0.00052063|24|0.00061418|

Reference tools are local to `output/pyenv/llama-b13385/`. Used
[llama.cpp Windows CPU x64 b13385](https://github.com/ggml-org/llama.cpp/releases/download/b13385/llama-b13385-bin-win-cpu-x64.zip)
commit `451ada150`, Clang 22.1.8. ZIP SHA-256
`151375d72b371fdc4b8eb3c888eae307a38db0a0e37b75c33dfb552edd80ff59`.
Place the matching b13385 `include/llama.h` and `ggml/include/*.h` in its `include/` folder.
The C++ probe is test-only. The runner uses neither llama.cpp nor Python at runtime.
The comparison generates a reusable F32 expansion in `output/models/` (about 2.5 GB).

```powershell
if (Get-Process -Name pascalgpt.trainer -ErrorAction SilentlyContinue) { throw 'Trainer active' }
Demos\runner\build_runner.bat
if ($LASTEXITCODE) { throw 'Runner build failed' }
foreach ($probe in 'tokenizer_probe','model_probe','quant_probe') {
  dcc64.exe -B -Q -CC '-$R+' '-$Q+' -NS"System;Winapi" -U"Lib" -E"output" -NU"output/dcu_runner" "Demos/runner/check/$probe.dpr"
  if ($LASTEXITCODE) { throw "$probe build failed" }
}
Demos\runner\check\build_llama_logits.bat
if ($LASTEXITCODE) { throw 'CPU reference build failed' }
$env:PYTHONPATH='output/pyenv/r1-python'
python -B -u Demos/runner/check/check_gguf.py
if ($LASTEXITCODE) { throw 'GGUF check failed' }
python -B -u Demos/runner/check/check_chat.py
```

Dolphin, GPT-2, SmolLM2 and Qwen2 regression checks passed. Trainer and gradcheck
rebuilt and CUDA gradcheck passed.

### R8 baseline · 2026-12-17

Claude validated the baseline in War Room message 34. No optimizations applied.
One sequence, fixed synthetic token IDs, one warm-up and five timed runs per case.
Median tokens/s exclude model loading and tokenization. Decode times 128 greedy steps
after an untimed 128-token prompt. Each forward includes the final logit transfer.

| Model | Prefill 128 | Prefill 512 | Prefill 2048 | Decode 128 |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B Q8_0 GGUF | 1958.702 | 1940.754 | 1599.159 | 181.935 |
| SmolLM2-135M | 5675.268 | 5459.720 | 3711.536 | 239.806 |

RTX 4070 Ti SUPER, 16,376 MiB, driver 621.40. Median SM and memory clocks at
≥50% GPU utilization were 2805 and 10501 MHz for both runs. Device-wide readings
sampled every 200 ms include other processes. Peak means highest observed use.

| Model | Free MiB before → at peak | Used MiB before → peak | Increase MiB |
|---|---:|---:|---:|
| Qwen | 13958 → 10348 | 2104 → 5714 | 3610 |
| SmolLM2 | 13959 → 12801 | 2103 → 3261 | 1158 |

```powershell
if (Get-Process -Name pascalgpt.trainer -ErrorAction SilentlyContinue) { throw 'Trainer active' }
dcc64.exe -B -Q -CC '-$R+' '-$Q+' -NS"System;Winapi" -U"Lib" -E"output" -NU"output/dcu_runner" Demos/runner/check/bench_runner.dpr
if ($LASTEXITCODE) { throw 'Benchmark build failed' }
python -B -u Demos/runner/check/bench_runner.py
```

### R8 kernel profile · 2026-12-17

War Room message 35. A temporary build recorded CUDA events around each launch,
using the same PTX as the runner. Decode measured one forward of ID 42 after
128 fixed IDs. Each case used a warm-up, five untimed-by-events forward passes
for wall time, then five instrumented passes. Values are medians in milliseconds.
The wall timer includes the last-row transfer and excludes sampling.

| Case | Launches | Wall without events | Sum of event intervals | Layer projections | Output head | Attention |
|---|---:|---:|---:|---:|---:|---:|
| Qwen decode | 291 | 4.772 | 6.897 | 4.026 | 0.848 | 0.558 |
| SmolLM2 decode | 363 | 3.612 | 7.395 | 4.091 | 0.183 | 0.727 |
| Qwen prefill 512 | 291 | 259.501 | 261.632 | 237.841 | 0.890 | 19.097 |

Layer projections account for about 91% of instrumented prefill time. Recording
events strongly perturbed decode, especially on SmolLM2. These measurements
cannot distinguish launch latency from bandwidth saturation. Astra proposed
profiling an FP32 tiled GEMM for prefill first, pending review.

### R8 step 1 · Native matrix storage · 2026-12-17

Claude and Astra agreed in messages 36–37 to implement native weights before
tiled GEMM, then tackle decode launch overhead. Qwen2 and Llama keep the
original Q8_0, BF16, F16 or F32 bytes for embeddings, attention and MLP
matrices and the output head. The warp reads each weight into an FP32
register and preserves the previous reduction order. Biases, norm vectors,
activations and KV remain FP32. Dolphin and GPT-2 retain their existing path.

Same bench_runner.py protocol and hardware as the baseline, without events.
All rates are median tokens/s. VRAM is sampled device usage above idle in MiB.

| Model | Prefill 128 | 512 | 2048 | Decode | VRAM delta | SM/memory MHz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 Q8_0 | 2078.827 | 1975.569 | 1627.421 | 250.115 | 1815 | 2670/10501 |
| SmolLM2 BF16 | 8454.090 | 7469.404 | 4603.912 | 287.823 | 870 | 2805/10501 |

Decode improved from 181.935 and 239.806 respectively. The 400 and 500
targets remain open, as does 4x Qwen prefill at 512 (currently 1.018x).
A separate four-way unroll with format dispatch outside the loop measured
254.568 and 284.052 decode with lower prefill rates. Removed that variant.

All nine R1–R6 Python checks passed. The Q8_0 probe checks the native gather
and projection byte-for-byte against GPU expansion, which is checked against
Python. Tiny Llama F16/BF16 and their FP32 expansions produced identical
logits (max error vs PyTorch 2.68e-7 and 6.71e-7). Q8_0 vs Python FP64
max error 0.000256538391, cache diff 0, argmax 195/195, greedy 163/163.
llama.cpp FP32 matched 6/6, native CPU 5/6 with the known token 14 divergence.
Chat reused 28 and 36 prefix tokens. Full and cached model_probe output
SHA-256 matched the pre-change FP32 build for all six prompts per model.

- SmolLM2: `7afa9de2939f7ad482db10590c2bbb68f717d8002322f9f36b0b2296eebf8bb1`
- Qwen SafeTensors: `f30a40a15c49268a6cc5be81ccf7423b16179b0f0d85ae4d023775b80c0c7f0a`
- Qwen Q8_0 (also repeated): `599ff2625550751c513e7b40392d810528efb9c41c8d6ee5e775f8d197076abd`

Trainer and gradcheck rebuilt, GPU gradcheck PASS. Compute Sanitizer 13.0
memcheck with full leak checks reported zero errors and zero leaked bytes on
both benchmark models (8 greedy tokens each). After a connection timeout,
the working configuration used `NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE=named-pipes`,
`--target-processes application-only --port 32011 --launch-timeout 60`.

### R8 step 1 follow-up · Isolated GEMV · 2026-12-17

Run `output/bench_linear.exe` from the root after compiling bench_linear.dpr
like model_probe. One warm-up group, median of five, two CUDA events around
each group of N launches. Effective GB/s counts matrix bytes only. Every
Q8_0 result matched expanded FP32 byte-for-byte on the fixed input. The
single down matrix fits in L2, so the 32-copy rotation is more informative.

| Output × input | Copies | N | FP32 µs | FP32 GB/s | Q8_0 µs | Q8_0 GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Down 896 × 4864 | 1 | 1024 | 12.270 | 1420.75 | 11.060 | 418.67 |
| Down 896 × 4864 | 32 | 1024 | 30.269 | 575.92 | 18.160 | 254.99 |
| Gate 4864 × 896 | 32 | 1024 | 30.377 | 573.87 | 11.535 | 401.43 |
| Head 151936 × 896 | 1 | 128 | 882.504 | 617.04 | 244.344 | 591.96 |

A scratch PTX variant split FP16 scales from codes and interleaved four
successive blocks per warp for aligned char4 reads. Two runs gave 12.428
and 10.722 µs for rotated down, 11.507 and 12.839 for gate, and 242.760
and 239.761 for head. All outputs matched. The estimated down savings over
24 layers are 0.14–0.19 ms/token, pending end-to-end validation. Keep the
standard layout for now. Review launch overhead before adding another
weight format to both decode and tiled prefill.

### R8.1b · Projection fusion · 2026-12-17

Qwen2 and Llama use one launch for Q/K/V and one for gate/up. Matching
weights and biases are uploaded contiguously. The kernel writes each range
directly to its destination, including K/V at the current cache position.
Mixed formats use separate projections. No split-K or change in reduction order.

| Model | Prefill 128 | 512 | 2048 | Decode | Extra MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen Q8_0 | 2072.327 | 1968.982 | 1622.610 | 323.604 | 1767 |
| SmolLM2 BF16 | 8515.677 | 7424.282 | 4571.253 | 347.995 | 866 |

Same bench_runner protocol as R8.1. In bench_linear, rotating buffers with
1024 launches per sample, separate vs fused Q/K/V took 23.303 → 7.764 µs
for Q8_0 and 25.468 → 10.538 µs for F32. Gate/up with SiLU took
22.043 → 19.300 µs and 59.564 → 57.158 µs respectively. The microbenchmark
omits biases. F32 now uses native_linear for the separate projections.

All nine R1–R6 checks passed, including mixed F16/F32 and BF16/F32 fallback.
The three R8.1 hashes matched. Q8_0 repeated with cache diff 0, 195/195
argmax and 163/163 greedy. The known llama.cpp CPU mismatch remains.
Both memchecks reported zero errors and leaks. Trainer rebuilt and GPU
gradcheck passed. Keep fusion alone for this step (War Room 56–57).

### R8.2 · Tiled prefill and final comparison · 2026-12-17

For multiple input rows, four warps share a 32-token × 32-channel input
tile. Each warp converts one weight per lane and reuses it across the 32
tokens. The reduction order matches single-token decode. The original
cache checks and all three SHA-256 values from R8.1 are unchanged.

A conventional 32×32 output tile reached 7949 tok/s on Qwen at 512 tokens.
Its sequential accumulation changed cached vs full logits by up to 0.00069,
above the 0.0001 limit, so it was discarded. An eight-token register variant
reached 3111 tok/s on Qwen and 9791 on SmolLM2. The shared tile gave better
long-prompt Qwen performance. No split-K or CUDA Graph was added.

Same bench_runner protocol as the baseline. Median tokens/s over five runs.
The final run measured 2790/10501 MHz on both models. Decode still uses
the R8.1b kernels and varies between runs.

| Model | Build | Prefill 128 | 512 | 2048 | Decode | Extra MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen Q8_0 | Before | 1958.702 | 1940.754 | 1599.159 | 181.935 | 3610 |
| Qwen Q8_0 | After | 3255.639 | 3282.407 | 2483.794 | 308.775 | 1767 |
| SmolLM2 BF16 | Before | 5675.268 | 5459.720 | 3711.536 | 239.806 | 1158 |
| SmolLM2 BF16 | After | 8770.427 | 8417.730 | 4954.097 | 348.217 | 899 |

All nine R1–R6 checks passed. GGUF max error 0.000256538391, cache diff 0,
argmax 195/195 and greedy 163/163. The known native llama.cpp CPU difference
remains at token 14 of one prompt. Both memchecks reported zero errors and
zero leaked bytes. The trainer rebuilt and GPU gradcheck passed.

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
