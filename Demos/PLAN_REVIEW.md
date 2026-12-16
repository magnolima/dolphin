# Dolphin review plan: trainer pipeline (corpus → safetensors)

Status (2026-12-15): **Phase 0 DONE** · **Phase 1 DONE** · **Phase 2 DONE** (gradient and optimizer checks PASS in `Demos/gradcheck`; F18–F25 and S17 fixed; new CPU + GPU baselines green) · **Phase 3 DONE** (exports load in transformers; `hf_check.py` PASS incl. tokenizer) · **Phase 4 DONE** (trainer split into stages; F29, F30, S6–S8, S11 fixed; optional MrMath migration left).

The goal of the review is that `Demos/trainer` turns a text corpus into a safetensors model that
(a) contains the network Dolphin actually trained, (b) can be reproduced independently from the
exported files alone, and (c) loads in Hugging Face tooling. Bugs and simplifications are found
by measuring, not just by reading code.

---

## Phase 0: baseline and an independent correctness check — DONE

### What was added

| File | Purpose |
|---|---|
| `Demos/trainer/build_trainer.bat` | CLI build with dcc64 → `output\pascalgpt.trainer.exe` (DCUs in `output\dcu`) |
| `output/run_phase0.bat [cpu\|gpu]` | Unattended training run on `output\datasets\reddit-posts.txt`, then the parity check |
| `Demos/trainer/ParityProbe.pas` | After export, writes Dolphin's own logits/losses for 4 held-out sequences (`parity_probe.json`, `parity_logits.f64`) |
| `Demos/trainer/parity/dolphin_reference.py` | Independent NumPy float64 forward pass built only from `*.safetensors` + `config.json` |
| `Demos/trainer/parity/parity_check.py` | Export audit + forward parity + batched-path check → `parity_report.json` |
| `Demos/trainer/parity/layer_diff.py` | Stage-by-stage diff of probe sequence 0 (`parity_layers.f64`) against the reference: shows the first stage that diverges |
| `Demos/trainer/parity/selftest_reference.py` | Checks the reference against torch primitives (passes at 1e-15) |
| `output/config.json`, `output/config.train.gpu.json` | Baseline config (debug-size model) and the GPU override |

Trainer changes made to run Phase 0 (all in `Demos/trainer`, plus one in `Lib`):
- New flags: `-y` (never prompt: new run, no log server, no LLM optimizer, no final `Readln`), `-resume` (reuse caches without asking), `-h`.
- `DataModule` (MakerAi) is only compiled with `LLMTUNNING`; the shipped `.dpr` did not compile without it.
- The dataset path is normalised (`datasets/x.txt` crashed with `EDirectoryNotFoundException`). The log server and step-1 log now use the dataset name instead of `ParamStr(1)`.
- `pascalgpt.trainer.dproj` now has `..\..\Lib` on its unit search path. Before this, IDE builds took the `PascalGPT.*` units from `E:\DEVELOPER\FONTES\PascalGPT\lib`.
- `Lib/PascalGPT.Helper.Configuration.pas`: `config.json` now records `pascalgpt_use_rope`, `pascalgpt_rope_layout`, `rope_theta`, `pascalgpt_use_absolute_pe`, and the activation the FFN really uses (`TransformerConfig.FFActivation`).

### How to run

```bat
Demos\trainer\build_trainer.bat
output\run_phase0.bat cpu
output\run_phase0.bat gpu
```

Each run leaves `output\model\reddit-posts_<mode>\` (model, logs, `parity_report.json`) and
`output\logs\phase0_<mode>.log`. Please send both logs and both `parity_report.json` files back.

### Smoke-test result (3,000-line slice, CPU config, 70 s)

The pipeline runs end to end, and the parity check already finds three serious problems:

```
forward parity : FAIL  max|dlogit| 6.1, top-1 agreement 0%, loss Dolphin 5.17 vs export 8.43 (~ln 5000)
batched path   : INCONSISTENT  sequence 0 exact (1.8e-15), later sequences off by 3e-2
```

### Full baseline (reddit-posts, CPU config, 23 min, `output\logs\repro_crash.log`)

Train xent 4.76, val xent 4.58. Parity: FAIL (top-1 0%, Dolphin loss 3.6–5.5 vs export ~8.4); batched loss 5.09 vs
4.77 unbatched. Same three problems as the smoke test (F1, F2, F3), so the baseline is established.

---

## Findings register

**C** = confirmed by measurement · **S** = suspected from reading code · **F** = fixed (DONE)

| ID | St. | Area | Finding |
|---|---|---|---|
| F1 | F | Export | **The exported weight matrices were untrained.** Training updates FP64 master copies (`FW64`, `FWQ64..FWO64`, `FW1_64/FW2_64`, `FWeightsDouble`); `SaveSafetensors` read the FP16 `TFP16Matrix`, written only at init (the write-backs were commented out, "sync at checkpoints" was never written). Fixed 2026-12-14: `SyncFP16FromMaster` on every layer + `TPascalGPTModel.SyncFP16FromMaster` (called after training and in `SaveSafetensors`); the export now writes the FP64 masters directly. Smoke parity: top-1 0% -> 100%, |dloss| 4.8 -> <2e-3. |
| F1b | F | Training | **Embeddings never trained.** The optimizer updated `FWeightsDouble`, but the lookup (`RunForwardSequence`) read the FP16 `FWeights`; `GetTrainableTensors` also re-seeded the master from FP16 on every call. Fixed: lookup reads the FP64 master once it exists; the master is seeded once. Smoke val xent 4.88 -> 4.48-4.64. |
| F2 | F | Trainer | **Sequences in a batch attended to each other** (no isolation by default). Fixed 2026-12-15: batch isolation always on (config flag ignored, logged). Batch rows now equal the sequence forwarded alone (1e-15). |
| F3 | F | Trainer | **Packed targets on padded logits**: target t was scored on row t of a padded batch. Fixed: `BuildPaddedBatchTargets` (row i*MaxLen+j, `IGNORE_INDEX` on padding) in the default and micro-batch paths; the probe uses the same function. Trainer loss = unbatched loss exactly. Smoke: train 5.17 -> 4.87, val 4.66 -> 3.88. |
| F4 | F | Build | The `.dpr` only compiled with `LLMTUNNING` defined (the README says it is optional). |
| F5 | F | Build | The library needs a patched MrMath `Matrix.pas` (`Mult/MultT1/MultT2` into an existing result). It is not in the repo; the patched file lives in `E:\DEVELOPER\LibDX\MrMath` and the build checks for the patch. **Decision (2026-12-16): Dolphin stays on the patched classic MrMath; no migration to the new upstream MrMath. Any further MrMath change goes into the patched copy and is recorded in `Demos/MRMATH_PATCH.md`.** |
| F6 | F | Build | The IDE project had no search path to `Lib`, so it compiled the private `PascalGPT\lib` copies. |
| F7 | F | Trainer | Forward-slash dataset paths crashed the model-folder creation. |
| F8 | F | Cache | `VerifyCachedEmbeddings` seeded an empty Meta table from an uninitialised record, so the next run reported a bogus cached model (`VocabSize: 1935522743, EmbedDim: 32758`). Answering Y (the Enter default) copied that into `EmbeddingConfig`: 50000-token BPE, 50000x32758 embeddings, AV "write of address 0" (user run, 2026-12-14). Fixed in `PascalGPT.Storage.pas`: clear Meta first, accept only plausible rows. Stale `-wal/-shm` files still survive the reset. |
| F11 | F | Training | Val xent jumped between runs (4.48 .. 10.68) while the probe on the same held-out sequences stayed ~5.2. Cause: F14. After the fix two runs give 4.6595 / 4.6621. Train xent still differs slightly per run because weight init is unseeded (`Seed = -1`). |
| F12 | F | Model | **FFN biases only reached the first token.** `AddBroadcastInplaceGPU` launched the 2D `AddBiasRowKernel`/`AddBiasColKernel` as 1D (grid = rows, block = 128), so `blockIdx.y` was always 0 and only row 0 got `b1`/`b2`; `ElemAddInplaceKernel` (1D over n) got `(H, W)` and added only the first H elements. Same `ElemAddInplace` mistake in `TCUDAMath.AddInplaceDeviceGPU` (GPU residuals, causal mask, attention input grads). Found with the new layer trace (`layer_diff.py`). Fixed 2026-12-15: forward parity PASS, max\|dlogit\| 5e-8. |
| F14 | F | Model | **Validation and generation ran without positional encoding.** `TPascalGPTModel.ForwardWithTokens` (used by `Validate` and `Generation.pas`) took the bare `RunForwardSequence` lookup; training uses `ForwardBatch`, which adds APE. Fixed: `ForwardWithTokens` goes through `ForwardBatch`. |
| F15 | F | GPU | Kernel audit (all 41 launch sites vs `Lib/Cuda/PascalGPT_MathKernels.cu`: param count, order, types, 1D/2D). One more launch bug: `TCUDAMath.MulInplaceDeviceGPU` passed (H, W) to the 1D `ElemMulInplaceKernel` (n) and multiplied only the first H elements (GPU attention backward causal mask). Fixed. Note: `Lib/Cuda/*.ptx` differs from the PTX the trainer loads (`output`, `C:\PascalGPT`) only by two unused 3-bit KV kernels. |
| F16 | F | GPU | GPU forward/inference (`TPascalGPTFeedForward.ForwardGPUOptimized`, used when blocks run with `UseGPU`: generation, probe): it kept its own GPU copies of W1/W2 across calls (refreshed only when `FGPUWeightsDirty`), never added Bias1, and in resident mode kept pointing at the resident weight buffers after `FreeGPUWeights` returned them to the pool. Activations then overwrote the "weights", so the damage depended on sequence length (logits off up to 9). Now delegates to the per-call device path used in training (`ForwardGPU`). Also fixed: `ForwardGPU_WithCache` leaked its uploaded weight/bias buffers. Verified with the probe on the GPU path (`DOLPHIN_PROBE_GPU=1`): forward 3e-6, batched consistent. Note: the attention "GPU" forward matches the reference to 1e-12, so it apparently computes in FP64 on the CPU (performance item for Phase 2). |
| F17 | F | Trainer | The model owns its embedding layer: on a new run it builds its own, while the trainer kept saving its separate pipeline `Embeddings` object (never trained) to `embeddings.db` and `Embeddings.npy`; on resume the model adopted that object and the trainer freed it a second time (`EInvalidPointer` at exit). The safetensors export was unaffected. Fixed: after `TPascalGPTModel.Create` the trainer's `Embeddings` is the model's layer and is freed by the model. Verified: `Embeddings.npy` now matches the exported `embed_tokens` (2e-4, FP16 storage) where it was off by up to 0.4. |
| F18 | F | Backward | (S3) FFN CPU backward took the GELU derivative of the *activated* values GELU(x) instead of x. Fixed: `BackwardWithDetails` recomputes the pre-activation (`Input·W1 + b1`) for `ApplyActivationDerivative`. The GPU backward already used the cached pre-activation. |
| F19 | F | Backward | (S4) `dW2` was scaled by `1/sqrt(2·NumLayers)` on both the CPU and the GPU path. GPT-2 scales the *initialization* of residual projections (still done in `InitializeWeights`), not their gradients. The scale shrank W2 updates and distorted global-norm clipping. Removed from both paths. |
| F20 | F | Precision | `TPascalGPTFeedForward` set `FUseCUDA := IsCudaAvailable`, so every FFN bias add (`AddBroadcastInplace`) went through a float32 GPU upload/add/download, even in CPU training and for tiny matrices. That is slower than the CPU add and broke FP64 precision (finite differences off by ~1e-3). Bias adds now always run on the CPU; the field is gone. |
| F21 | F | Latent | `TPascalGPTAttention.RunForwardPass` freed the attention weights that `ForwardWithDetails` returns from its forward cache, so a following `Backward` read freed memory (`EInvalidPointer`). Nothing in the trainer called it (the block uses `ForwardWithDetails`); fixed anyway. |
| F22 | F | Backward | Same as F19 for attention: `dWo` was scaled by `1/sqrt(2·NumLayers)` (exactly ½ at 2 layers) on the CPU (`BackwardWithDetails`) and GPU (`BackwardGPU`) paths. Removed. |
| F23 | F | Backward | `TLayerNorm.Backward` (CPU) *reset* gamma/beta gradients on every call while `BackwardGPU` and every other layer accumulate. With several backwards per optimizer step (`UseTrueBatch` per-sequence or micro-batches, `GradientAccumulationSteps > 1`) only the last one's LayerNorm gradient survived (gradcheck 3b: rel 0.5–0.9 on all LayerNorm tensors). The default path (`UseTrueBatch: false`, the baselines) runs one backward per step and was not affected. Now accumulates; `ZeroGrad` clears it. |
| F24 | F | Optimizer | Weight decay differed between the optimizers: the CPU one applied it only if the run *started* with decay > 0 (`UseAdamW` fixed at creation, so a per-epoch decay did nothing), the CUDA kernel always applied it. Both decayed biases and LayerNorm gain/bias too. Now one rule for both (`DecayFor`): decoupled AdamW decay on weight matrices only, not on 1-D tensors (as GPT-2/nanoGPT). The baselines use decay 0, so they are not affected. |
| F25 | F | Optimizer | `TPascalGPTModel.InitializeOptimizer` replaced the optimizer without freeing the previous one (and its protected GPU moment buffers). |
| F26 | F | Export | `config.json` gave the special tokens IDs 0–3 (`pad`/`unk`/`bos`/`eos`), but Dolphin's are 256–259 (0–3 are bytes). Generation would have stopped on the wrong token. Now written from `TSpecialToken`. |
| F27 | F | Export | The weights were written as `<dataset>-f32.safetensors`; `from_pretrained` (and the runner and finetuner demos) only load `model.safetensors`. The trainer now writes `model.safetensors`. |
| F28 | F | Export | The tokenizer was exported as `vocab.json`/`merges.txt` from the token database, where whitespace tokens are stored lossily (the space token is an empty string), with no `tokenizer.json`. Not loadable as an HF tokenizer. Replaced by `TBPEProcessor.ExportHFTokenizer` (see Phase 3). |
| F29 | F | Trainer | Resume rebuilt `TransformerConfig` with `TTransformerConfig.Create(...)`, resetting `UsePreNorm`, `UseCausalMask`, `FFInitScale` and `DropoutRate` to defaults and switching a config without positional encoding to RoPE: a resumed post-norm run continued as pre-norm. Now the reloaded config is used as is. Checked: post-norm run interrupted at step 120 and resumed exports `pascalgpt_use_prenorm: false`, parity + `hf_check.py` PASS. |
| F30 | F | Storage | FireDAC trims trailing spaces from strings by default (`FormatOptions.StrsTrim`): the space token was stored as `''`, so after any reload from `tokenization.db` (resume, other programs) token 32 had no bytes: decoding lost every space and the re-exported `tokenizer.json` had no space token (HF dropped all spaces: 4/15 probe texts after a resume). Fixed: `StrsTrim := False` on every connection; reload restores ids 0–255 from their byte value (repairs existing databases). Checked: resumed run 15/15. |
| F31 | F | Storage | Merges were reloaded as one string `token_a|token_b` and split on `|` (also the `SaveMerge` cache key), so any merge whose tokens contain `|` (`' ||'`, `' |='`) was silently dropped after a reload: a resumed run encoded such text differently and exported a tokenizer without those merges. Latent until S20 (the old `\w+` words never produced `|` merges). Fixed: tab separator (always escaped inside a token). Checked: `model\smokeesc` interrupted at step 60 and resumed; the re-exported `tokenizer.json` has all 4,740 merges (25 involve `|`), parity + `hf_check.py` PASS. |
| F32 | F | Model I/O | `LoadSafetensors` could not load what `SaveSafetensors` writes: it copied the file into the FP16 copies only (the FP64 masters the forward pass reads kept their random init), took the exported (transposed) attention matrices untransposed, and failed on the MLP matrices with a shape error. So the runner, finetuner and embedder demos never ran a trained model. Rewritten as the exact inverse of the export: every tensor goes into its FP64 master in place (transposed back, shapes checked), a missing tensor is an error, then the FP16 copies are refreshed. Gradcheck 4e: save → load into a new model → logits equal within 4e-7 (float32 file), CPU and GPU. |
| S22 | S | Runner | Seen while testing F32: the runner demo overwrites the config it loaded with fixed defaults (pre-norm, GELU, no RoPE, APE on), so a post-norm or RoPE model would run wrong, and it stops with "No embeddings found in database" on a trainer export (it predates the per-model cache folder of S9). Not changed; plan in `Demos/PLAN_RUNNER.md` (new inference runner, GGUF). |
| F13 | F | Training | `UseGPUTraining=false` did not force CPU math: it raised `MinFLOPs`, but the demo sets `ForceCUDA`, which bypasses every threshold, so "CPU" runs did every MatMul/Softmax on the GPU in float32 (logit noise up to 0.25 in one run). Fixed: also clear `ForceCUDA`. |
| F9 | F | HF | `Python/tools/modeling_pascalgpt.py` drops 5 non-zero tensors (MLP biases, `lm_head.bias`), has no APE or RoPE, implements post-norm differently, and imports a missing `configuration_pascalgpt`. |
| F10 | F | Export | `config.json` lacked positional-encoding info and wrote the embedding activation instead of the FFN one. |
| S1 | F | Trainer | Resume path replaced the cached vocabulary with an empty one (`Vocabulary := TPascalGPTVocabulary.Create`). Fixed: the cached vocabulary is kept. |
| S2 | F | Trainer | Resume path: startup values (`LNumHeads`, `LNumLayers`, `LEmbedDim`, `LMaxSeqLength`) from the command-line config overwrote the config reloaded from the model folder. Fixed: they follow the reloaded config; the cached VocabSize/Source are kept too (the config only holds the vocabulary target). |
| S3 | F | Backward | FFN CPU backward evaluates `GELUDerivative` on post-activation values (`ApplyActivationDerivative(HiddenActivations)`). Confirmed and fixed as F18. |
| S4 | F | Backward | FFN backward scales `GradW2` by `1/sqrt(2·NumLayers)`: an init trick applied to gradients. Confirmed and fixed as F19 (the same scaling on attention `dWo` is F22). |
| S5 | F | RoPE | In batches, RoPE positions run over the whole concatenation. Harmless now that batches are isolated (F2): RoPE attention scores depend only on relative positions inside a block. Not yet measured with a RoPE config. |
| S6 | F | Tokenizer | `Vocabulary.MinFrequency` from the config was loaded but ignored (the `.dpr` hard-coded 0). Now passed to the BPE build (decision 4); the baseline config sets 0, which is what every baseline used. Checked: MinFrequency 5 stops the BPE at 2,980 tokens on a 1,282-post corpus. |
| S7 | F | Config | Missing `Transformer.EmbedDim`/`MaxSeqLength` defaulted to 128/32; they now default to the Embeddings values (the trainer builds the transformer on the embedding layer's width and context anyway). The two `UseAbsolutePositionalEncoding` flags are kept equal (the embedding layer's decides). |
| S8 | F | Trainer | VRAM estimate: per-sequence mode (`UseTrueBatch`) rightly uses one sequence; the parameter count counted learned position embeddings (positions are sinusoidal) and no biases. Now exact (712,072 for the smoke model, as exported); the configured vocab size makes it an upper bound. |
| S9 | F | Cache | Caches were shared by all datasets in the working folder (that is how F8 crashed); "resume" restored only embeddings and sequences, the transformer restarted from random weights; `OnBatchEnd` was never called, so `SaveEveryNSteps` saved nothing. Fixed per decision 3: caches in `model\<dataset>\cache\` (`TPascalGPTStorage.SetCacheDir`, WAL side files deleted with the DBs); `checkpoint.bin` = all trainable FP64 masters as F32 + JSON header (resume position, dataset path/size/date, model shape), written atomically; saved on interrupt, at epoch end and every N steps (`SaveEveryNSteps`: 0 = auto, 10%/5%/2%/1% of the epoch for <10k/<50k/<100k/larger epochs, min 50; >0 fixed; <0 off); mid-epoch resume (no shuffle in the trainer, so skipping the trained batches is exact); deleted when a run completes. Optimizer moments are not saved (short warm-up after resume). Code: `Demos/trainer/TrainerCheckpoint.pas`, `TPascalGPTModel.SaveCheckpoint/LoadCheckpoint`, trainer `ResumeEpoch/ResumeBatch` + `OnCheckpoint`. Test hook: `DOLPHIN_STOP_AFTER_STEPS=N` acts like Ctrl+C after N steps. |
| S10 | S | Objectives | `FineTune` never loads base weights; SentenceEmbeddings builds BPE from raw JSONL (keys included). Kept (decision 4); the log says FineTune trains from scratch. `PretrainOnly` was identical to `FullModel`: **removed** (2026-12-16) from the enum, the trainer, README/WIKI and the logserver control panel (which also wrote `FullMode`, an unknown value, now `FullModel`); a config that still names it runs as `FullModel`. |
| S11 | F | Dataset | CSV files were read one physical line at a time: a quoted post spanning lines became several examples (and broke the column split); the delimiter was always `,`, even for `.tsv`. Now a record continues while a quote is open, and the delimiter is `,`/`;`/tab from the header (tab for `.tsv`). Checked on a `;` slice of reddit-posts: 1,282 examples (595 multi-line) = Python's `csv`. `.txt` corpora stay line-based, so the baseline is unchanged. |
| S12 | F | Precision | Question was: what still loads from the FP16 copies? Answer: training, resume (`checkpoint.bin`, F32 of the FP64 masters) and export all use the FP64 masters; the FP16 copies are only refreshed from them. The one reader was `TPascalGPTModel.LoadSafetensors` (runner, finetuner, embedder demos), and it was broken, see F32. |
| S13 | F | GPU | GPU-resident mode: the AdamW kernel updated only the GPU copies; nothing read `IsCPUDirty`, so every CPU-side read (embedding lookup, LayerNorm, biases) saw the initial weights for the whole run. GPU smoke before: train xent 5.30 vs 4.87 on CPU. Fixed: `TPascalGPTModel.UpdateWeights` calls the new `SyncDirtyWeightsFromGPU` after each optimizer step (downloads dirty tensors into the FP64 masters). After: train 4.86–4.89, val 3.88–3.90, same as CPU; cost about 3 s per epoch on the smoke model (Phase 2: download only tensors that CPU code reads). |
| S14 | F | Trainer | `LRDecayRate` had no effect, for two reasons: the trainer config never read it from `config.json` (only the fine-tuner did), and each epoch start reset the learning rate from `GetEpochConfig`, overwriting the decay applied at the end of the previous epoch. Fixed: read in both config parsers; the epoch's rate is `LR × LRDecayRate^(epoch − first epoch of the active settings)`, computed from the epoch number, so it is also right after a resume. Checked: 3 epochs at 0.5 give 1e-3 / 5e-4 / 2.5e-4, also when resumed in epoch 2. |
| S15 | S | Dataset | `SequenceMode: Truncate` (the baseline config) cuts every example to MaxSeqLength and drops the rest: on reddit-posts at MaxSeqLength 64, 28% of examples are truncated and the mean length falls from 52 to 38 tokens, so about 27% of the corpus tokens are never trained on. `Chunk` mode keeps them (sliding windows). Keep `Truncate` for the baselines so runs stay comparable; consider `Chunk` as the default in Phase 2. **Decision (2026-12-15): keep `Truncate` for the baselines; `Chunk` in a later round.** After S20 the smoke corpus truncates 13.6% of sequences instead of 26%. |
| S16 | F | Trainer | Training order was shuffled once (seed 1337, before the train/val split) and never reshuffled, so multi-epoch runs saw identical batches every epoch. Fixed: `BuildEpochOrder` in `PascalGPT.Training.pas` keeps epoch 1 as is and gives every later epoch its own permutation, seeded from the epoch number only (local xorshift, global `RandSeed` untouched), so mid-epoch resume stays exact. Option `Training.ShuffleEachEpoch` (default true). Checked: per-step losses of epoch 1 vs epoch 3 correlate 0.14 (same order: 0.999); resume in epoch 2 OK, parity + `hf_check.py` PASS. |
| S17 | F | Optimizer | When CUDA was available the model always used `TAdamOptimizerCUDA` (float32), even for CPU training: every step rounded the FP64 masters to float32 and sent every weight and gradient over PCIe and back. Fixed: `InitializeOptimizer(LR, WD, UseCUDA)`, and the trainer passes `UseGPUTraining`; CPU runs use the FP64 `TAdamOptimizer`, rewritten as one fused loop per tensor (it allocated ~7 temporary matrices per tensor per step). |
| S18 | F | API | `TPascalGPTModel.ZeroGradients` did nothing until an optimizer existed. Now clears every gradient itself. Gradcheck 4d checks it on a fresh model and uses it instead of its own loop. |
| S19 | C | Performance | GPU training is barely faster than CPU on the baseline model (2,819 vs ~2,110 tok/s). Each step is only 512 tokens at d=64, so the matmuls (~4M FLOPs) sit at the calibrated GPU threshold (3.8M) and launch/copy overhead dominates. On top of that, `SyncDirtyWeightsFromGPU` (the S13 fix) downloads every weight after each step, although only the embedding table is read on the CPU. A larger model shows the GPU's real speed; downloading only the embedding rows would cut the per-step copy. The step log's `[GPU: … tok/s]` label was printed in CPU runs too; it is now `step:`. **Update 2026-12-16:** the per-step download is small (712k floats = 2.8 MB, well under 1 ms against ~170 ms per 512-token step) and still needed, because at this size nearly every matmul runs on the CPU and reads the FP64 masters. Not worth changing; GPU ≈ CPU here because the model is tiny. Profile on a larger model before touching it. |
| S20 | F | Tokenizer | The BPE never merged the space into the next word: the merges were learned from the `\b\w+\b` words of `ExtractWordsFromText` (no spaces, no punctuation, lowercased with `EnableCaseInsensitive`), while `Encode` splits text with the GPT-2 pattern (`' word'`, `' ...'`). Every space was a token of its own and no merge covered punctuation. Fixed: `TPascalGPTDataset.CountPreTokens` feeds the BPE the encoder's own pre-tokens (case kept); the words DB and `TotalWords` still count `\w+` words. Smoke corpus: 50.0 → 32.9 tokens per sequence (−34%), truncated sequences 26% → 13.6%. Per-token loss is no longer comparable with older runs (train 6.87 / val 6.54 vs 4.88 / 3.86); per sequence the smoke val loss is about 10% worse (tiny corpus, 5000-token vocab, 1 epoch): **the reddit baselines must be rerun**. Old caches still load and keep their old tokenizer. |
| S21 | F | Storage | Token strings in the databases escaped non-printable bytes as `\xNN` but not the backslash itself (`\x41` text would reload as `A`). With the GPT-2 split a token cannot actually contain `\` followed by a letter, so this could not trigger; fixed anyway: `\` is stored as `\x5C`, and `LoadMergesFromDB` also accepts the old raw spelling (old databases load unchanged). `LoadRules` now splits `id=token` on the first `=` only. The live bug in the same code is F31. |

---

## Phases after Phase 0

**Phase 1: make the export the trained model — IN PROGRESS** (exit criteria: `parity_check.py` PASS on CPU and GPU runs)
1. DONE — F1: export the trained FP64 masters, sync FP16 storage after training (also F1b embeddings, F13 CPU dispatch). Smoke parity top-1 0% → 100%.
2. DONE — F12: per-layer trace found the FFN bias kernel launch bug; with F14 (validation without APE) also fixed. Forward parity PASS (5e-8).
3. DONE — F2/F3: isolation always on + padded-layout targets. Batched loss consistent. S5 (RoPE positions over the flattened batch) is harmless under isolation: RoPE scores depend only on relative position within a block.
4. DONE — per-model caches and resume (S1, S2, S9, F17). Tested on smoke: stop at step 120 → `-resume` continues at 121 and completes (val 3.92 vs 3.88 uninterrupted; parity green); completed run, changed dataset and `-y` without `-resume` all start from zero with the reason logged.
5. DONE (smoke) — GPU run (full GPU baseline deferred to the end of Phase 2, see there). `output\config.train.gpu.json` created (`UseGPUTraining: true`; `run_phase0.bat gpu` silently trains on CPU without it). S13 and F16 fixed; GPU smoke fully green with the probe on CPU (default) and on the GPU path (`DOLPHIN_PROBE_GPU=1`; `DOLPHIN_PROBE_TRACE=k` picks the traced sequence for `layer_diff.py`). Full `run_phase0.bat gpu` baseline is for the user to run; move the old `output\model\reddit-posts` aside first.
   Full CPU baseline after the fixes (2026-12-15, `output\model\reddit-posts_cpu`, log `output\logs\phase0_cpu.log`): train xent 3.49 (was 4.76), val 3.14 (was 4.58), parity all green, 22.5 min. Full GPU baseline still to run: `run_phase0.bat gpu`.

**Phase 2: training correctness — DONE** (exit criteria met: finite-difference gradient check < 1e-5 rel. per layer, CPU = GPU, optimizer = reference)
- `Demos/gradcheck` (`build_gradcheck.bat` → `output\gradcheck.exe`, run from `output\`; options `-layers N`, `-lens a,b,c`, `-components`, `-cpu`; exit 0 = PASS). Tiny model through the trainer's own config loader and model class, weights perturbed away from init. Checks:
  0. batch isolation: padded batched loss = token-weighted per-sequence losses, and order-independent (exact);
  1. CPU backward vs central finite differences, every tensor (worst abs ~1e-10); `-components` adds 1b: LayerNorm, FFN, attention and a whole block checked alone (input and parameter gradients);
  2. GPU backward (`BackwardBatchGPU`, float32) vs CPU: ~1e-7 rel per tensor;
  3. `TPascalGPTTrainer.TrainStep` (LR 0) vs CPU: loss and gradients to 1e-15; 3b with `UseTrueBatch` per-sequence backwards; 3c with `UseGPUTraining` (GPU loss + backward): 4e-7;
  4. optimizer, real trainer steps vs an FP64 AdamW reference over 2 steps: AdamW + weight decay, clipping, accumulation of two half batches (CPU FP64: 1e-14), the CUDA kernel (5e-5, float32); 4c global-norm clipping exact.
  PASS at 1–3 layers with mixed lengths (e.g. `-layers 3 -lens 12,3,8,8 -components`) and with `-cpu`.
- Fixed on the way: F18–F25, S17. Smoke after all fixes (CPU, `model\smokep2`): train 4.90 / val 3.89 (before 4.87 / 3.88), parity green. Expect small changes only: Adam normalises each weight's update by its own gradient scale, so the halved W2/Wo gradients (F19/F22) barely changed the updates; F18 (GELU derivative) is the one that changes the training direction.
- Left: new full baselines with the fixed trainer, `run_phase0.bat cpu` and `run_phase0.bat gpu` (the mode is now required). Open items for later: S14 (LRDecayRate), S15 (Chunk mode), S16 (per-epoch reshuffle).

**Phase 3: Hugging Face compatibility — DONE** (exit criteria: `from_pretrained(..., trust_remote_code=True)` loads with no missing/unexpected keys and matches the NumPy reference)
- New `Python/hf/configuration_pascalgpt.py` + `modeling_pascalgpt.py` (replace `Python/tools/modeling_pascalgpt.py`, F9): biases, APE or interleaved RoPE, pre/post-norm, causal + padding mask, KV cache (`DynamicCache`), `generate()`, loss with `labels`. Weight names = Dolphin's export names. `build_trainer.bat` copies them to `output\hf\`; the trainer copies them into every model folder.
- `config.json`: `auto_map`, `tie_word_embeddings: false`, `torch_dtype: float32`, special IDs (F26). Weights as `model.safetensors` (F27).
- Tokenizer (F28): `TBPEProcessor.ExportHFTokenizer` writes `tokenizer.json` (normalizer = Dolphin's `PreprocessText`: trim, collapse whitespace, lowercase A–Z; pre-tokenizer = Dolphin's regex + ByteLevel; BPE with Dolphin's merges in rank order; specials 256–259), plus `vocab.json`, `merges.txt`, `tokenizer_config.json`, `special_tokens_map.json`. `ParityProbe.RunTokenizerProbe` writes `tokenizer_probe.json`: Dolphin's ids for edge cases (case, whitespace, contractions, accents, emoji, NBSP, literal `<EOS>`) and ~300 corpus texts.
- Check: `python Demos\trainer\parity\hf_check.py <model_dir>` (load, logits vs reference and Dolphin, padded batch, KV cache, greedy `generate`, tokenizer ids vs probe). Writes `hf_report.json`.
- Results so far (`model\smokep2` staged with the new config/files): load clean; HF vs reference 6e-15, vs Dolphin 3.9e-7, loss 4e-7; padded batch, KV cache, `generate` PASS. Random-weight variants (RoPE, post-norm, all 6 activations) vs reference ≤ 2e-15. Trainer compiles (scratch build).
- Final check (rebuilt trainer, CPU smoke `model\smokehf2`): parity green; `hf_check.py` PASS: HF vs reference 6e-15, vs Dolphin 2.6e-7, tokenizer 315/315 texts identical. The only tokenizer difference found was a literal `<EOS>` in the text: HF turned it into token 259, Dolphin treats it as text; fixed with `split_special_tokens: true` in `tokenizer_config.json` (user text cannot inject special tokens, as in Dolphin).
- Also fixed: `build_trainer.bat` / `build_gradcheck.bat` exited before their last steps (`echo ... (%RC%)` inside an `if (...)` block closed the block, so `exit /b` always ran; the HF files were never copied).
- New baselines with all Phase 2 fixes (reddit-posts, 1 epoch): CPU train 3.46 / val 3.11 (21:52, ~2,100 tok/s), GPU train 3.45 / val 3.10 (16:15, ~2,800 tok/s), both parity green (was 3.49 / 3.14 before Phase 2). GPU speed: see S19.
- Option for later: export to a stock architecture (GPT-NeoX-like: LayerNorm+GELU+RoPE, needs q/k reordering from interleaved to rotate-half).

**Phase 4: simplification — DONE** (left: optional MrMath migration)
- Decided 2026-12-15 (decision 4 below): remove the LLM optimizer from the trainer demo; keep ChromaDB, the logserver prompt and all objectives (tidy only); S6 honor `Vocabulary.MinFrequency` (baseline config set to 0 to stay comparable); S11 fix the CSV reader for quoted multi-line fields (the `.txt` baseline stays line-based).
- Trainer `.dpr` 1,823 → 1,526 lines, in stages: `ParseCommandLine` → `Main` (`LogConfiguration`, `SetupCUDA` + VRAM check, `TryResumeRun` or `InitNewModel`, `GenerateModelAndTraining` → `TrainingModel` → `ExportTrainedModel`). Removed: LLM optimizer (`DataModule.pas/.dfm`, system prompt; the library hook stays, the runner defines `LLMTUNNING`), shadow copies of the config (`LNumHeads`… that caused S2), `IsHealthDataset`, `SafeMaxSeqLen`, `TestCUDACorrectness`, a no-op `TransformerConfig.Create(TransformerConfig)` call, the DEBUG BPE smoke test (the tokenizer probe covers it), the dead encoding conversion in the logserver launcher. `InitNewModel` now returns failure (a too-small corpus used to go on and build a model on nil embeddings).
- Fixed on the way: F29 (resume reset the architecture), F30 (space token lost in the databases), S6, S7, S8, S11. Recorded: S20, S21.
- 2026-12-16: S18 and S12 closed (F32: `LoadSafetensors` rewritten, gradcheck 4d/4e PASS); S10: `PretrainOnly` removed; S19 closed (not worth changing); new S22 (runner demo).
- New baselines (S20 tokenizer, S14/S16 irrelevant at 1 epoch): CPU `model\reddit-posts_cpu` train 5.15 / val 4.66, 19:00, ~2,370 tok/s, parity green; 30.5 tokens/sequence (was 38), 14.3% truncated (was 28%). Per-token loss is not comparable with the old 3.46 / 3.11; per sequence scaled to the whole text both are ≈162 nats: same quality, 12% more of the corpus trained on, 13% faster. GPU `model\reddit-posts_gpu` (2026-12-16): train 5.15 / val 4.66 (CPU 5.146 / 4.661), 13:48 (CPU 19:00, old GPU 16:15), parity green (GPU vs CPU-recomputed 2e-11); `hf_check.py` PASS on both (315/315). `output\run_phase0.bat` now uses `-cpu` / `-gpu`.
- Trainer switches `-cpu` / `-gpu` (override `Training.UseGPUTraining`, also on resume); `build_trainer.bat` accepts a preset `OUTDIR` (build elsewhere while a run uses `output\pascalgpt.trainer.exe`).
- Then: S14 (LR decay never applied), S16 (per-epoch reshuffle); S15 decided (Truncate for baselines). Next: new reddit CPU/GPU baselines (user).
- After Phase 4: S20 (BPE learns from the encoder's pre-tokens), S21, F31 (merges with `|` lost on reload). Smoke `model\smokes20` parity + `hf_check.py` PASS (315/315); new reddit baselines needed.
- Python: `Python/tools/modeling_pascalgpt.py` (F9) deleted; `infer_pascalgpt.py` loads with `trust_remote_code`; tools README points to `Python/hf`. `TPascalGPTStorage.ExportHFVocabMerges` (F28) removed.
- Checks after the changes: gradcheck PASS; smoke (`model\smokep4`) train 4.88 / val 3.86 (before 4.87–4.90 / 3.86–3.89; init is unseeded), parity + `hf_check.py` PASS; interrupt/resume (pre- and post-norm) PASS; CSV TokenizerOnly run: tokenizer 315/315.
- Optionally migrate to the new upstream MrMath following `Demos/MRMATH_PATCH.md` (F5), validated by the parity check.

---

## Reference semantics (what `dolphin_reference.py` implements)

Read from the Delphi code and confirmed by the per-sequence probe (sequence 0 of the batch = standalone):

- Embedding: row lookup in `[V, D]`; APE adds `sin/cos(pos / 10000^(2⌊j/2⌋/D))` (even j: sin), no √D scaling.
- Pre-norm block: `x += Attn(LN1(x)); x += FFN(LN2(x))`. Post-norm: `x = LN1(x + Attn(x)); x = LN2(x + FFN(x))`.
- LayerNorm: biased variance, eps 1e-5. Linear: `y = x Wᵀ + b` with exported `W` as `[out, in]`.
- Attention: contiguous head slices, scale `1/√head_dim`, causal mask = −1e9 overwrite, RoPE on Q/K per head, interleaved pairs `(2i, 2i+1)`, `inv_freq = 10000^(−2i/hd)`.
- FFN activation `gelu_new` = tanh approximation (CPU and the `GELUKernel` PTX agree).
- Final LayerNorm, then `lm_head` with bias.

## Decisions

1. HF target (decided 2026-12-14): the easier route, a custom `modeling_pascalgpt.py` loaded with `trust_remote_code`. A stock architecture stays a later option.
2. MrMath (decided 2026-12-14): Phase 0–1 keep building against the classic MrMath plus the 3-overload patch,
   so baselines stay comparable. The patched `Matrix.pas` lives in `E:\DEVELOPER\LibDX\MrMath` (the downloaded
   new MrMath was removed); migrating Dolphin to the new MrMath is an optional Phase 4 task. The patch and the migration list are documented in `Demos/MRMATH_PATCH.md`.
3. Caches and resume (S9, decided 2026-12-14): the caches exist so a stopped run can be recovered and continued;
   a new dataset must start from zero. So each model gets its own cache folder, `model\<dataset>\cache\`
   (embeddings, tokenization and word-frequency DBs), instead of one shared set in the working folder.
   - Same dataset, cache present: offer to resume (`-resume` skips the question); "no" wipes only this model's cache.
   - New dataset: a new, empty cache folder; other models' caches are never touched.
   - Before resuming, check the cache belongs to this run (dataset path, size/date, vocab size, embed dim);
     on mismatch start from zero instead of loading it.
4. Phase 4 scope (decided 2026-12-15): remove the LLM optimizer (`LLMTUNNING`, `DataModule`, system prompt) from the trainer demo; keep ChromaDB, the logserver prompt and the FineTune/PretrainOnly/SentenceEmbeddings objectives. S6: honor `Vocabulary.MinFrequency` (baseline config set to 0). S11: fix CSV reading (quoted multi-line fields); the `.txt` baseline stays line-based and comparable.
