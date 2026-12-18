# Dolphin Runner

A standalone Windows 64-bit GPU text-generation runner written in Delphi and CUDA. It runs Dolphin trainer exports as well as standard open dense decoder models directly via the CUDA driver API (`nvcuda.dll`) and a compiled PTX module — no Python or external inference runtime required.

## Features

- **Execution modes**: interactive completion REPL, single-shot CLI inference (`infer`), UTF-8 piped batch input, and multi-turn chat (`--chat`) with KV-cache reuse across turns.
- **Streaming output**: streams valid UTF-8 to stdout as tokens are generated (handles multi-byte characters split across BPE tokens; uses the Windows Unicode console API in a terminal and UTF-8 on pipes).
- **Sampling controls**: greedy decoding, temperature, top-k, top-p (nucleus), repetition penalty over a sliding window, and reproducible seeds.
- **Native weight storage**: keeps `F16`, `BF16`, and `Q8_0` matrices in their original format in VRAM for Qwen2/Llama models, dequantizing on the fly during FP32 compute.

## Requirements

### Runtime
- Windows 64-bit.
- NVIDIA GPU with compute capability 7.5 (Turing) or newer (when compiled with `-arch=compute_75`) and an NVIDIA driver providing `nvcuda.dll`.
- `PascalGPT_Inference.ptx` in the same folder as the runner executable.

### Build
- Delphi / RAD Studio with the Win64 compiler (`dcc64`). The runner has no third-party Delphi dependencies.
- NVIDIA CUDA Toolkit (`nvcc`) and MSVC x64 build tools (used as the `nvcc` host compiler on Windows) to compile the CUDA kernels to PTX.

## Building

Building produces two artifacts that must sit in the same directory: the PTX kernel module (`PascalGPT_Inference.ptx`) and the Win64 runner executable.

### 1. Compile the CUDA kernels (PTX)

```bat
nvcc -ccbin "<path-to-msvc-x64-bin>" -arch=compute_75 -ptx Lib\Cuda\PascalGPT_Inference.cu -o <out>\PascalGPT_Inference.ptx
```

Adjust `-arch=compute_XX` if you are targeting a different GPU architecture.

### 2. Compile the Delphi executable

- **IDE**: open `Demos\runner\pascalgpt.runner.dpr`, select the **Windows 64-bit** target, add `Lib` to the unit search path (with `System;Winapi` in unit scope names), and build.
- **Command line (`dcc64`)**:

```bat
dcc64 -B -CC -NS"System;Winapi" -U"Lib;Demos\runner" -E"<out>" -NU"<dcu-out>" Demos\runner\pascalgpt.runner.dpr
```

This builds `pascalgpt.runner.exe` (rename to `runner.exe` if desired) and places it alongside `PascalGPT_Inference.ptx`.

### Example build script

`Demos\runner\build_runner.bat` is provided as a reference example. It assumes local RAD Studio, MSVC, and `output\` paths (configurable via `MSVC_PATH` and `OUTDIR`), so adjust those paths to match your environment.

## Supported Models

The runner selects the architecture automatically from `model_type` in `config.json`, or from the `.gguf` file extension. Any checkpoint matching the architectures and constraints below should work, not only the reference models used during testing.

| Architecture | Input passed to `--model` | Formats | Verified with |
| --- | --- | --- | --- |
| **Dolphin** (`pascalgpt`) | Export folder or `.safetensors` | SafeTensors (`F32`, `F16`, `BF16`) | Dolphin baselines |
| **GPT-2** (`gpt2`) | Model folder or `.safetensors` | SafeTensors (`F32`, `F16`, `BF16`, sharded) | `openai-community/gpt2` |
| **Qwen2 / Qwen2.5** (`qwen2`) | Model folder, `.safetensors`, or `.gguf` | SafeTensors (`F32`, `F16`, `BF16`, sharded) or standalone GGUF v2/v3 (`F32`, `F16`, `BF16`, `Q8_0`) | `Qwen2.5-0.5B-Instruct` (SafeTensors & `Q8_0` GGUF) |
| **Llama-family** (`llama`) | Model folder or `.safetensors` | SafeTensors (`F32`, `F16`, `BF16`, sharded) | `SmolLM2-135M` |

- SafeTensors checkpoints require `config.json` and `tokenizer.json` in the model folder (sharded models via `model.safetensors.index.json` are supported). If `generation_config.json` is present, its `eos_token_id` list is honored as stop tokens.
- GGUF checkpoints are self-contained (configuration, tokenizer, and chat template are read directly from GGUF metadata).

## Limitations

Keep the following engine limits in mind when trying other models:

- **Dense decoder-only architectures only**: Mixture-of-Experts (MoE), encoder-decoder, vision/multimodal, cross-attention, and non-causal models are not supported.
- **Single GPU, all-in-VRAM (no CPU offload)**:
  - Runs on CUDA device 0 only; no multi-GPU splitting and no CPU fallback or layer offloading.
  - All weights, scratch buffers, and the **full FP32 KV cache** for the model's configured context length (`n_positions` / `max_position_embeddings`) are allocated in VRAM at load time (`2 × layers × context × kv_heads × head_dim × 4` bytes). Models with very large configured context windows (e.g., 32K–128K) can exceed VRAM even for short prompts.
  - Processes one sequence at a time (batch size 1), up to 65,535 tokens per forward call.
- **Quantization**: only `F32`, `F16`, `BF16`, and `Q8_0` weights are executable (and `Q8_0` requires row widths divisible by 32). Lower-bit GGUF quantizations (`Q4_0`, `Q4_K_M`, `Q5_K`, `Q6_K`, `IQ4_*`, etc.) are not supported.
- **GGUF scope**: currently only `qwen2` GGUF files are supported (not Llama or GPT-2 GGUF), using Qwen2's byte-BPE tokenizer (`tokenizer.ggml.pre = qwen2`, `<|endoftext|>` BOS, `<|im_end|>` EOS).
- **Attention and RoPE variants**: `rope_scaling` (such as YaRN or Llama 3 RoPE scaling) and sliding-window attention (`use_sliding_window`) are not supported. Qwen2/Llama models must use `silu` activation and an even `head_dim`.
- **Tokenizers**: byte-level BPE only (no SentencePiece/Unigram or WordPiece). Each architecture validates a strict `tokenizer.json` pipeline:
  - `llama` currently expects the SmolLM2 pre-tokenizer (`Digits(individual_digits=true)` followed by GPT-2 `ByteLevel`). Llama 1/2 SentencePiece and Llama 3 tiktoken-style tokenizers are not yet supported.
  - `qwen2` expects Qwen2's split regex (with optional NFC normalization).
  - `gpt2` expects the standard byte-level GPT-2 regex with `<|endoftext|>`.
- **Chat mode (`--chat`)**: restricted to Qwen2.5 GGUF models whose embedded `tokenizer.chat_template` matches the text-only ChatML template (embedded Jinja is never executed).
- **Strict weight binding**: every tensor in the checkpoint must match the expected layout; unexpected extra tensors fail loading.

## Usage

**Interactive completion** (each prompt is independent; type `exit` or `quit` to leave):

```bat
runner.exe --model <path-to-model>
```

**Single prompt, then exit:**

```bat
runner.exe infer --model <path-to-model> --prompt "The capital of France is" --greedy --max-tokens 20
```

**Chat mode** (Qwen2.5 GGUF only; keeps conversation history and KV cache across turns; type `/reset` to start fresh):

```bat
runner.exe --model <path-to-qwen2.5.gguf> --chat
runner.exe --model <path-to-qwen2.5.gguf> --chat --system "Answer in one sentence."
```

**Piped prompts** (one prompt per UTF-8 line):

```bat
type prompts.txt | runner.exe --model <path-to-model> --greedy
```

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--model PATH` | required | Model folder, `.safetensors` / `.safetensors.index.json`, or `.gguf` file |
| `infer --prompt TEXT` | | Run one prompt and exit |
| `--chat` | off | Multi-turn conversation mode (Qwen2.5 GGUF) |
| `--system TEXT` | GGUF default | Override the system message for `--chat` |
| `--greedy` | off | Always choose the highest-logit token (same as `--temperature 0`) |
| `--temperature T` | `0.8` | Sampling temperature (alias: `--temp`) |
| `--top-k K` | `50` | Keep the `K` most likely tokens; `0` keeps the full vocabulary (alias: `--topk`) |
| `--top-p P` | `0.9` | Nucleus filtering threshold; `1` disables it (alias: `--topp`) |
| `--repeat-penalty P` | `1` (off) | Penalize recently seen token IDs (`>= 1`) |
| `--repeat-last-n N` | `64` | Number of recent tokens considered by the repeat penalty |
| `--seed N` | random | Nonnegative seed for reproducible sampling |
| `--max-tokens N` | `100` | Maximum tokens to generate per prompt |
| `--show-ids` | off | Print sampled token IDs (including EOS) to stderr |

Run `runner.exe --help` (or `-h`) to display the same summary.

## Output

Generated text streams to **stdout**. Diagnostics and the per-prompt status line are written to **stderr**:

```
stop=eos prompt=26 generated=42 seed=1234
```

- `stop`: why generation ended — `eos` (stop token reached), `max-tokens` (`--max-tokens` reached), or `context` (model context length full).
- `prompt`: total input token count.
- `generated`: number of tokens sampled (including a terminating stop token).
- `seed`: seed used for this prompt (pass back with `--seed` to reproduce).

In `--chat` mode, `reused=N` is also printed to show how many prefix tokens were reused from the KV cache instead of being recomputed.

## Speed

Measured on an RTX 4070 Ti SUPER, in tokens per second:

| Model | 512-token prompt | Generation |
| --- | ---: | ---: |
| Qwen2.5-0.5B Q8_0 | 3,282 | ~309 |
| SmolLM2-135M BF16 | 8,418 | ~348 |

## Checks

`check\` holds the parity checks used during development. Each compares the runner against one or more of:

- Hugging Face `transformers`;
- an FP64 NumPy reference;
- `llama.cpp`.

Example invocation (adjust `PYTHONPATH` and model paths to your setup):

```bat
set PYTHONPATH=output\pyenv\r1-python;Demos\runner\check
python -B Demos\runner\check\check_qwen.py
```

The other checks follow the same pattern:

- `check_readers.py`
- `check_tokenizer.py`
- `check_model.py`
- `check_runner.py`
- `check_gpt2.py`
- `check_llama.py`
- `check_gguf.py`
- `check_chat.py`

As written, these development scripts hardcode `output\` as their working layout (reference models under `output\models\`, probe executables built from the `.dpr` files in `check\` and `PascalGPT_Inference.ptx` under `output\`). Edit the path constants at the top of each script if you use a different directory layout — the runner itself has no dependency on `output\`.

## Roadmap

Planned features and improvements for future versions:

- **Broader model & format support**: additional dense architectures (e.g., Qwen3 with Q/K-norm, Mistral, Gemma), GGUF loading for non-Qwen2 families (such as Llama/SmolLM2), Llama 3 / SentencePiece tokenizers, `rope_scaling`, and `--chat` beyond Qwen2.5 GGUF.
- **Lower-bit quantizations**: execution kernels for `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_*`, and related GGML formats.
- **Mixture-of-Experts (MoE)**: router and sparse expert execution for MoE models.
- **Memory & scaling**: multi-GPU execution, configurable context/KV-cache limits (to avoid allocating the full configured `max_position_embeddings` up front), and optional CPU offloading.

