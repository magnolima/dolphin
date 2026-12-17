# Dolphin runner

A GPU text-generation runner for Dolphin models and a few standard open models.
It is written in Delphi and CUDA and is separate from the trainer. It needs no Python.

## Requirements

- Windows 64-bit and an NVIDIA GPU, compute capability 7.5 or newer.
- `PascalGPT_Inference.ptx` in the same folder as `runner.exe`. The build puts it there.

## Build

```bat
Demos\runner\build_runner.bat
```

This writes `output\runner.exe` and `output\PascalGPT_Inference.ptx`. The build needs:

- Delphi 12 (dcc64);
- the CUDA toolkit (`nvcc`);
- the MSVC build tools. If they are installed somewhere else, set `MSVC_PATH`.

To build somewhere other than `output\`, set `OUTDIR`.

## Supported models

| Kind | What to pass to `--model` | Tested with |
| --- | --- | --- |
| Dolphin (trainer export) | the model folder, e.g. `output\model\reddit-posts_gpu` | Dolphin baselines |
| Hugging Face GPT-2 | folder with `config.json`, `tokenizer.json`, SafeTensors | `openai-community/gpt2` |
| Hugging Face Qwen2 | same | Qwen2.5-0.5B-Instruct |
| Hugging Face Llama | same | SmolLM2-135M |
| GGUF (Qwen2 architecture) | the `.gguf` file | Qwen2.5-0.5B-Instruct Q8_0 |

- The runner chooses the model type from `model_type` in `config.json`, or from the `.gguf` extension.
- SafeTensors weights in F32, F16 or BF16 work, including sharded files (`model.safetensors.index.json`).
- Q8_0, F16 and BF16 weights stay in that format on the GPU.
- The real Llama 3 tokenizer has not been tested yet.

## Usage

**Interactive completion.** Each prompt is independent. Type `exit` or `quit` to leave.

```bat
output\runner.exe --model output\models\smollm2-135m
```

**One prompt, then exit:**

```bat
output\runner.exe infer --model output\models\gpt2 --prompt "The capital of France is" --greedy --max-tokens 20
```

**Chat** (Qwen2.5 GGUF only). The conversation is kept between turns. Type `/reset` to start a new one.

```bat
output\runner.exe --model output\models\qwen2.5-0.5b-instruct-q8_0.gguf --chat
output\runner.exe --model output\models\qwen2.5-0.5b-instruct-q8_0.gguf --chat --system "Answer in one sentence."
```

Prompts can also come from a pipe:

```bat
type prompts.txt | output\runner.exe --model output\models\smollm2-135m --greedy
```

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--model PATH` | required | Model folder, SafeTensors file or GGUF file |
| `infer --prompt TEXT` | | Run one prompt and exit |
| `--chat` | off | Conversation mode (Qwen2.5 GGUF) |
| `--system TEXT` | the GGUF's own | System message for `--chat` |
| `--greedy` | off | Always take the most likely token (same as temperature 0) |
| `--temperature T` | 0.8 | Sampling temperature |
| `--top-k K` | 50 | Keep the K most likely tokens; 0 keeps all |
| `--top-p P` | 0.9 | Nucleus filtering; 1 turns it off |
| `--repeat-penalty P` | 1 (off) | Penalize recently used tokens |
| `--repeat-last-n N` | 64 | How many recent tokens the penalty looks at |
| `--seed N` | random | Seed for reproducible sampling |
| `--max-tokens N` | 100 | Maximum tokens to generate per prompt |
| `--show-ids` | off | Also print the generated token IDs |

Run `runner.exe --help` for the same list.

## Output

The generated text streams as it is produced. After each prompt the runner prints a status line:

```
stop=eos prompt=26 generated=42 seed=1234
```

- `stop` says why generation ended:
  - `eos`: the model ended the text.
  - `max-tokens`: the `--max-tokens` limit was reached.
  - `context`: the model's context length is full.
- `prompt` is the number of input tokens.
- `seed` reproduces a sampled run when passed back with `--seed`.

In chat mode, `reused=N` shows how many tokens of the conversation were kept from earlier turns instead of being processed again.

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
- llama.cpp.

To run them:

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

They need:

- the reference models in `output\models\`;
- the probe executables, which are built from the `.dpr` files in `check\`.

`Demos\PLAN_RUNNER.md` has the full history and results.
