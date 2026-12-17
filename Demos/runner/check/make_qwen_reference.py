"""R5 reference for qwen2: Hugging Face transformers on Qwen2.5-0.5B-Instruct.

Run from the repository root. Reads output/models/qwen2.5-0.5b-instruct and writes
reference/ next to it:
  reference.json  prompts, input IDs, greedy IDs, tokenizer cases, metadata
  logits_<n>.f32  float32 logits, row-major [input rows, vocab], computed in float64
The same prompts serve R6 (GGUF Q8_0), so keep them stable.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

MODEL = Path("output/models/qwen2.5-0.5b-instruct")
OUT = MODEL / "reference"
GREEDY_TOKENS = 32

PROMPTS = [
    "Hello World",
    "The capital of France is",
    "def fibonacci(n):\n    ",
    "Olá, como você está? 中文 العربية 🤖",
    # Over 128 tokens: crosses the attention kernel's 128-key tile (Astra's review).
    "".join(f"Row {i} contains the number {i * i}.\n" for i in range(14)),
]
CHAT = [{"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Give me one word for happy."}]

# Tokenizer-only cases: whitespace, case, digits, contractions, specials, scripts.
TOKENIZER_CASES = [
    "", " ", "  leading and trailing  ", "Hello\n\nWorld\r\n\tTabs",
    "Don't I'LL we're THEY'VE", "12345 1234567890 3.14159", "a" * 300,
    "<|im_start|>user\nhi<|im_end|>\n", "<|endoftext|> literal?",
    "café CAFÉ  X　", "中文123 العربية १२३", "🤖🦈 👩‍💻! 🇧🇷",
    "x || y |= z \\x41 (|) ]", "    indented code\n        more",
]


def chat_text():
    # Rendered by transformers so R6 can compare its own template output.
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    return tok.apply_chat_template(CHAT, tokenize=False, add_generation_prompt=True)


def main():
    if not (MODEL / "model.safetensors").exists():
        sys.exit(f"Missing {MODEL}; download Qwen/Qwen2.5-0.5B-Instruct first")
    OUT.mkdir(exist_ok=True)
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    config = json.loads((MODEL / "config.json").read_text(encoding="utf-8"))
    torch.set_grad_enabled(False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float64).eval()

    prompts = PROMPTS + [chat_text()]
    records = []
    for n, text in enumerate(prompts):
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        tokens = torch.tensor([ids])
        logits = model(tokens).logits[0].numpy()
        logits.astype("<f4").tofile(OUT / f"logits_{n}.f32")
        generated = model.generate(tokens, attention_mask=torch.ones_like(tokens),
                                   do_sample=False, max_new_tokens=GREEDY_TOKENS,
                                   # Plain argmax: override generation_config.json, which
                                   # sets repetition_penalty 1.1 even for greedy decoding.
                                   repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
                                   eos_token_id=[151645, 151643], pad_token_id=151643)
        greedy = generated[0, len(ids):].tolist()
        records.append(dict(text=text, input_ids=ids, logits_file=f"logits_{n}.f32",
                            rows=len(ids), greedy_ids=greedy,
                            greedy_text=tokenizer.decode(greedy, skip_special_tokens=False)))
        print(f"prompt {n}: {len(ids)} ids, greedy {len(greedy)}: {ascii(records[-1]['greedy_text'])}")

    cases = [dict(text=t, ids=tokenizer.encode(t, add_special_tokens=False).ids)
             for t in TOKENIZER_CASES]
    meta = dict(model="Qwen/Qwen2.5-0.5B-Instruct", revision="7ae557604adf67be50417f59c2c2f167def9a775",
                dtype="float64 compute, float32 storage", vocab_size=config["vocab_size"],
                transformers=__import__("transformers").__version__, torch=torch.__version__,
                greedy_tokens=GREEDY_TOKENS, eos_ids=[151645, 151643],
                generation_config=json.loads((MODEL / "generation_config.json").read_text(encoding="utf-8")))
    (OUT / "reference.json").write_text(json.dumps(
        dict(meta=meta, prompts=records, tokenizer_cases=cases), ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(f"Wrote {len(records)} prompts and {len(cases)} tokenizer cases to {OUT}")


if __name__ == "__main__":
    main()
