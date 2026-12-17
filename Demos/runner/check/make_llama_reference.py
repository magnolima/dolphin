"""R5 reference for llama: Hugging Face transformers on SmolLM2-135M.

Run from the repository root after downloading HuggingFaceTB/SmolLM2-135M at
REVISION into output/models/smollm2-135m. Writes two references:

  smollm2-135m/reference/      the original tokenizer: no post-processor, no BOS
  smollm2-135m-bos/reference/  a local fixture whose tokenizer.json adds
                               <|endoftext|> as BOS through Llama 3's post-processor
                               form, Sequence[ByteLevel, TemplateProcessing]

The fixture folder shares model.safetensors with the original through a hard link.
Each reference holds reference.json (prompts, prompt IDs with the tokenizer's
specials, greedy IDs, raw tokenizer cases, metadata) and logits_<n>.f32
(float32, row-major [prompt rows, vocab], computed in float64).
"""

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = Path("output/models/smollm2-135m")
FIXTURE = Path("output/models/smollm2-135m-bos")
REPO = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
GREEDY_TOKENS = 32
EOS_IDS = [0]

PROMPTS = [
    "Hello World",
    "The capital of France is",
    "def fibonacci(n):\n    ",
    "In 1969, 3 astronauts flew 384400 km; Apollo 11 landed on July 20.",
    "Olá, como você está? 中文 العربية 🤖",
    # Over 128 tokens: crosses the attention kernel's 128-key tile.
    "".join(f"Row {i} contains the number {i * i}.\n" for i in range(12)),
]

# Raw tokenizer cases (no specials added): digits in several scripts, bytes
# missing from the vocabulary (HF drops them), added tokens, whitespace.
TOKENIZER_CASES = [
    "", " ", "  leading and trailing  ", "Hello\n\nWorld\r\n\tTabs",
    "Don't I'LL we're THEY'VE", "12345 1234567890 3.14159", "x12y  $3.50, 2024-12-16",
    "٣٤٥ १२३ ½ Ⅷ \U0001d7d8\U0001d7d9 １２",
    "a\x04b \x06 x\x13\x14y \x16\x1d end", "lead \U0004e000 and \U00050000 tail",
    "<|endoftext|>Hi<|im_start|>user\nhi<|im_end|><empty_output>", "<|endoftext literal",
    "café CAFÉ  X　", "🤖🦈 👩‍💻! 🇧🇷", "a" * 300, "    indented code\n        more",
]

BOS_PROCESSOR = {
    "type": "Sequence",
    "processors": [
        {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": False, "use_regex": True},
        {"type": "TemplateProcessing",
         "single": [{"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}}],
         "pair": [{"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}},
                  {"Sequence": {"id": "A", "type_id": 0}},
                  {"SpecialToken": {"id": "<|endoftext|>", "type_id": 1}},
                  {"Sequence": {"id": "B", "type_id": 1}}],
         "special_tokens": {"<|endoftext|>": {"id": "<|endoftext|>", "ids": [0],
                                              "tokens": ["<|endoftext|>"]}}},
    ],
}


def make_fixture():
    FIXTURE.mkdir(exist_ok=True)
    for name in ("config.json", "generation_config.json", "special_tokens_map.json",
                 "tokenizer_config.json"):
        shutil.copyfile(MODEL / name, FIXTURE / name)
    weights = FIXTURE / "model.safetensors"
    if weights.exists() and not os.path.samefile(weights, MODEL / "model.safetensors"):
        weights.unlink()
    if not weights.exists():
        os.link(MODEL / "model.safetensors", weights)
    spec = json.loads((MODEL / "tokenizer.json").read_text(encoding="utf-8"))
    assert spec["post_processor"] is None
    spec["post_processor"] = BOS_PROCESSOR
    (FIXTURE / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")


def build(folder, model, prefix):
    out = folder / "reference"
    out.mkdir(exist_ok=True)
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    auto = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))

    records = []
    for n, text in enumerate(PROMPTS):
        ids = tokenizer.encode(text).ids  # add_special_tokens=True: the prompt as HF sees it
        raw = tokenizer.encode(text, add_special_tokens=False).ids
        if ids != prefix + raw or auto(text)["input_ids"] != ids:
            sys.exit(f"{folder.name} prompt {n}: prefix or transformers encoding disagrees")
        tokens = torch.tensor([ids])
        logits = model(tokens).logits[0].numpy()
        logits.astype("<f4").tofile(out / f"logits_{n}.f32")
        generated = model.generate(tokens, attention_mask=torch.ones_like(tokens),
                                   do_sample=False, max_new_tokens=GREEDY_TOKENS,
                                   repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
                                   eos_token_id=EOS_IDS, pad_token_id=EOS_IDS[0])
        greedy = generated[0, len(ids):].tolist()
        records.append(dict(text=text, input_ids=ids, logits_file=f"logits_{n}.f32",
                            rows=len(ids), greedy_ids=greedy,
                            greedy_text=tokenizer.decode(greedy, skip_special_tokens=False)))
        print(f"{folder.name} prompt {n}: {len(ids)} ids, greedy {len(greedy)}: "
              f"{ascii(records[-1]['greedy_text'])}")

    cases = []
    for text in TOKENIZER_CASES:
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if auto(text, add_special_tokens=False)["input_ids"] != ids:
            sys.exit(f"{folder.name}: transformers and tokenizers disagree on {ascii(text)}")
        cases.append(dict(text=text, ids=ids))

    meta = dict(model=REPO, revision=REVISION, fixture=folder != MODEL, prefix_ids=prefix,
                dtype="float64 compute, float32 storage", vocab_size=config["vocab_size"],
                transformers=__import__("transformers").__version__, torch=torch.__version__,
                greedy_tokens=GREEDY_TOKENS, eos_ids=EOS_IDS,
                generation_config=json.loads((folder / "generation_config.json").read_text(encoding="utf-8")))
    (out / "reference.json").write_text(json.dumps(
        dict(meta=meta, prompts=records, tokenizer_cases=cases), ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(f"Wrote {len(records)} prompts and {len(cases)} tokenizer cases to {out}")


def main():
    if not (MODEL / "model.safetensors").exists():
        sys.exit(f"Missing {MODEL}; download {REPO} at {REVISION} first")
    make_fixture()
    torch.set_grad_enabled(False)
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float64).eval()
    build(MODEL, model, [])
    build(FIXTURE, model, [0])


if __name__ == "__main__":
    main()
