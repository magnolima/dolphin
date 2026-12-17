"""R5 GPT-2. Run offline from the repo root after building runner and both probes."""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from transformers import GPT2Config, GPT2LMHeadModel

from check_model import BASELINE, OUTPUT, PROBE, compare
from check_runner import infer, require, run

MODEL = OUTPUT / "models/gpt2"
PROMPTS = ["The capital of France is", "Hello, world!", "  Café 😀\nThe sky is", "   "]


def tokenizer_check(work, tokenizer):
    source = MODEL / "tokenizer.json"
    texts = json.loads((BASELINE / "tokenizer_probe.json").read_text(encoding="utf-8-sig"))["texts"]
    texts.extend({"text": s} for s in PROMPTS + [
        "A  B\n\n!", "\t\u00a0 A", "<|endoftext|>", "a<|endoftext|><|endoftext|>B",
        "🥳👨‍💻 A", " \u3000\u0085aa  ", "I'm I'M he's wild! 12345",
    ])
    probe, result = work / "texts.json", work / "tokens.json"
    probe.write_text(json.dumps({"texts": texts}))
    subprocess.run([OUTPUT / "tokenizer_probe.exe", source, probe, result, "gpt2"], check=True)
    rows = json.loads(result.read_text(encoding="utf-8-sig"))
    require(len(rows) == len(texts), len(rows))
    for item, row in zip(texts, rows):
        text = item["text"]
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        require(row["ids"] == ids, (text, ids, row))
        require(row["decoded"] == tokenizer.decode(ids, skip_special_tokens=False) == text, row)
    print(f"GPT-2 tokenizer PASS: {len(rows)} texts, {sum(len(r['ids']) for r in rows)} IDs and decodes")


def logits_check(folder, work, sequences):
    probe = work / "inputs.json"
    probe.write_text(json.dumps({"sequences": [{"input_ids": inp} for inp in sequences]}))
    hf = GPT2LMHeadModel.from_pretrained(folder.resolve(), local_files_only=True,
                                       attn_implementation="eager", dtype=torch.float32).eval()
    refs = [hf(torch.tensor([inp]), use_cache=False).logits[0].numpy() for inp in sequences]
    worst = compare(folder, probe, work, refs)
    print(f"{folder.name} PASS: {sum(x.size for x in refs)} logits, max abs diff {worst:.9g}, cache diff 0")
    return hf


def official(work):
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    tokenizer_check(work, tokenizer)
    sequences = [tokenizer.encode(text, add_special_tokens=False).ids for text in PROMPTS]
    hf = logits_check(MODEL, work, sequences)
    count = 0
    for text, inp in zip(PROMPTS, sequences):
        tokens = torch.tensor([inp])
        generated = hf.generate(tokens, attention_mask=torch.ones_like(tokens), do_sample=False,
                                max_new_tokens=12, pad_token_id=hf.config.eos_token_id)
        expected = generated[0, len(inp):].tolist()
        output, actual, stop = infer(text, "--greedy", "--max-tokens", "12", model=MODEL)
        require(expected == actual, (text, expected, actual))
        reason = "eos" if expected[-1] == hf.config.eos_token_id else "max-tokens"
        require(stop[:2] == (reason, str(len(inp))), stop)
        require(output == tokenizer.decode(expected) + "\n", (text, output))
        count += len(actual)
    print(f"GPT-2 greedy PASS: {len(PROMPTS)} prompts, {count} IDs and streamed text match HF")


def stop_ids(work):
    # Force every score to zero so greedy chooses ID 0 ("!"). Only the second
    # stop ID matches. No modifications to the downloaded files.
    folder = work / "stops"
    cfg = GPT2Config(vocab_size=50257, n_layer=1, n_embd=8, n_head=1, n_positions=4)
    model = GPT2LMHeadModel(cfg)
    for parameter in model.parameters():
        parameter.zero_()
    model.save_pretrained(folder, safe_serialization=True)
    shutil.copyfile(MODEL / "tokenizer.json", folder / "tokenizer.json")
    config = folder / "generation_config.json"
    for eos, reason, text in [(50256, "max-tokens", "!\n"), ([50256, 0], "eos", "\n")]:
        config.write_text(json.dumps({"eos_token_id": eos}))
        got = infer("A", "--greedy", "--max-tokens", "1", model=folder)
        require(got == (text, [0], (reason, "1", "1")), got)
    for eos in [[], [-1], [50257], ["0"]]:
        config.write_text(json.dumps({"eos_token_id": eos}))
        run("infer", "--prompt", "A", model=folder, error="eos_token_id")
    print("HF stop IDs PASS: scalar, second EOS, four malformed lists rejected")


def variants(work):
    # The official file is unprefixed FP32. Exercise modern transformer.* exports,
    # both 16-bit formats and a separate lm_head using tiny generated models.
    torch.manual_seed(20261216)
    for dtype, tied in [(torch.float16, True), (torch.bfloat16, False)]:
        cfg = GPT2Config(vocab_size=67, n_layer=2, n_embd=32, n_head=4, n_inner=47,
                         n_positions=17, bos_token_id=65, eos_token_id=66, tie_word_embeddings=tied)
        folder = work / str(dtype)
        GPT2LMHeadModel(cfg).to(dtype).save_pretrained(folder, safe_serialization=True)
        logits_check(folder, work, [list(range(cfg.n_positions))])

    model = folder / "model.safetensors"
    tensors = load_file(model)
    key = "transformer.h.0.attn.c_attn.weight"
    tensors[key] = tensors[key].T.contiguous()
    malformed = folder / "bad.safetensors"
    save_file(tensors, malformed)
    proc = subprocess.run([PROBE, malformed, work / "inputs.json", work / "bad.f32"], capture_output=True)
    require(proc.returncode == 1 and f"shape mismatch: {key}".encode() in proc.stderr, proc.stderr)
    print("GPT-2 transposed fused QKV rejected PASS")


if __name__ == "__main__":
    torch.set_num_threads(4)
    with torch.inference_mode(), tempfile.TemporaryDirectory(dir=OUTPUT) as directory:
        official(Path(directory))
        variants(Path(directory))
        stop_ids(Path(directory))
