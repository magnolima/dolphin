"""R5 Qwen2. Build the runner, qwen_probe and model_probe and generate the HF reference first.

check() also serves check_llama.py: any model folder with a reference/ from a make_*_reference.py.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from check_model import TOL, compare
from check_runner import infer

OUTPUT = Path("output")
MODEL = OUTPUT / "models/qwen2.5-0.5b-instruct"
PROBE = OUTPUT / "qwen_probe.exe"
PTX = OUTPUT / "PascalGPT_Inference.ptx"


def check(model, label):
    reference = model / "reference"
    ref = json.loads((reference / "reference.json").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    vocab = ref["meta"]["vocab_size"]
    with tempfile.TemporaryDirectory(dir=OUTPUT) as folder:
        work = Path(folder)
        subprocess.run([PROBE, model, reference / "reference.json", PTX, work], check=True)
        got = json.loads((work / "results.json").read_text(encoding="utf-8-sig"))

        ids = 0
        for i, (case, row) in enumerate(zip(ref["tokenizer_cases"], got["tokenizer_cases"], strict=True)):
            if row["ids"] != case["ids"]:
                sys.exit(f"Tokenizer case {i} {ascii(case['text'][:40])}: {row['ids']} != {case['ids']}")
            if row["decoded"] != tokenizer.decode(case["ids"], skip_special_tokens=False):
                sys.exit(f"Decode mismatch on tokenizer case {i}")
            ids += len(case["ids"])
        print(f"Tokenizer PASS: {len(ref['tokenizer_cases'])} cases, {ids} IDs, decodes match")

        worst = 0.0
        refs = []
        generated = 0
        for n, (item, row) in enumerate(zip(ref["prompts"], got["prompts"], strict=True)):
            if row["input_ids"] != item["input_ids"]:
                sys.exit(f"Prompt {n}: input IDs differ")
            expected = np.fromfile(reference / item["logits_file"], dtype="<f4").reshape(-1, vocab)
            refs.append(expected)
            actual = np.fromfile(work / f"logits_{n}.f32", dtype="<f4").reshape(-1, vocab)
            if actual.shape != expected.shape or not np.isfinite(actual).all():
                sys.exit(f"Prompt {n}: logits shape {actual.shape} or non-finite values")
            diff = float(np.max(np.abs(actual - expected)))
            same_top = bool((actual.argmax(1) == expected.argmax(1)).all())
            worst = max(worst, diff)
            greedy_ok = row["greedy_ids"] == item["greedy_ids"]
            print(f"prompt {n}: {len(item['input_ids'])} rows, max abs diff {diff:.3g}, "
                  f"argmax rows {'equal' if same_top else 'DIFFER'}, greedy "
                  f"{len(row['greedy_ids'])}/{len(item['greedy_ids'])} {'exact' if greedy_ok else 'DIFFERENT'}")
            if diff > TOL or not same_top or not greedy_ok:
                print("  expected:", ascii(item["greedy_text"]))
                print("  actual:  ", ascii(row["greedy_text"]))
                sys.exit(f"Prompt {n} FAILED")
            text, cli_ids, stop = infer(item["text"], "--greedy", "--max-tokens",
                                        str(ref["meta"]["greedy_tokens"]), model=model)
            eos = cli_ids[-1] in ref["meta"]["eos_ids"]
            visible = cli_ids[:-1] if eos else cli_ids
            if (cli_ids != item["greedy_ids"] or int(stop[1]) != len(item["input_ids"])
                    or stop[0] != ("eos" if eos else "max-tokens")
                    or text != tokenizer.decode(visible, skip_special_tokens=False) + "\n"):
                sys.exit(f"Prompt {n} runner output, IDs or stop reason differ")
            generated += len(cli_ids)
        probe = work / "inputs.json"
        probe.write_text(json.dumps({"sequences": [{"input_ids": item["input_ids"]} for item in ref["prompts"]]}))
        compare(model, probe, work, refs)
        print(f"Runner PASS: {generated} greedy IDs and text, cache diff 0 on {sum(r.size for r in refs)} logits")
        print(f"{label} PASS: {len(ref['prompts'])} prompts, max abs logit diff {worst:.3g} (tolerance {TOL}), "
              "greedy IDs exact")


def main():
    check(MODEL, "Qwen2")


if __name__ == "__main__":
    main()
