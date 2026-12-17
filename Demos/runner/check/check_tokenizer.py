"""R3 Dolphin tokenizer checks. Build tokenizer_probe.dpr first (see Demos/runner/README.md)."""

import json
import subprocess
import tempfile
from pathlib import Path

from tokenizers import Tokenizer

OUTPUT = Path("output")
PROBE = OUTPUT / "tokenizer_probe.exe"
MODEL = OUTPUT / "model/reddit-posts_gpu"
TOKENIZER = MODEL / "tokenizer.json"
TEXTS = MODEL / "tokenizer_probe.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def compare(work, inputs, expected, reference):
    result = work / "results.json"
    subprocess.run([PROBE, TOKENIZER, inputs, result], check=True)
    rows = read(result)
    if len(rows) != len(expected):
        raise AssertionError(f"Received {len(rows)} results for {len(expected)} texts")
    for i, (row, item) in enumerate(zip(rows, expected)):
        if row["ids"] != item["ids"]:
            raise AssertionError(f"Text {i}: expected {item['ids']}, got {row['ids']}")
        if row["decoded"] != reference.decode(item["ids"], skip_special_tokens=False):
            raise AssertionError(f"Decode mismatch on text {i}")
    print(f"{inputs.name} PASS: {len(rows)} texts, {sum(len(r['ids']) for r in rows)} IDs, "
          "all decodes and token byte streams matched")


def check(work):
    reference = Tokenizer.from_file(str(TOKENIZER))
    # Literal occurrences of added tokens in user text go through ordinary BPE.
    reference.encode_special_tokens = True
    baseline = read(TEXTS)["texts"]
    if len(baseline) != 315:
        raise AssertionError("Expected the complete 315-text Dolphin probe")
    compare(work, TEXTS, baseline, reference)

    edge = [
        "", " \t\r\n ", "\0\tABC\0", "A\0B", "one\r\n  TWO\t3", "X\vY\fZ",
        "<PAD> <BOS> <EOS> <UNK> <eos>", "Don't I'LL we're THEY'VE", "x || y |= z",
        "a" * 257, "café CAFE\u0301", "\u00a0X\u3000", "中文123 العربية १२३",
        "🤖🦈 👩‍💻! 🇧🇷", "a\u2028b\tc", r"\x41 \\ (|) ]",
    ]
    extras = work / "edge.json"
    extras.write_text(json.dumps({"texts": [{"text": text} for text in edge]}), encoding="utf-8")
    compare(work, extras, [{"ids": reference.encode(text).ids} for text in edge], reference)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=OUTPUT) as directory:
        check(Path(directory))
