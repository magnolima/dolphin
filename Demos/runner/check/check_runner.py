"""R4 end-to-end check. Run from the repository root after build_runner.bat."""

import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "trainer/parity"))
from dolphin_reference import DolphinReference

OUTPUT = Path("output")
MODEL = OUTPUT / "model/reddit-posts_gpu"
RUNNER = OUTPUT / "runner.exe"


def require(ok, label):
    if not ok:
        raise AssertionError(label)


def run(*options, model=MODEL, stdin=None, error=None):
    command = [RUNNER, "--model", model, "--show-ids", *options]
    proc = subprocess.run(command, input=stdin, encoding="utf-8", capture_output=True, timeout=60)
    if error:
        require(proc.returncode == 1 and error in proc.stderr, (command, proc.stderr))
        return
    require(proc.returncode == 0, (command, proc.stderr))
    rows = [list(map(int, line.split()[1:])) for line in proc.stderr.splitlines()
            if line.startswith("ids")]
    stops = re.findall(r"stop=(\S+) prompt=(\d+) generated=(\d+)", proc.stderr)
    require(len(stops) == len(rows) > 0, proc.stderr)
    for ids, (_, _, generated) in zip(rows, stops):
        require(len(ids) == int(generated), proc.stderr)
    return proc.stdout, rows, stops


def infer(text, *options, model=MODEL):
    output, rows, stops = run("infer", "--prompt", text, *options, model=model)
    require(len(rows) == 1, rows)
    return output, rows[0], stops[0]


def check_greedy(tokenizer, work):
    os.environ["HF_MODULES_CACHE"] = str((work / "hf_modules").resolve())
    import torch
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(1)
    hf = AutoModelForCausalLM.from_pretrained(
        MODEL.resolve(), trust_remote_code=True, local_files_only=True).double().eval()
    ref = DolphinReference.from_dir(MODEL)
    spec = json.loads((MODEL / "parity_probe.json").read_text(encoding="utf-8-sig"))
    first = spec["sequences"][0]["input_ids"]
    prefix = first[:max(1, len(first) // 2)]
    prompt = tokenizer.decode(prefix)
    require(tokenizer.encode(prompt).ids == prefix, "HF parity prefix failed to round-trip")
    for text, limit, reason in [(prompt, 8, "max-tokens"), ("Hello World", 32, "max-tokens"),
                                ("I am", 40, "eos")]:
        inp = tokenizer.encode(text).ids
        ids = inp.copy()
        for _ in range(limit):
            ids.append(int(ref.forward(ids)[-1].argmax()))
            if ids[-1] == hf.config.eos_token_id:
                break
        expected = ids[len(inp):]
        with torch.no_grad():
            tokens = torch.tensor([inp])
            generated = hf.generate(tokens, attention_mask=torch.ones_like(tokens), do_sample=False,
                                    max_new_tokens=limit, eos_token_id=hf.config.eos_token_id,
                                    pad_token_id=hf.config.pad_token_id)
        output, actual, stop = infer(text, "--greedy", "--max-tokens", str(limit))
        require(expected == generated[0, len(inp):].tolist() == actual, (text, expected, actual))
        require(stop[:2] == (reason, str(len(inp))), stop)
        require(output == tokenizer.decode(expected) + "\n", (text, output))
        print(f"Greedy PASS: {len(inp)} input, {len(actual)} generated, HF and NumPy IDs exact, {reason}")


def check_sampling(tokenizer):
    text = "Hello World"
    settings = ["--seed", "0", "--temperature", "0.85", "--top-k", "12",
                "--top-p", "0.83", "--repeat-penalty", "1.1", "--repeat-last-n", "8",
                "--max-tokens", "12"]
    one = infer(text, *settings)
    require(one == infer(text, *settings, model=MODEL / "model.safetensors"), "Seed or file path")
    require(one[1] != infer(text, "--seed", "71", *settings[2:])[1], "Seeds had no effect")
    command = [RUNNER, "infer", "--model", MODEL, "--prompt", text, "--show-ids", *settings[2:]]
    random_run = subprocess.run(command, capture_output=True, check=True, timeout=60)
    seed = re.search(rb"seed=(\d+)", random_run.stderr)
    require(seed, random_run.stderr)
    replay = subprocess.run([*command, "--seed", seed[1].decode()], capture_output=True, check=True, timeout=60)
    require((random_run.stdout, random_run.stderr) == (replay.stdout, replay.stderr), "Printed seed replay")

    # Independent full sort, with the same xorshift64* stream for seed 0.
    state = 1
    mask = 2**64 - 1
    ref = DolphinReference.from_dir(MODEL)
    history = tokenizer.encode(text).ids
    expected = []
    for _ in range(12):
        scores = ref.forward(history)[-1]
        for token in set(history[-8:]):
            scores[token] *= 1.1 if scores[token] < 0 else 1 / 1.1
        top = np.argsort(-scores, kind="stable")[:12]
        mass = np.cumsum(np.exp((scores[top] - scores[top[0]]) / 0.85))
        cutoff = np.searchsorted(mass, mass[-1] * 0.83)
        state ^= state >> 12
        state ^= (state << 25) & mask
        state ^= state >> 27
        draw = ((state * 2685821657736338717 & mask) >> 40) / 2**24
        token = int(top[np.searchsorted(mass, mass[cutoff] * draw, side="right")])
        expected.append(token)
        if token == tokenizer.token_to_id("<EOS>"):
            break
        history.append(token)
    require(one[1] == expected, (one[1], expected))
    require(infer(text, "--topk", "1", "--temp", "1", "--topp", "1") ==
            infer(text, "--greedy"), "Top-1 vs greedy")
    print(f"Sampling PASS: {len(expected)} IDs match full-sort NumPy, seeded rerun, top-1 and file path")


def check_repl():
    prompt = "  Hello   WORLD  "
    other = "café 😀"
    first = infer(prompt, "--greedy", "--max-tokens", "8")
    second = infer(other, "--greedy", "--max-tokens", "8")
    output, ids, stops = run("--greedy", "--max-tokens", "8",
                             stdin=f"{prompt}\n\n{other}\n{prompt}\nquit\nignored\n")
    require(output == first[0] + second[0] + first[0], repr(output))
    require(ids == [first[1], second[1], first[1]], ids)
    require(stops == [first[2], second[2], first[2]], stops)
    # A live client waits for the reply before it sends another line or EOF.
    command = [RUNNER, "--model", MODEL, "--greedy", "--max-tokens", "8"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, encoding="utf-8") as client:
        replies = queue.Queue()
        reader = threading.Thread(target=lambda: replies.put(client.stdout.readline()), daemon=True)
        reader.start()
        try:
            client.stdin.write(other + "\n")
            client.stdin.flush()
            require(replies.get(timeout=15) == second[0], "Live pipe reply")
        finally:
            client.stdin.close()
            client.wait(timeout=15)
            reader.join(timeout=2)
        require(client.returncode == 0, client.stderr.read())
    run("infer", "--prompt", "a", "--top-p", "1.2", error="top-p")
    run("infer", "--prompt", "   ", error="nonempty")
    print("REPL PASS: independent prompts, UTF-8 stdin, no echo, quit and input validation")


def check_stream(work):
    # A deterministic weight fixture emits a four-byte character one byte at
    # a time, then the configured stop ID. The baseline files stay read-only.
    shutil.copyfile(MODEL / "tokenizer.json", work / "tokenizer.json")
    config = json.loads((MODEL / "config.json").read_text(encoding="utf-8-sig"))
    config.update(pascalgpt_use_absolute_pe=False, eos_token_id=33, n_positions=8)
    config_path = work / "config.json"
    config_path.write_text(json.dumps(config))
    weights = load_file(MODEL / "model.safetensors")
    for array in weights.values():
        array.fill(0)
    weights["model.final_layer_norm.weight"].fill(1)
    chain = [ord("a"), *"😀".encode(), 33]
    for col, (source, dest) in enumerate(zip(chain, chain[1:])):
        weights["model.embed_tokens.weight"][source, col] = 1
        weights["model.lm_head.weight"][dest, col] = 1
    save_file(weights, work / "model.safetensors")
    text, ids, stop = infer("A", "--greedy", model=work)
    require((text, ids, stop) == ("😀\n", chain[1:], ("eos", "1", "5")), (text, ids, stop))
    config["n_positions"] = 3
    config_path.write_text(json.dumps(config))
    text, ids, stop = infer("a", "--greedy", model=work)
    require((text, ids, stop) == ("\ufffd\n", chain[1:3], ("context", "1", "2")), (text, ids, stop))
    require(infer("Hello World", "--greedy", model=work)[2] == ("context", "3", "0"), "Full prompt")
    run("infer", "--prompt", "Hello World Hello World", model=work, error="context limit")
    # A tokenizer error should affect one prompt only.
    tokenizer_path = work / "tokenizer.json"
    tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8-sig"))
    tokenizer["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = "a+"
    tokenizer_path.write_text(json.dumps(tokenizer))
    _, rows, _ = run("--greedy", model=work, stdin="b\na\nquit\n")
    require(rows == [chain[1:3]], "Prompt recovery after tokenizer error")
    config["vocab_size"] += 1
    config_path.write_text(json.dumps(config))
    run("infer", "--prompt", "test", model=work, error="Vocabulary mismatch")
    print("Stream PASS: split UTF-8, incomplete tail, config EOS, context limits, vocabulary mismatch")


if __name__ == "__main__":
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    tok.encode_special_tokens = True
    with tempfile.TemporaryDirectory(dir=OUTPUT) as folder:
        check_greedy(tok, Path(folder))
        check_sampling(tok)
        check_repl()
        check_stream(Path(folder))
