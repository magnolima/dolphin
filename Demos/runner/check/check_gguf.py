"""R6 Qwen2 Q8_0. Run at repository root with the R1 Python environment."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import gguf
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoModelForCausalLM

from check_runner import infer, require
from check_model import TOL, compare

ROOT = Path("output")
GG = ROOT / "models/qwen2.5-0.5b-instruct-q8_0.gguf"
HF = ROOT / "models/qwen2.5-0.5b-instruct"
REF = HF / "reference"
LLAMA = ROOT / "pyenv/llama-b13385/llama-completion.exe"


def tokenizer_check(work, spec, tok):
    cases = spec["tokenizer_cases"] + spec["prompts"]
    inp, out = work / "texts.json", work / "ids.json"
    inp.write_text(json.dumps({"texts": cases}))
    subprocess.run([ROOT / "tokenizer_probe.exe", GG, inp, out], check=True)
    rows = json.loads(out.read_text(encoding="utf-8-sig"))
    for case, row in zip(cases, rows, strict=True):
        ids = case.get("ids", case.get("input_ids"))
        require(row["ids"] == ids, case["text"])
        require(row["decoded"] == tok.decode(ids, skip_special_tokens=False), case["text"])
    print(f"GGUF tokenizer PASS: {len(rows)} cases, {sum(len(r['ids']) for r in rows)} IDs and decodes")


def reference(work):
    # The GGUF has a separate output.weight even though the original HF
    # checkpoint ties the two matrices. Use the actual GGUF for every tensor.
    cfg = AutoConfig.from_pretrained(HF.resolve(), local_files_only=True)
    cfg.tie_word_embeddings = False
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager")
    model = model.to_empty(device="cpu").double().eval()
    # Rebuild non-persistent rotary buffers on CPU.
    model.model.rotary_emb = type(model.model.rotary_emb)(config=cfg).double()
    gg = gguf.GGUFReader(GG)
    tensors = {t.name: t for t in gg.tensors}
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN2, cfg.num_hidden_layers)
    for name, param in model.named_parameters():
        key = names.get_name(name, try_suffixes=(".weight", ".bias"))
        t = tensors.pop(key)
        arr = gguf.dequantize(t.data, t.tensor_type)
        require(tuple(arr.shape) == tuple(param.shape), (key, arr.shape, param.shape))
        if key == "blk.0.attn_q.weight":
            out = work / "quant.f32"
            subprocess.run([ROOT / "quant_probe.exe", GG, out], check=True)
            values = np.fromfile(out, dtype="<f4")
            require(np.array_equal(arr.ravel(), values[:arr.size]), "Q8_0 dequantization mismatch")
            x = (np.arange(arr.shape[1]) % 17 - 8) / 8
            error = np.max(np.abs(arr.astype(np.float64) @ x - values[arr.size:]))
            require(error < 1e-5, error)
            print(f"Q8_0 PASS: {arr.size} exact weights, {len(arr)} dots max diff {error:.9g}")
        param.copy_(torch.from_numpy(arr.copy()))
    require(not tensors, list(tensors))
    return model


def llama_text(model, item, eos):
    prompt = item["text"]
    tokenized = subprocess.run([LLAMA.with_name("llama-tokenize.exe"), "-m", model, "--ids",
                                "--no-escape", "-p", prompt], capture_output=True, check=True)
    require(json.loads(tokenized.stdout) == item["input_ids"], tokenized.stdout[:120])
    cmd = [LLAMA, "-m", model, "-c", "512", "-n", "32", "-t", "6", "--temp", "0",
           "--repeat-penalty", "1", "--no-conversation", "--no-display-prompt",
           "--no-escape", "--simple-io", "--no-warmup", "--cache-type-k", "f32",
           "--cache-type-v", "f32", "-fa", "off", "--prompt", prompt]
    proc = subprocess.run(cmd, capture_output=True, check=True, timeout=90)
    other = proc.stdout.decode("utf8", errors="replace").replace("\r\n", "\n")
    require(other.endswith("\n\n"), repr(other))
    other = other[:-2]
    if eos:
        other = other.removesuffix(" [end of text]\n")
    return other


def main(work):
    spec = json.loads((REF / "reference.json").read_text(encoding="utf8"))
    tok = Tokenizer.from_file(str(HF / "tokenizer.json"))
    tokenizer_check(work, spec, tok)
    hf = reference(work)
    version = subprocess.run([LLAMA, "--version"], capture_output=True, check=True)
    print((version.stdout + version.stderr).decode().strip())
    prompts = spec["prompts"]
    refs = []
    cpu_inputs = []
    all_scores = []
    mismatches = []
    inversions = []
    layers = []
    captured = []
    for block in hf.model.layers:
        block.register_forward_hook(lambda _, args, out: captured.append(
            (out[0] if isinstance(out, tuple) else out)[0].numpy()))
    expanded = ROOT / "models/r6-qwen-expanded-f32.gguf"
    if not expanded.exists():
        subprocess.run([LLAMA.with_name("llama-quantize.exe"), "--allow-requantize",
                        GG, expanded, "F32", "5"], check=True, capture_output=True)
    matched = total = same = controls = 0
    for i, p in enumerate(prompts):
        text, ids, stop = infer(p["text"], "--greedy", "--max-tokens", "32", model=GG)
        inp = p["input_ids"]
        require(int(stop[1]) == len(inp), stop)
        # Teacher forcing checks each greedy choice given its exact prefix.
        scores = hf(torch.tensor([inp + ids[:-1]]), use_cache=False).logits[0].float().numpy()
        expected = scores[len(inp)-1:, :tok.get_vocab_size()].argmax(1).tolist()
        require(ids == expected, (i, ids, expected))
        layers.append(np.stack([x[:len(inp)] for x in captured]))
        captured.clear()
        refs.append(scores[:len(inp)].copy())
        cpu_inputs.append(" ".join(map(str, [len(inp)] + inp + ids[:-1])))
        all_scores.append(scores)
        original = np.fromfile(REF / p["logits_file"], dtype="<f4").reshape(len(inp), -1)
        delta = np.max(np.abs(original - refs[-1]))
        visible = ids[:-1] if stop[0] == "eos" else ids
        require(text == tok.decode(visible, skip_special_tokens=False) + "\n", (i, text))
        other = llama_text(GG, p, stop[0] == "eos")
        baseline = llama_text(expanded, p, stop[0] == "eos")
        controls += baseline == text[:-1]
        exact = other == text[:-1]
        same += exact
        total += len(ids)
        matched += sum(a == b for a, b in zip(ids, expected))
        print(f"{i}: {len(ids)} greedy IDs, HF original max delta {delta:.6g}, llama.cpp text {exact}")
        if baseline != text[:-1]:
            print("  F32 mismatch", ascii(baseline))
        if not exact:
            mismatches.append(i)
            print("  runner", ascii(text[:-1]), "\n  llama.cpp", ascii(other))
    cpu = work / "cpu.f32"
    proc = subprocess.run([LLAMA.with_name("llama_logits.exe"), GG, cpu],
                          input=("\n".join(cpu_inputs)+"\n").encode(), capture_output=True)
    require(proc.returncode == 0, proc.stderr[-500:])
    data = np.fromfile(cpu, dtype="<f4").reshape(-1, hf.config.vocab_size)
    offset = 0
    for i, (item, scores) in enumerate(zip(prompts, all_scores)):
        n = len(item["input_ids"])
        actual = data[offset:offset + len(scores)]
        offset += len(scores)
        diff = np.abs(actual[:n] - scores[:n])
        top = scores.argmax(1)
        other = actual.argmax(1)
        wrong = np.flatnonzero(top[n-1:] != other[n-1:])
        print(f"CPU {i} prompt argmax {sum(top[:n]==other[:n])}/{n} max diff {diff.max():.6g}")
        if wrong.size:
            j = n - 1 + wrong[0]
            a, b = np.argsort(-scores[j])[:2]
            inversions.append((i, int(wrong[0])+1, int(a), int(b), int(other[j])))
            print(f" first divergence {wrong[0]+1}: IDs {a}/{b} CPU chooses {other[j]}, "
                  f"FP64 margin {scores[j,a]-scores[j,b]:.8g}, CPU margin {actual[j,a]-actual[j,b]:.8g}")
    require(offset == len(data), "unexpected CPU logit count")
    probe = work / "inputs.json"
    probe.write_text(json.dumps({"trace_layers": True, "sequences": [{"input_ids": p["input_ids"]} for p in prompts]}))
    worst = compare(GG, probe, work, refs)
    trace = np.fromfile(work / "logits.f32.layers", dtype="<f4")
    offset = 0
    errors = []
    for layer in layers:
        block = trace[offset:offset + layer.size].reshape(layer.shape)
        errors.append(np.abs(block - layer).max(axis=(1, 2)))
        offset += layer.size
    print("Per prompt layers", [[float("%.5g" % v) for v in row] for row in errors])
    print("Layer max abs", [float("%.5g" % v) for v in np.max(errors, axis=0)])
    print("llama.cpp expanded F32", controls, "/", len(prompts))
    def digest():
        with (work / "logits.f32").open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    first = digest()
    compare(GG, probe, work, refs)
    require(first == digest(), "Nondeterministic logits")
    print("Repeat PASS", first)
    full = np.fromfile(work / "logits.f32", dtype="<f4")
    offset = equal = rows = 0
    for ref in refs:
        matrix = full[offset:offset + ref.size].reshape(ref.shape)
        equal += int((matrix.argmax(1) == ref.argmax(1)).sum())
        rows += len(ref)
        offset += 3 * ref.size
    print(f"GGUF FP64: max diff {worst:.9g} (limit {TOL}), cache diff 0, argmax {equal}/{rows}, "
          f"greedy {matched}/{total}, llama.cpp exact text {same}/{len(prompts)}")
    require(equal == rows and controls == len(prompts), "FP32 control or runner parity failed")
    # b13385 CPU Q8_0 was verified to reverse these two logits. Fail on any
    # other mismatch, or when the actual CPU scores do not explain the text.
    require((not mismatches and not inversions) or
            (mismatches == [1] and inversions == [(1, 14, 304, 3283, 3283)]),
            (mismatches, inversions))
    print("Native Q8_0 CPU divergences (prompt, token, FP64 top two, CPU top):", inversions)


if __name__ == "__main__":
    torch.set_num_threads(5)
    with torch.inference_mode(), tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        main(Path(tmp))
