"""
Phase 3 check: does a Dolphin export work as a Hugging Face model?

Usage:
    python Demos/trainer/parity/hf_check.py <model_dir> [--tol 2e-3]

<model_dir> is the trainer's output folder (config.json with auto_map, *.safetensors,
configuration_pascalgpt.py, modeling_pascalgpt.py, tokenizer files, parity_probe.json,
tokenizer_probe.json).

Checks
  1. Load        : AutoConfig / AutoModelForCausalLM (trust_remote_code) with no missing,
                   unexpected or mismatched tensors
  2. Logits      : HF (float64) vs the NumPy reference (must agree to ~1e-9) and vs the logits
                   Dolphin computed itself (parity_logits.f64, within --tol)
  3. Padding     : a left-padded batch with attention_mask gives the unpadded logits
  4. KV cache    : token-by-token forward with past_key_values == full forward;
                   greedy generate() == greedy decoding with the reference
  5. Tokenizer   : AutoTokenizer ids == Dolphin's ids for every text in tokenizer_probe.json

Writes <model_dir>/hf_report.json. Exit code 0 = PASS, 1 = FAIL, 2 = usage/IO error.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dolphin_reference import DolphinReference  # noqa: E402

TOL_REF = 1e-8  # HF float64 vs NumPy float64: same math, only summation order differs


def hr(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def max_abs(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def read_json(path: str):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--tol", type=float, default=2e-3, help="HF vs Dolphin logits (Dolphin may use float32 GPU math)")
    args = ap.parse_args()
    md = os.path.abspath(args.model_dir)
    if not os.path.exists(os.path.join(md, "config.json")):
        print(f"no config.json in {md}")
        return 2

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    report: dict = {"model_dir": md}
    fails: list[str] = []

    def check(name: str, ok: bool, detail: str) -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        report.setdefault("checks", []).append({"name": name, "ok": ok, "detail": detail})
        if not ok:
            fails.append(name)

    # ------------------------------------------------------------------ 1
    hr("1. Load with transformers (trust_remote_code)")
    try:
        cfg = AutoConfig.from_pretrained(md, trust_remote_code=True)
        model, info = AutoModelForCausalLM.from_pretrained(md, trust_remote_code=True, output_loading_info=True)
    except Exception as e:  # noqa: BLE001
        check("load", False, f"{type(e).__name__}: {e}")
        return finish(md, report, fails)
    model = model.double().eval()
    bad = {k: v for k, v in info.items() if v}
    check("load", not bad, "no missing/unexpected/mismatched keys" if not bad else str(bad))
    print(f"  {type(model).__name__}: {sum(p.numel() for p in model.parameters()):,} parameters, "
          f"model_type={cfg.model_type}, special ids pad/unk/bos/eos="
          f"{cfg.pad_token_id}/{getattr(cfg, 'unk_token_id', None)}/{cfg.bos_token_id}/{cfg.eos_token_id}")
    check("special ids", (cfg.pad_token_id, cfg.bos_token_id, cfg.eos_token_id) == (256, 258, 259),
          f"pad={cfg.pad_token_id} bos={cfg.bos_token_id} eos={cfg.eos_token_id} (Dolphin: 256/258/259)")

    ref = DolphinReference.from_dir(md)

    def hf_logits(ids, **kw) -> np.ndarray:
        with torch.no_grad():
            out = model(torch.tensor([ids]), use_cache=False, **kw)
        return out.logits[0].numpy()

    # ------------------------------------------------------------------ 2
    hr("2. Logits: HF vs NumPy reference vs Dolphin")
    probe_path = os.path.join(md, "parity_probe.json")
    seqs: list[list[int]] = []
    if os.path.exists(probe_path):
        probe = read_json(probe_path)
        V = int(probe["vocab_size"])
        all_logits = np.fromfile(os.path.join(md, probe["logits_file"]), dtype="<f8")
        w_ref = w_dol = 0.0
        for s in probe["sequences"]:
            inp = s["input_ids"]
            seqs.append(inp)
            h = hf_logits(inp)
            off, rows = int(s["logits_offset"]), int(s["logits_rows"])
            w_ref = max(w_ref, max_abs(h, ref.forward(inp)))
            w_dol = max(w_dol, max_abs(h, all_logits[off:off + rows * V].reshape(rows, V)))
            # loss path: HF labels == Dolphin's loss for this sequence
            with torch.no_grad():
                lbl = torch.tensor([inp + [s["target_ids"][-1]]])
                loss = model(lbl, labels=lbl, use_cache=False).loss.item()
            report.setdefault("losses", []).append({"hf": loss, "dolphin": float(s["loss"])})
        check("HF vs reference", w_ref <= TOL_REF, f"max |diff| {w_ref:.2e} (tol {TOL_REF:.0e})")
        check("HF vs Dolphin", w_dol <= args.tol, f"max |diff| {w_dol:.2e} (tol {args.tol:.0e})")
        w_loss = max(abs(x["hf"] - x["dolphin"]) for x in report["losses"])
        check("HF loss vs Dolphin loss", w_loss <= args.tol, f"max |diff| {w_loss:.2e} over {len(seqs)} sequences")
    else:
        print("  no parity_probe.json: comparing against the reference on synthetic ids only")
    if not seqs:
        rng = np.random.default_rng(0)
        seqs = [rng.integers(260, cfg.vocab_size, n).tolist() for n in (12, 5, 9)]
        w = max(max_abs(hf_logits(s), ref.forward(s)) for s in seqs)
        check("HF vs reference", w <= TOL_REF, f"max |diff| {w:.2e} (synthetic ids)")

    # ------------------------------------------------------------------ 3
    hr("3. Left-padded batch with attention_mask")
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), cfg.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = torch.tensor(s)
        mask[i, L - len(s):] = 1
    with torch.no_grad():
        batched = model(ids, attention_mask=mask, use_cache=False).logits.numpy()
    w = max(max_abs(batched[i, L - len(s):], hf_logits(s)) for i, s in enumerate(seqs))
    check("padded batch", w <= TOL_REF, f"max |diff| vs unpadded {w:.2e}")

    # ------------------------------------------------------------------ 4
    hr("4. KV cache and generate()")
    s = seqs[0]
    full = hf_logits(s)
    past, steps = None, []
    with torch.no_grad():
        for t in range(len(s)):
            out = model(torch.tensor([[s[t]]]), past_key_values=past, use_cache=True)
            past = out.past_key_values
            steps.append(out.logits[0, -1].numpy())
    w = max_abs(np.stack(steps), full)
    check("incremental == full", w <= TOL_REF, f"max |diff| {w:.2e} over {len(s)} steps")

    prompt, new = s[: max(1, len(s) // 2)], 8
    greedy = list(prompt)
    for _ in range(new):
        greedy.append(int(np.argmax(ref.forward(greedy)[-1])))
    with torch.no_grad():
        gen = model.generate(torch.tensor([prompt]), attention_mask=torch.ones((1, len(prompt)), dtype=torch.long),
                             max_new_tokens=new, do_sample=False, eos_token_id=None,
                             pad_token_id=cfg.pad_token_id)[0].tolist()
    check("generate (greedy)", gen == greedy, f"{len(gen) - len(prompt)} new tokens"
          + ("" if gen == greedy else f"; HF {gen[len(prompt):]} vs reference {greedy[len(prompt):]}"))

    # ------------------------------------------------------------------ 5
    hr("5. Tokenizer")
    tp = os.path.join(md, "tokenizer_probe.json")
    if not os.path.exists(os.path.join(md, "tokenizer.json")):
        check("tokenizer", False, "no tokenizer.json")
    elif not os.path.exists(tp):
        check("tokenizer", False, "no tokenizer_probe.json")
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(md, trust_remote_code=True)
        texts = read_json(tp)["texts"]
        diffs = []
        for item in texts:
            got = tok(item["text"], add_special_tokens=False)["input_ids"]
            if got != item["ids"]:
                diffs.append({"text": item["text"], "dolphin": item["ids"], "hf": got})
        for d in diffs[:5]:
            print(f"    {d['text'][:60]!r}\n      dolphin {d['dolphin'][:20]}\n      hf      {d['hf'][:20]}")
        report["tokenizer_mismatches"] = diffs
        check("tokenizer ids", not diffs, f"{len(texts) - len(diffs)}/{len(texts)} texts identical")
        check("special tokens", (tok.pad_token_id, tok.bos_token_id, tok.eos_token_id, tok.unk_token_id)
              == (256, 258, 259, 257), f"pad/bos/eos/unk = {tok.pad_token_id}/{tok.bos_token_id}/"
              f"{tok.eos_token_id}/{tok.unk_token_id}")
        sample = texts[-1]["text"]
        print(f"  decode(encode(x)) sample: {tok.decode(tok(sample)['input_ids'])[:80]!r}")

    return finish(md, report, fails)


def finish(md: str, report: dict, fails: list[str]) -> int:
    report["pass"] = not fails
    with open(os.path.join(md, "hf_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    hr(f"HF CHECK {'PASS' if not fails else 'FAIL: ' + ', '.join(fails)}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
