"""
Phase 0 parity check for the Dolphin trainer.

Usage:
    python Demos/trainer/parity/parity_check.py <model_dir> [--tol 2e-3]

<model_dir> is the trainer's output folder, e.g. output/model/reddit-posts, containing:
    *.safetensors, config.json      written by the trainer export
    parity_probe.json, parity_logits.f64   written by Demos/trainer/ParityProbe.pas

Checks
  1. Export audit   : tensor names/shapes, NaN/Inf, config.json consistency
                      (loading through transformers is checked by hf_check.py)
  2. Forward parity : Dolphin's logits vs an independent NumPy reference built only from
                      the exported files (per held-out sequence)
  3. Batched path   : what the trainer's batched forward + loss actually compute

Writes <model_dir>/parity_report.json. Exit code 0 = parity PASS, 1 = FAIL, 2 = usage/IO error.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dolphin_reference import DolphinReference, RefConfig, load_safetensors, nll  # noqa: E402


def hr(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def expected_names(n_layer: int) -> list[str]:
    names = ["model.embed_tokens.weight", "model.final_layer_norm.weight", "model.final_layer_norm.bias",
             "model.lm_head.weight"]
    for i in range(n_layer):
        p = f"model.layers.{i}."
        names += [p + f"self_attn.{x}_proj.weight" for x in "qkvo"]
        names += [p + "mlp.w1.weight", p + "mlp.w2.weight"]
        names += [p + f"{ln}.{w}" for ln in ("input_layernorm", "post_attention_layernorm") for w in ("weight", "bias")]
    return names


def audit_export(cfg: RefConfig, tensors: dict, meta: dict, report: dict) -> list[str]:
    hr("1. Export audit")
    problems: list[str] = []
    total = 0
    for name, arr in tensors.items():
        total += arr.size
        if arr.dtype.kind == "f" and not np.isfinite(arr).all():
            problems.append(f"{name}: contains NaN/Inf")
    print(f"tensors: {len(tensors)}   parameters: {total:,}   metadata: {meta}")

    missing = [n for n in expected_names(cfg.n_layer) if n not in tensors]
    if missing:
        problems.append(f"missing tensors: {missing}")

    emb = tensors.get("model.embed_tokens.weight")
    if emb is not None:
        if emb.shape != (cfg.vocab_size, cfg.n_embd):
            problems.append(f"embed_tokens shape {emb.shape} != (vocab_size={cfg.vocab_size}, n_embd={cfg.n_embd})")
    lm = tensors.get("model.lm_head.weight")
    if lm is not None and lm.shape != (cfg.vocab_size, cfg.n_embd):
        problems.append(f"lm_head shape {lm.shape} != ({cfg.vocab_size}, {cfg.n_embd})")
    w1 = tensors.get("model.layers.0.mlp.w1.weight")
    if w1 is not None and w1.shape != (cfg.n_inner, cfg.n_embd):
        problems.append(f"mlp.w1 shape {w1.shape} != (n_inner={cfg.n_inner}, n_embd={cfg.n_embd})")
    if cfg.n_embd % cfg.n_head:
        problems.append(f"n_embd={cfg.n_embd} not divisible by n_head={cfg.n_head}")
    if cfg.assumed:
        print(f"config.json lacks keys, assumed: {', '.join(cfg.assumed)}")

    for p in problems:
        print(f"PROBLEM: {p}")
    if not problems:
        print("export structure: OK")
    report["export"] = {
        "tensors": len(tensors), "parameters": int(total), "metadata": meta,
        "config_assumed": cfg.assumed, "problems": problems,
    }
    return problems


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.abs(a - b)
    scale = max(1.0, float(np.abs(b).max()))
    return {
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "max_rel": float(d.max() / scale),
        "top1_agree": float((a.argmax(-1) == b.argmax(-1)).mean()),
    }


def diagnose(cfg: RefConfig, tensors: dict, seq_in, dl_logits) -> list[tuple[str, float]]:
    """Try plausible semantic variants and rank them by how well they reproduce Dolphin's logits."""
    variants = {
        "as configured": {},
        "APE toggled": {"use_ape": not cfg.use_ape},
        "RoPE toggled": {"use_rope": not cfg.use_rope},
        "APE+RoPE both on": {"use_ape": True, "use_rope": True},
        "no positional enc.": {"use_ape": False, "use_rope": False},
        "pre/post-norm toggled": {"prenorm": not cfg.prenorm},
        "exact erf GELU": {"activation": "gelu"},
        "relu activation": {"activation": "relu"},
        "no causal mask": {"causal": False},
    }
    out = []
    for label, change in variants.items():
        try:
            ref = DolphinReference(dataclasses.replace(cfg, **change), tensors)
            out.append((label, compare(dl_logits, ref.forward(seq_in))["max_abs"]))
        except Exception as e:  # noqa: BLE001
            out.append((label + f" (error: {e})", float("inf")))
    return sorted(out, key=lambda x: x[1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir")
    ap.add_argument("--tol", type=float, default=2e-3, help="max |logit diff| allowed (default 2e-3)")
    ap.add_argument("--loss-tol", type=float, default=1e-3, help="max |loss diff| allowed (default 1e-3)")
    args = ap.parse_args()

    md = args.model_dir
    probe_path = os.path.join(md, "parity_probe.json")
    if not os.path.exists(probe_path):
        print(f"no parity_probe.json in {md} (did the trainer reach the export step?)")
        return 2
    with open(probe_path, "r", encoding="utf-8-sig") as f:
        probe = json.load(f)
    cfg = RefConfig.from_json(os.path.join(md, "config.json"))
    tensors, meta = load_safetensors(os.path.join(md, probe["safetensors"]))
    logits_all = np.fromfile(os.path.join(md, probe["logits_file"]), dtype="<f8")
    V = int(probe["vocab_size"])
    report: dict = {"model_dir": os.path.abspath(md), "config": dataclasses.asdict(cfg)}

    print(f"model: {md}")
    print(f"config: vocab={cfg.vocab_size} d={cfg.n_embd} layers={cfg.n_layer} heads={cfg.n_head} "
          f"ffn={cfg.n_inner} act={cfg.activation} prenorm={cfg.prenorm} APE={cfg.use_ape} RoPE={cfg.use_rope}")

    export_problems = audit_export(cfg, tensors, meta, report)
    ref = DolphinReference(cfg, tensors)

    # ------------------------------------------------------------------ 2
    hr("2. Forward parity: Dolphin logits vs NumPy reference (per sequence)")
    seq_reports = []
    worst = 0.0
    worst_loss = 0.0
    ref_tok_losses = []
    seqs_full = []
    for i, s in enumerate(probe["sequences"]):
        inp, tgt = s["input_ids"], s["target_ids"]
        seqs_full.append(inp + [tgt[-1]])
        rows = int(s["logits_rows"])
        off = int(s["logits_offset"])
        dl = logits_all[off:off + rows * V].reshape(rows, V)
        rf = ref.forward(inp)
        c = compare(dl, rf)
        ref_l = nll(rf, tgt)
        ref_tok_losses.append(ref_l)
        loss_ref = float(ref_l.mean())
        loss_dl_py = float(nll(dl, tgt).mean())
        c.update(loss_dolphin=float(s["loss"]), loss_dolphin_recomputed=loss_dl_py, loss_reference=loss_ref,
                 loss_abs_diff=abs(float(s["loss"]) - loss_ref), tokens=len(inp) + 1)
        seq_reports.append(c)
        worst = max(worst, c["max_abs"])
        worst_loss = max(worst_loss, c["loss_abs_diff"])
        print(f"seq {i}: {len(inp) + 1:3d} tok | max|dlogit| {c['max_abs']:.3e} (rel {c['max_rel']:.2e}) "
              f"| top1 agree {c['top1_agree'] * 100:5.1f}% | loss dolphin {c['loss_dolphin']:.6f} ref {loss_ref:.6f}")
    parity_ok = worst <= args.tol and worst_loss <= args.loss_tol
    report["forward_parity"] = {"pass": parity_ok, "tol": args.tol, "loss_tol": args.loss_tol,
                                "worst_max_abs": worst, "worst_loss_diff": worst_loss, "sequences": seq_reports}
    print(f"\nforward parity: {'PASS' if parity_ok else 'FAIL'} "
          f"(worst max|dlogit| {worst:.3e} <= {args.tol}, worst |dloss| {worst_loss:.3e} <= {args.loss_tol})")

    if not parity_ok:
        s0 = probe["sequences"][0]
        dl0 = logits_all[int(s0["logits_offset"]):int(s0["logits_offset"]) + int(s0["logits_rows"]) * V]
        ranking = diagnose(cfg, tensors, s0["input_ids"], dl0.reshape(int(s0["logits_rows"]), V))
        print("\ndiagnosis (which semantics reproduce Dolphin best, seq 0):")
        for label, err in ranking:
            print(f"   {err:10.3e}  {label}")
        report["forward_parity"]["diagnosis"] = ranking

    # ------------------------------------------------------------------ 3
    hr("3. Batched training path (ForwardBatchForTraining + trainer loss layout)")
    # Everything here is judged against Dolphin's OWN per-sequence forward (independent of the export).
    b = probe["batch"]
    rows = int(b["logits_rows"])
    L = int(b["padded_len"])
    bl = logits_all[int(b["logits_offset"]):int(b["logits_offset"]) + rows * V].reshape(rows, V)
    correct = float(probe["mean_token_loss"])
    trainer = float(b["trainer_loss"])
    padded = b.get("padded_layout_loss")
    print(f"sequences: {len(seqs_full)}  lengths: {[len(s) for s in seqs_full]}  padded_len: {L}  "
          f"logit rows: {rows}  targets: {b['num_targets']}")
    print(f"per-sequence mean token loss (Dolphin, unbatched): {correct:.6f}")
    print(f"trainer loss (as TPascalGPTTrainer scores it)    : {trainer:.6f}   diff {trainer - correct:+.6f}")
    if padded is not None:
        print(f"padded-layout loss (row i*L+j)                    : {padded:.6f}   diff {padded - correct:+.6f}")

    # Cross-sequence leakage: batch rows of sequence i vs the same sequence forwarded alone
    leak = []
    if rows == len(probe["sequences"]) * L:
        for i, s in enumerate(probe["sequences"]):
            n = int(s["logits_rows"])
            alone = logits_all[int(s["logits_offset"]):int(s["logits_offset"]) + n * V].reshape(n, V)
            leak.append(float(np.abs(bl[i * L:i * L + n] - alone).max()))
        print("batch rows vs same sequence forwarded alone, max|dlogit| per sequence: "
              + ", ".join(f"{x:.2e}" for x in leak))
        print("   (sequence 0 sees no other sequence; non-zero values for later ones = attention across sequences)")
    else:
        print(f"batch logit rows ({rows}) != sequences x padded_len ({len(probe['sequences']) * L}): layout unknown")

    batch_models = {}
    if parity_ok:  # simulating the batch with the reference is only meaningful if the export is faithful
        inputs = [s["input_ids"] for s in probe["sequences"]]
        for iso in (False, True):
            sim = ref.forward_dolphin_batch(inputs, isolate=iso)
            if sim.shape == bl.shape:
                batch_models["isolated" if iso else "flattened"] = compare(bl, sim)["max_abs"]
        for k, v in batch_models.items():
            print(f"batch logits vs reference '{k}' concatenation: max|d| {v:.3e}")
    batch_ok = abs(trainer - correct) <= args.loss_tol and all(x <= args.tol for x in leak)
    print(f"\nbatched training path consistent with unbatched model: "
          f"{'YES' if batch_ok else 'NO  <-- the trainer optimises something other than the model it exports'}")
    report["batch_path"] = {"unbatched_loss": correct, "trainer_loss": trainer, "padded_layout_loss": padded,
                            "leak_max_abs_per_seq": leak, "consistent": batch_ok, "explained_by": batch_models}

    hr("Summary")
    print(f"export structure : {'OK' if not export_problems else 'PROBLEMS: ' + '; '.join(export_problems)}")
    print(f"forward parity   : {'PASS' if parity_ok else 'FAIL'}")
    print(f"batched loss     : {'consistent' if batch_ok else 'INCONSISTENT'}")
    with open(os.path.join(md, "parity_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"report: {os.path.join(md, 'parity_report.json')}")
    return 0 if parity_ok and not export_problems else 1


if __name__ == "__main__":
    sys.exit(main())
