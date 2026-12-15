"""Layer-by-layer comparison of Dolphin's forward pass with the NumPy reference (F12 diagnostics).

Reads parity_layers.f64 (written by ParityProbe.pas for probe sequence 0) and recomputes the same
stages from the exported safetensors. The first stage whose error jumps is where Dolphin's math
and the exported model part ways.

    python Demos\\trainer\\parity\\layer_diff.py output\\model\\<name>
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dolphin_reference import DolphinReference  # noqa: E402


def mean_attn_probs(ref: DolphinReference, x: np.ndarray, prefix: str) -> np.ndarray:
    cfg = ref.cfg
    n = x.shape[0]
    q = ref._linear(x, prefix + ".q_proj")
    k = ref._linear(x, prefix + ".k_proj")
    hd = cfg.head_dim
    acc = np.zeros((n, n))
    for h in range(cfg.n_head):
        sl = slice(h * hd, (h + 1) * hd)
        s = q[:, sl] @ k[:, sl].T / math.sqrt(hd)
        s = np.where(np.triu(np.ones((n, n)), 1) > 0, -1e9, s)
        s = s - s.max(axis=-1, keepdims=True)
        p = np.exp(s)
        acc += p / p.sum(axis=-1, keepdims=True)
    return acc / cfg.n_head


def main() -> int:
    d = sys.argv[1]
    probe = json.load(open(os.path.join(d, "parity_probe.json"), encoding="utf-8-sig"))
    if "layers" not in probe:
        print("parity_probe.json has no layer trace (rebuild the trainer with the F12 probe)")
        return 2
    raw = np.fromfile(os.path.join(d, probe["layers_file"]), dtype="<f8")
    got = {L["name"]: raw[L["offset"]: L["offset"] + L["rows"] * L["cols"]].reshape(L["rows"], L["cols"])
           for L in probe["layers"]}

    ref = DolphinReference.from_dir(d, probe.get("safetensors"))
    cfg = ref.cfg
    seq = int(probe.get("layers_seq", 0))
    print(f"layer trace of sequence {seq}")
    ids = np.asarray(probe["sequences"][seq]["input_ids"], dtype=np.int64)
    pos = np.arange(len(ids), dtype=np.float64)
    want: dict[str, np.ndarray] = {}
    x = ref._w("model.embed_tokens.weight")[ids]
    if cfg.use_ape:
        x = x + ref.sinusoidal_pe(pos)
    want["embed"] = x
    for b in range(cfg.n_layer):
        p = f"model.layers.{b}"
        if not cfg.prenorm:
            print("layer_diff.py only implements pre-norm")
            return 2
        ln1 = ref._ln(x, p + ".input_layernorm")
        want[f"block{b}.ln1"] = ln1
        want[f"block{b}.attn_probs_mean"] = mean_attn_probs(ref, ln1, p + ".self_attn")
        x = x + ref._attn(ln1, p + ".self_attn", pos, 0)
        want[f"block{b}.resid_attn"] = x
        ln2 = ref._ln(x, p + ".post_attention_layernorm")
        want[f"block{b}.ln2"] = ln2
        x = x + ref._ffn(ln2, p + ".mlp")
        want[f"block{b}.out"] = x
    x = ref._ln(x, "model.final_layer_norm")
    want["final_ln"] = x
    want["logits"] = ref._linear(x, "model.lm_head")

    print(f"sequence 0: {len(ids)} tokens\n")
    print(f"{'stage':28s} {'max|d|':>10s} {'pos0 max|d|':>12s}  worst position")
    for L in probe["layers"]:
        name = L["name"]
        g, w = got[name], want.get(name)
        if w is None:
            print(f"{name:28s} (no reference)")
            continue
        if g.shape != w.shape:
            print(f"{name:28s} SHAPE MISMATCH dolphin {g.shape} ref {w.shape}")
            continue
        diff = np.abs(g - w)
        per_row = diff.max(axis=1)
        print(f"{name:28s} {diff.max():10.3e} {per_row[0]:12.3e}  {int(per_row.argmax())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
