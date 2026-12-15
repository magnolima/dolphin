"""
Self-test for dolphin_reference.py: builds a random synthetic export, then checks the
NumPy reference against an implementation made of torch primitives (nn.LayerNorm,
F.scaled_dot_product_attention, F.gelu(approximate='tanh')). Also round-trips the
safetensors reader. Run: python Demos/trainer/parity/selftest_reference.py
"""
import json
import os
import struct
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dolphin_reference import DolphinReference, RefConfig, load_safetensors  # noqa: E402


def write_safetensors(path, tensors):
    header, blobs, off = {}, [], 0
    for k, v in tensors.items():
        b = v.astype("<f4").tobytes()
        header[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def torch_forward(t, cfg, ids, use_ape, use_rope):
    T = {k: torch.tensor(v, dtype=torch.float64) for k, v in t.items()}
    n, d, H = len(ids), cfg["n_embd"], cfg["n_head"]
    hd = d // H
    x = T["model.embed_tokens.weight"][torch.tensor(ids)]
    if use_ape:
        pos = torch.arange(n, dtype=torch.float64)[:, None]
        j = torch.arange(d)
        ang = pos / torch.pow(torch.tensor(10000.0, dtype=torch.float64), (2 * (j // 2)).double() / d)
        x = x + torch.where(j % 2 == 0, torch.sin(ang), torch.cos(ang))

    def lin(x, p):
        return F.linear(x, T[p + ".weight"], T.get(p + ".bias"))

    def ln(x, p):
        return F.layer_norm(x, (d,), T[p + ".weight"], T[p + ".bias"], eps=1e-5)

    def rope(m):  # m: [H, n, hd], interleaved pairs, written with complex numbers
        inv = 10000.0 ** (-torch.arange(0, hd, 2, dtype=torch.float64) / hd)
        th = torch.arange(n, dtype=torch.float64)[:, None] * inv[None, :]
        c = torch.view_as_complex(m.reshape(H, n, hd // 2, 2).contiguous())
        return torch.view_as_real(c * torch.polar(torch.ones_like(th), th)).reshape(H, n, hd)

    for i in range(cfg["n_layer"]):
        p = f"model.layers.{i}"
        h = ln(x, p + ".input_layernorm")
        q, k, v = (lin(h, f"{p}.self_attn.{z}_proj").view(n, H, hd).transpose(0, 1) for z in "qkv")
        if use_rope:
            q, k = rope(q), rope(k)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(0, 1).reshape(n, d)
        x = x + lin(a, p + ".self_attn.o_proj")
        h = ln(x, p + ".post_attention_layernorm")
        x = x + lin(F.gelu(lin(h, p + ".mlp.w1"), approximate="tanh"), p + ".mlp.w2")
    return lin(ln(x, "model.final_layer_norm"), "model.lm_head").numpy()


def main():
    rng = np.random.default_rng(0)
    V, d, H, L, ff = 50, 16, 2, 2, 40
    t = {"model.embed_tokens.weight": rng.normal(0, 0.5, (V, d)),
         "model.final_layer_norm.weight": rng.normal(1, 0.1, d), "model.final_layer_norm.bias": rng.normal(0, 0.1, d),
         "model.lm_head.weight": rng.normal(0, 0.3, (V, d)), "model.lm_head.bias": rng.normal(0, 0.1, V)}
    for i in range(L):
        p = f"model.layers.{i}."
        for z in "qkvo":
            t[p + f"self_attn.{z}_proj.weight"] = rng.normal(0, 0.3, (d, d))
            t[p + f"self_attn.{z}_proj.bias"] = rng.normal(0, 0.1, d)
        t[p + "mlp.w1.weight"], t[p + "mlp.w1.bias"] = rng.normal(0, 0.3, (ff, d)), rng.normal(0, 0.1, ff)
        t[p + "mlp.w2.weight"], t[p + "mlp.w2.bias"] = rng.normal(0, 0.3, (d, ff)), rng.normal(0, 0.1, d)
        for ln in ("input_layernorm", "post_attention_layernorm"):
            t[p + ln + ".weight"], t[p + ln + ".bias"] = rng.normal(1, 0.1, d), rng.normal(0, 0.1, d)
    t = {k: v.astype(np.float32).astype(np.float64) for k, v in t.items()}  # values exactly representable in F32

    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        st = os.path.join(tmp, "m.safetensors")
        write_safetensors(st, t)
        back, _ = load_safetensors(st)
        rt = max(float(np.abs(back[k] - t[k]).max()) for k in t)
        print(f"safetensors round trip max|d| = {rt:.1e}")
        ok &= rt == 0.0
        ids = list(rng.integers(0, V, 12))
        for ape, rp in ((True, False), (False, True)):
            cfgj = {"vocab_size": V, "n_embd": d, "n_layer": L, "n_head": H, "n_inner": ff,
                    "activation_function": "gelu_new", "layer_norm_epsilon": 1e-5, "pascalgpt_use_prenorm": True,
                    "pascalgpt_use_causal_mask": True, "pascalgpt_use_rope": rp, "rope_theta": 10000.0,
                    "pascalgpt_use_absolute_pe": ape}
            with open(os.path.join(tmp, "config.json"), "w") as f:
                json.dump(cfgj, f)
            ref = DolphinReference(RefConfig.from_json(os.path.join(tmp, "config.json")), back)
            err = float(np.abs(ref.forward(ids) - torch_forward(t, cfgj, ids, ape, rp)).max())
            print(f"APE={ape!s:5} RoPE={rp!s:5}: reference vs torch max|dlogit| = {err:.2e}")
            ok &= err < 1e-9
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
