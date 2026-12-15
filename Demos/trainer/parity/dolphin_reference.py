"""
Independent NumPy (float64) re-implementation of the Dolphin / PascalGPT forward pass,
driven only by the exported files: <model>.safetensors + config.json.

It mirrors what the Delphi code does (see Demos/PLAN_REVIEW.md, "Reference semantics"):

  x  = E[ids] (+ sinusoidal APE[pos] when pascalgpt_use_absolute_pe)
  per layer, pre-norm:   x = x + Attn(LN1(x));  x = x + FFN(LN2(x))
             post-norm:  x = LN1(x + Attn(x));  x = LN2(x + FFN(x))
  logits = LN_final(x) @ W_lm^T + b_lm

  LayerNorm : biased variance, eps = layer_norm_epsilon (1e-5)
  Attention : y = x @ W^T (+b); heads are contiguous column slices; scores = q k^T / sqrt(hd);
              causal mask -1e9 above the diagonal; RoPE (optional) rotates interleaved pairs
              (2i, 2i+1) with inv_freq_i = theta^(-2i/hd) per head on q and k.
  FFN       : act(x @ W1^T + b1) @ W2^T + b2, act from activation_function (gelu_new = tanh GELU)

No dependency on torch or transformers: numpy only.
"""
from __future__ import annotations

import json
import math
import os
import struct
from dataclasses import dataclass, field

import numpy as np

_ST_DTYPES = {
    "F64": np.float64, "F32": np.float32, "F16": np.float16,
    "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8, "U8": np.uint8,
}


def load_safetensors(path: str) -> tuple[dict[str, np.ndarray], dict]:
    """Minimal safetensors reader. Returns (tensors as float64 where float, metadata)."""
    with open(path, "rb") as f:
        raw = f.read()
    (hlen,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + hlen].decode("utf-8"))
    base = 8 + hlen
    meta = header.pop("__metadata__", {}) or {}
    out: dict[str, np.ndarray] = {}
    for name, info in header.items():
        dt = info["dtype"]
        if dt == "BF16":
            begin, end = info["data_offsets"]
            u16 = np.frombuffer(raw, dtype="<u2", count=(end - begin) // 2, offset=base + begin)
            arr = (u16.astype(np.uint32) << 16).view(np.float32)
        else:
            if dt not in _ST_DTYPES:
                raise ValueError(f"{name}: unsupported dtype {dt}")
            np_dt = np.dtype(_ST_DTYPES[dt]).newbyteorder("<")
            begin, end = info["data_offsets"]
            arr = np.frombuffer(raw, dtype=np_dt, count=(end - begin) // np_dt.itemsize, offset=base + begin)
        shape = tuple(info["shape"])
        arr = arr.reshape(shape) if shape else arr.reshape(())
        out[name] = arr.astype(np.float64) if arr.dtype.kind == "f" else arr.copy()
    return out, meta


def _act(name: str):
    name = (name or "gelu_new").lower()
    if name in ("gelu_new", "gelu_pytorch_tanh", "gelu_fast"):
        c = math.sqrt(2.0 / math.pi)
        return lambda x: 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x ** 3)))
    if name == "gelu":  # exact erf GELU (Dolphin does NOT use this; kept for diagnostics)
        from math import erf
        verf = np.vectorize(erf)
        return lambda x: 0.5 * x * (1.0 + verf(x / math.sqrt(2.0)))
    if name == "relu":
        return lambda x: np.maximum(x, 0.0)
    if name in ("silu", "swish"):
        return lambda x: x / (1.0 + np.exp(-x))
    if name == "leaky_relu":
        return lambda x: np.where(x > 0, x, 0.01 * x)
    if name == "elu":
        return lambda x: np.where(x > 0, x, np.expm1(x))
    if name == "selu":
        a, s = 1.6732632423543772, 1.0507009873554805
        return lambda x: s * np.where(x > 0, x, a * np.expm1(x))
    raise ValueError(f"unknown activation_function {name!r}")


@dataclass
class RefConfig:
    vocab_size: int
    n_embd: int
    n_layer: int
    n_head: int
    n_inner: int
    activation: str = "gelu_new"
    eps: float = 1e-5
    prenorm: bool = True
    causal: bool = True
    use_rope: bool = False
    rope_theta: float = 10000.0
    use_ape: bool = True
    assumed: list[str] = field(default_factory=list)  # keys missing from config.json

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @classmethod
    def from_json(cls, path: str) -> "RefConfig":
        with open(path, "r", encoding="utf-8-sig") as f:
            c = json.load(f)
        assumed: list[str] = []

        def get(key, default):
            if key not in c:
                assumed.append(f"{key}={default!r}")
                return default
            return c[key]

        n_embd = int(c["n_embd"])
        use_rope = bool(get("pascalgpt_use_rope", False))
        return cls(
            vocab_size=int(c["vocab_size"]),
            n_embd=n_embd,
            n_layer=int(c["n_layer"]),
            n_head=int(c["n_head"]),
            n_inner=int(get("n_inner", 4 * n_embd)),
            activation=str(get("activation_function", "gelu_new")),
            eps=float(get("layer_norm_epsilon", 1e-5)),
            prenorm=bool(get("pascalgpt_use_prenorm", True)),
            causal=bool(get("pascalgpt_use_causal_mask", True)),
            use_rope=use_rope,
            rope_theta=float(get("rope_theta", 10000.0)),
            use_ape=bool(get("pascalgpt_use_absolute_pe", not use_rope)),
            assumed=assumed,
        )


class DolphinReference:
    """Forward pass of an exported Dolphin model, in float64."""

    def __init__(self, cfg: RefConfig, tensors: dict[str, np.ndarray]):
        self.cfg = cfg
        self.t = tensors
        self.act = _act(cfg.activation)

    @classmethod
    def from_dir(cls, model_dir: str, safetensors_name: str | None = None) -> "DolphinReference":
        cfg = RefConfig.from_json(os.path.join(model_dir, "config.json"))
        if safetensors_name is None:
            cands = [f for f in os.listdir(model_dir) if f.endswith(".safetensors")]
            if len(cands) != 1:
                raise FileNotFoundError(f"expected exactly one .safetensors in {model_dir}, found {cands}")
            safetensors_name = cands[0]
        tensors, _ = load_safetensors(os.path.join(model_dir, safetensors_name))
        return cls(cfg, tensors)

    # ---------- building blocks ----------
    def _w(self, name: str) -> np.ndarray:
        return self.t[name]

    def _opt(self, name: str):
        return self.t.get(name)

    def _linear(self, x, prefix):
        y = x @ self._w(prefix + ".weight").T
        b = self._opt(prefix + ".bias")
        return y if b is None else y + b

    def _ln(self, x, prefix):
        mu = x.mean(axis=-1, keepdims=True)
        var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
        return (x - mu) / np.sqrt(var + self.cfg.eps) * self._w(prefix + ".weight") + self._w(prefix + ".bias")

    def sinusoidal_pe(self, positions: np.ndarray) -> np.ndarray:
        d = self.cfg.n_embd
        j = np.arange(d)
        denom = np.power(10000.0, (2 * (j // 2)) / d)
        ang = positions[:, None] / denom[None, :]
        return np.where(j % 2 == 0, np.sin(ang), np.cos(ang))

    def _rope(self, m: np.ndarray, positions: np.ndarray) -> np.ndarray:
        hd = m.shape[-1]
        i = np.arange(hd // 2)
        inv = np.exp(-math.log(self.cfg.rope_theta) * (2.0 * i) / hd)
        th = positions[:, None] * inv[None, :]
        c, s = np.cos(th), np.sin(th)
        x0, x1 = m[:, 0::2], m[:, 1::2]
        out = np.empty_like(m)
        out[:, 0::2] = x0 * c - x1 * s
        out[:, 1::2] = x0 * s + x1 * c
        return out

    def _attn(self, x, prefix, rope_pos, block):
        cfg = self.cfg
        n = x.shape[0]
        q = self._linear(x, prefix + ".q_proj")
        k = self._linear(x, prefix + ".k_proj")
        v = self._linear(x, prefix + ".v_proj")
        mask = np.zeros((n, n))
        if cfg.causal:
            mask[np.triu_indices(n, 1)] = -1e9
        if block and block < n:
            bi = np.arange(n) // block
            mask[bi[:, None] != bi[None, :]] = -1e9
        hd = cfg.head_dim
        out = np.empty_like(q)
        for h in range(cfg.n_head):
            sl = slice(h * hd, (h + 1) * hd)
            qh, kh, vh = q[:, sl], k[:, sl], v[:, sl]
            if cfg.use_rope:
                qh, kh = self._rope(qh, rope_pos), self._rope(kh, rope_pos)
            s = qh @ kh.T / math.sqrt(hd)
            # Dolphin overwrites masked scores with -1e9 (not additive); identical after softmax
            s = np.where(mask < 0, -1e9, s)
            s = s - s.max(axis=-1, keepdims=True)
            p = np.exp(s)
            p /= p.sum(axis=-1, keepdims=True)
            out[:, sl] = p @ vh
        return self._linear(out, prefix + ".o_proj")

    def _ffn(self, x, prefix):
        return self._linear(self.act(self._linear(x, prefix + ".w1")), prefix + ".w2")

    # ---------- public ----------
    def forward_rows(self, ids: np.ndarray, ape_pos: np.ndarray, rope_pos: np.ndarray, block: int = 0) -> np.ndarray:
        """Forward a flat token row [N] with explicit positions. Returns logits [N, V]."""
        cfg = self.cfg
        x = self._w("model.embed_tokens.weight")[ids]
        if cfg.use_ape:
            x = x + self.sinusoidal_pe(ape_pos.astype(np.float64))
        rope_pos = rope_pos.astype(np.float64)
        for i in range(cfg.n_layer):
            p = f"model.layers.{i}"
            if cfg.prenorm:
                x = x + self._attn(self._ln(x, p + ".input_layernorm"), p + ".self_attn", rope_pos, block)
                x = x + self._ffn(self._ln(x, p + ".post_attention_layernorm"), p + ".mlp")
            else:
                x = self._ln(x + self._attn(x, p + ".self_attn", rope_pos, block), p + ".input_layernorm")
                x = self._ln(x + self._ffn(x, p + ".mlp"), p + ".post_attention_layernorm")
        x = self._ln(x, "model.final_layer_norm")
        return self._linear(x, "model.lm_head")

    def forward(self, ids) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64)
        pos = np.arange(len(ids))
        return self.forward_rows(ids, pos, pos)

    def forward_dolphin_batch(self, seqs: list[list[int]], isolate: bool, pad_id: int = 0) -> np.ndarray:
        """What Dolphin's batched forward computes: sequences padded to the longest one and
        concatenated into ONE row; APE positions restart per sequence, RoPE positions run over
        the whole concatenation, causal attention spans sequences unless isolate=True."""
        L = max(len(s) for s in seqs)
        ids = np.full((len(seqs), L), pad_id, dtype=np.int64)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = s
        flat = ids.reshape(-1)
        ape = np.tile(np.arange(L), len(seqs))
        rope = np.arange(len(flat))
        return self.forward_rows(flat, ape, rope, block=L if isolate else 0)


def nll(logits: np.ndarray, targets) -> np.ndarray:
    """Per-row -log softmax(logits)[target]."""
    targets = np.asarray(targets, dtype=np.int64)
    m = logits.max(axis=-1, keepdims=True)
    lse = (m + np.log(np.exp(logits - m).sum(axis=-1, keepdims=True)))[:, 0]
    return lse - logits[np.arange(len(targets)), targets]
