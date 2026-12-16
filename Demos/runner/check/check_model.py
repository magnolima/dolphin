"""R2 GPU parity. Run from the repository root with the Win64 model probe built."""

import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "trainer/parity"))
from dolphin_reference import DolphinReference

OUTPUT = Path("output")
BASELINE = OUTPUT / "model/reddit-posts_gpu"
PROBE = OUTPUT / "model_probe.exe"
TOL = 2e-3  # Same absolute bound as hf_check.py vs Dolphin.
ACTIVATIONS = ("gelu_new", "relu", "silu", "leaky_relu", "elu", "selu")


def compare(model, probe, work, expected, causal=True):
    result = work / "logits.f32"
    subprocess.run([PROBE, model, probe, result], check=True)
    data = np.fromfile(result, dtype="<f4")
    offset = 0
    worst = 0.0
    cache_diff = 0.0
    for ref in expected:
        size = ref.size * (3 if causal else 1)
        rows = data[offset:offset + size].reshape(-1, *ref.shape)
        offset += size
        if not np.isfinite(rows).all() or not np.isfinite(ref).all():
            raise AssertionError("Non-finite logits")
        worst = max(worst, float(np.max(np.abs(rows - ref))))
        cache_diff = max(cache_diff, float(np.max(np.abs(rows - rows[-1]))))
    if offset != data.size or worst > TOL or cache_diff != 0:
        raise AssertionError(f"{model}: {data.size}/{offset} values, max diff {worst}, cache {cache_diff}")
    return worst


def baseline(work):
    probe = BASELINE / "parity_probe.json"
    spec = json.loads(probe.read_text(encoding="utf-8-sig"))
    logits = np.fromfile(BASELINE / spec["logits_file"], dtype="<f8")
    expected = []
    for seq in spec["sequences"]:
        start = seq["logits_offset"]
        count = seq["logits_rows"] * spec["vocab_size"]
        expected.append(logits[start:start + count].reshape(len(seq["input_ids"]), -1))
    worst = compare(BASELINE, probe, work, expected)
    print(f"Dolphin PASS: {len(expected)} sequences, {sum(x.size for x in expected)} logits, "
          f"max abs diff {worst:.9g}, cache diff 0")


def weights(cfg, rng):
    tensors = {}
    width = cfg["n_embd"]
    hidden = cfg["n_inner"]
    vocab = cfg["vocab_size"]

    def random(*shape):
        return rng.normal(0, 0.08, shape).astype(np.float32)

    def norm(name):
        tensors[name + ".weight"] = 1 + random(width)
        tensors[name + ".bias"] = random(width)

    def linear(name, rows, cols):
        tensors[name + ".weight"] = random(rows, cols)
        if cfg["use_bias"]:
            tensors[name + ".bias"] = random(rows)

    tensors["model.embed_tokens.weight"] = random(vocab, width)
    for i in range(cfg["n_layer"]):
        prefix = f"model.layers.{i}."
        norm(prefix + "input_layernorm")
        norm(prefix + "post_attention_layernorm")
        for proj in "qkvo":
            linear(prefix + "self_attn." + proj + "_proj", width, width)
        linear(prefix + "mlp.w1", hidden, width)
        linear(prefix + "mlp.w2", width, hidden)
    norm("model.final_layer_norm")
    linear("model.lm_head", vocab, width)
    return tensors


def variants(work):
    rng = np.random.default_rng(20261216)
    probe = work / "inputs.json"
    model = work / "model.safetensors"
    cfg = dict(model_type="pascalgpt", n_embd=30, n_head=3, n_inner=47, n_layer=2,
               vocab_size=67, n_positions=17, use_bias=True, layer_norm_epsilon=2e-5,
               pascalgpt_use_causal_mask=True, rope_theta=8192.0)

    def check(length):
        ids = rng.integers(0, cfg["vocab_size"], length).tolist()
        probe.write_text(json.dumps({"sequences": [{"input_ids": ids}]}))
        (work / "config.json").write_text(json.dumps(cfg))
        save_file(weights(cfg, rng), model)
        ref = DolphinReference.from_dir(work).forward(ids)
        try:
            return compare(model, probe, work, [ref], cfg["pascalgpt_use_causal_mask"])
        except Exception:
            print("Failed configuration:", cfg)
            raise

    worst = 0.0
    for activation, prenorm, rope in itertools.product(ACTIVATIONS, (True, False), (True, False)):
        cfg.update(activation_function=activation, pascalgpt_use_prenorm=prenorm,
                   pascalgpt_use_rope=rope, pascalgpt_use_absolute_pe=not rope)
        worst = max(worst, check(cfg["n_positions"]))
    print(f"24 activation/norm/position combinations PASS: max abs diff {worst:.9g}, cache diff 0")

    # Cross both the 128-key and 128-channel CUDA tile boundaries.
    cfg.update(n_embd=130, n_head=1, n_positions=133, use_bias=False,
               pascalgpt_use_absolute_pe=False, pascalgpt_use_rope=True)
    print(f"133 tokens, 130 channels, bias-free PASS: max abs diff {check(133):.9g}, cache diff 0")
    cfg.update(pascalgpt_use_rope=False, pascalgpt_use_causal_mask=False)
    print(f"Noncausal, no positions PASS: max abs diff {check(13):.9g}")

    # Reject the opposite matrix convention after the first layer has loaded.
    tensors = weights(cfg, rng)
    name = "model.layers.1.mlp.w1.weight"
    tensors[name] = tensors[name].T.copy()
    save_file(tensors, model)
    rejected = subprocess.run([PROBE, model, probe, work / "bad.f32"], capture_output=True)
    if rejected.returncode != 1 or f"shape mismatch: {name}".encode() not in rejected.stderr:
        raise AssertionError(f"Transposed matrix: {rejected.returncode}, {rejected.stderr!r}")
    print("Transposed SafeTensors matrix rejected PASS")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=OUTPUT) as directory:
        baseline(Path(directory))
        variants(Path(directory))
