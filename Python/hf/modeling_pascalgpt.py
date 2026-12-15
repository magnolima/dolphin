"""Hugging Face model for checkpoints exported by Dolphin (PascalGPT).

Loaded through config.json's auto_map:
    AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True)

The forward pass is the one Dolphin trains and exports (checked against
Demos/trainer/parity/dolphin_reference.py by Demos/trainer/parity/hf_check.py):

    x = E[ids] (+ sinusoidal position table when pascalgpt_use_absolute_pe)
    pre-norm : x = x + Attn(LN1(x));  x = x + MLP(LN2(x))
    post-norm: x = LN1(x + Attn(x));  x = LN2(x + MLP(x))
    logits = lm_head(LN_final(x))

    Attention: q/k/v/o projections (with bias when use_bias); heads are contiguous slices; scores
               q k^T / sqrt(head_dim); RoPE (optional) rotates interleaved pairs (2i, 2i+1) of each
               head with inv_freq_i = rope_theta^(-2i/head_dim). Masked scores are set to -1e9.
    MLP      : act(x W1^T + b1) W2^T + b2

Weight names match the safetensors written by Dolphin (model.embed_tokens, model.layers.N.self_attn.q_proj,
..., model.final_layer_norm, model.lm_head), so loading reports no missing or unexpected keys.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast

try:  # package import (trust_remote_code) or plain module import (tests)
    from .configuration_pascalgpt import PascalGPTConfig
except ImportError:  # pragma: no cover
    from configuration_pascalgpt import PascalGPTConfig

MASK_VALUE = -1e9  # what Dolphin writes into masked attention scores


def _activation(name: str):
    name = (name or "gelu_new").lower()
    if name in ("gelu_new", "gelu_pytorch_tanh", "gelu_fast"):  # Dolphin's GELU is the tanh form
        return lambda x: F.gelu(x, approximate="tanh")
    if name == "gelu":
        return F.gelu
    if name == "relu":
        return F.relu
    if name in ("silu", "swish"):
        return F.silu
    if name == "leaky_relu":
        return lambda x: F.leaky_relu(x, 0.01)
    if name == "elu":
        return lambda x: F.elu(x, 1.0)
    if name == "selu":
        return F.selu
    raise ValueError(f"unknown activation_function {name!r}")


def sinusoidal_table(positions: torch.Tensor, dim: int, dtype: torch.dtype) -> torch.Tensor:
    """PE[pos, j] = sin(pos / 10000^(2*(j//2)/dim)) for even j, cos(...) for odd j (Dolphin's table)."""
    j = torch.arange(dim, device=positions.device, dtype=torch.float64)
    denom = torch.pow(10000.0, (2 * torch.div(j, 2, rounding_mode="floor")) / dim)
    ang = positions.to(torch.float64)[..., None] / denom
    pe = torch.where(j.long() % 2 == 0, torch.sin(ang), torch.cos(ang))
    return pe.to(dtype)


def apply_rope_interleaved(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    """x: [B, H, L, hd]; positions: [B, L]. Rotates pairs (2i, 2i+1) by pos * theta^(-2i/hd)."""
    hd = x.shape[-1]
    i = torch.arange(hd // 2, device=x.device, dtype=torch.float64)
    inv = torch.exp(-math.log(theta) * (2.0 * i) / hd)
    ang = positions.to(torch.float64)[:, None, :, None] * inv  # [B, 1, L, hd/2]
    cos, sin = torch.cos(ang).to(x.dtype), torch.sin(ang).to(x.dtype)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x0 * cos - x1 * sin
    out[..., 1::2] = x0 * sin + x1 * cos
    return out


class PascalGPTAttention(nn.Module):
    def __init__(self, config: PascalGPTConfig, layer_idx: int):
        super().__init__()
        d, bias = config.n_embd, config.use_bias
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.head_dim = d // config.n_head
        self.use_rope = config.pascalgpt_use_rope
        self.rope_theta = config.rope_theta
        self.q_proj = nn.Linear(d, d, bias=bias)
        self.k_proj = nn.Linear(d, d, bias=bias)
        self.v_proj = nn.Linear(d, d, bias=bias)
        self.o_proj = nn.Linear(d, d, bias=bias)

    def _heads(self, t: torch.Tensor) -> torch.Tensor:
        b, n, _ = t.shape
        return t.view(b, n, self.n_head, self.head_dim).transpose(1, 2)

    def forward(self, x, mask, positions, past_key_values: Optional[Cache]):
        q, k, v = self._heads(self.q_proj(x)), self._heads(self.k_proj(x)), self._heads(self.v_proj(x))
        if self.use_rope:
            q = apply_rope_interleaved(q, positions, self.rope_theta)
            k = apply_rope_interleaved(k, positions, self.rope_theta)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(~mask, MASK_VALUE)
        probs = scores.softmax(dim=-1)
        out = torch.matmul(probs, v).transpose(1, 2).reshape(x.shape)
        return self.o_proj(out)


class PascalGPTMLP(nn.Module):
    def __init__(self, config: PascalGPTConfig):
        super().__init__()
        self.w1 = nn.Linear(config.n_embd, config.n_inner, bias=config.use_bias)
        self.w2 = nn.Linear(config.n_inner, config.n_embd, bias=config.use_bias)
        self.act = _activation(config.activation_function)

    def forward(self, x):
        return self.w2(self.act(self.w1(x)))


class PascalGPTBlock(nn.Module):
    def __init__(self, config: PascalGPTConfig, layer_idx: int):
        super().__init__()
        self.prenorm = config.pascalgpt_use_prenorm
        self.input_layernorm = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.self_attn = PascalGPTAttention(config, layer_idx)
        self.post_attention_layernorm = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.mlp = PascalGPTMLP(config)

    def forward(self, x, mask, positions, past_key_values):
        if self.prenorm:
            x = x + self.self_attn(self.input_layernorm(x), mask, positions, past_key_values)
            return x + self.mlp(self.post_attention_layernorm(x))
        x = self.input_layernorm(x + self.self_attn(x, mask, positions, past_key_values))
        return self.post_attention_layernorm(x + self.mlp(x))


class PascalGPTInner(nn.Module):
    """Holds every exported tensor under the names Dolphin writes (model.*, including model.lm_head)."""

    def __init__(self, config: PascalGPTConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.n_embd)
        self.layers = nn.ModuleList([PascalGPTBlock(config, i) for i in range(config.n_layer)])
        self.final_layer_norm = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=config.use_bias)


class PascalGPTPreTrainedModel(PreTrainedModel):
    config_class = PascalGPTConfig
    base_model_prefix = "model"
    _no_split_modules = ["PascalGPTBlock"]
    _supports_cache_class = True

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(0.0, std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(0.0, std)
        elif isinstance(module, nn.LayerNorm):
            module.weight.data.fill_(1.0)
            module.bias.data.zero_()


class PascalGPTForCausalLM(PascalGPTPreTrainedModel, GenerationMixin):
    _tied_weights_keys = []

    def __init__(self, config: PascalGPTConfig):
        super().__init__(config)
        self.model = PascalGPTInner(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.model.lm_head

    def set_output_embeddings(self, value):
        self.model.lm_head = value

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        cfg = self.config
        use_cache = cfg.use_cache if use_cache is None else use_cache
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("pass exactly one of input_ids or inputs_embeds")
        x = self.model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        b, n = x.shape[:2]

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()
        past = past_key_values.get_seq_length() if past_key_values is not None else 0
        total = past + n

        if position_ids is None:
            if attention_mask is not None:
                # left padding: positions count real tokens only (what Dolphin sees for an unpadded text)
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)[:, -n:]
            else:
                position_ids = torch.arange(past, total, device=x.device).unsqueeze(0).expand(b, n)

        if cfg.pascalgpt_use_absolute_pe:
            x = x + sinusoidal_table(position_ids, cfg.n_embd, x.dtype)

        # boolean mask [B, 1, n, total]: True = may attend
        q_abs = torch.arange(past, total, device=x.device)
        k_abs = torch.arange(total, device=x.device)
        mask = None
        if cfg.pascalgpt_use_causal_mask:
            mask = (k_abs[None, :] <= q_abs[:, None])[None, None]
        if attention_mask is not None:
            keys = attention_mask[:, None, None, :total].bool()
            mask = keys if mask is None else (mask & keys)

        for layer in self.model.layers:
            x = layer(x, mask, position_ids, past_key_values if use_cache else None)
        logits = self.model.lm_head(self.model.final_layer_norm(x))

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                labels[:, 1:].reshape(-1).to(logits.device),
                ignore_index=-100,
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=past_key_values if use_cache else None)
