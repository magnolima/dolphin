# pascalgpt/modeling_pascalgpt.py

import torch
import torch.nn as nn
from transformers import PreTrainedModel
from transformers.activations import ACT2FN
from .configuration_pascalgpt import PascalGPTConfig  # optional but clean

class PascalGPTMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.w1 = nn.Linear(config.n_embd, config.n_inner, bias=False)
        self.w2 = nn.Linear(config.n_inner, config.n_embd, bias=False)
        self.act = ACT2FN[config.activation_function]

    def forward(self, x):
        return self.w2(self.act(self.w1(x)))

class PascalGPTAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.q_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.k_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.v_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.o_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.num_heads = config.n_head
        self.head_dim = config.n_embd // config.n_head

    def forward(self, hidden_states, attention_mask=None):
        B, L, D = hidden_states.shape
        q = self.q_proj(hidden_states).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if attention_mask is not None:
            attn = attn + attention_mask
        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(out)

class PascalGPTBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.post_attention_layernorm = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.self_attn = PascalGPTAttention(config)
        self.mlp = PascalGPTMLP(config)
        self.use_prenorm = config.pascalgpt_use_prenorm

    def forward(self, hidden_states, attention_mask=None):
        # Pre-norm path (your default)
        attn_input = self.input_layernorm(hidden_states) if self.use_prenorm else hidden_states
        attn_out = self.self_attn(attn_input, attention_mask)
        hidden_states = hidden_states + attn_out

        mlp_input = self.post_attention_layernorm(hidden_states) if self.use_prenorm else hidden_states
        mlp_out = self.mlp(mlp_input)
        hidden_states = hidden_states + mlp_out
        return hidden_states

class PascalGPTForCausalLM(PreTrainedModel):
    config_class = PascalGPTConfig  # optional
    base_model_prefix = "model"

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.n_embd)
        self.layers = nn.ModuleList([PascalGPTBlock(config) for _ in range(config.n_layer)])
        self.final_layer_norm = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.use_causal_mask = config.pascalgpt_use_causal_mask

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        hidden = self.embed_tokens(input_ids)

        # Build causal mask if needed
        if self.use_causal_mask and attention_mask is None:
            L = input_ids.shape[1]
            attention_mask = torch.tril(torch.ones(L, L, dtype=hidden.dtype, device=hidden.device))
            attention_mask = (attention_mask - 1.0) * 1e9
            attention_mask = attention_mask.unsqueeze(0).unsqueeze(1)  # [1, 1, L, L]

        for layer in self.layers:
            hidden = layer(hidden, attention_mask)

        hidden = self.final_layer_norm(hidden)
        logits = self.lm_head(hidden)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(shift_logits.view(-1, self.config.vocab_size), shift_labels.view(-1))

        return {"logits": logits, "loss": loss}

# Optional: config class (for completeness)
class PascalGPTConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)