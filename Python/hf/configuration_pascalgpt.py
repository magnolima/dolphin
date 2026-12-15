"""Hugging Face configuration for models exported by Dolphin (PascalGPT).

Loaded through config.json's auto_map:
    AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
"""
from transformers import PretrainedConfig


class PascalGPTConfig(PretrainedConfig):
    model_type = "pascalgpt"
    keys_to_ignore_at_inference = ["past_key_values"]
    # GPT-2 field names as written by Dolphin, standard names as aliases
    attribute_map = {
        "hidden_size": "n_embd",
        "num_hidden_layers": "n_layer",
        "num_attention_heads": "n_head",
        "max_position_embeddings": "n_positions",
        "intermediate_size": "n_inner",
    }

    def __init__(
        self,
        vocab_size=5000,
        n_embd=128,
        n_layer=2,
        n_head=4,
        n_positions=64,
        n_inner=None,
        activation_function="gelu_new",
        layer_norm_epsilon=1e-5,
        initializer_range=0.02,
        use_bias=True,
        pascalgpt_use_prenorm=True,
        pascalgpt_use_causal_mask=True,
        pascalgpt_use_rope=False,
        pascalgpt_rope_layout="interleaved",
        rope_theta=10000.0,
        pascalgpt_use_absolute_pe=None,
        use_cache=True,
        pad_token_id=256,
        unk_token_id=257,
        bos_token_id=258,
        eos_token_id=259,
        tie_word_embeddings=False,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_positions = n_positions
        self.n_inner = n_inner if n_inner is not None else 4 * n_embd
        self.activation_function = activation_function
        self.layer_norm_epsilon = layer_norm_epsilon
        self.initializer_range = initializer_range
        self.use_bias = use_bias
        self.pascalgpt_use_prenorm = pascalgpt_use_prenorm
        self.pascalgpt_use_causal_mask = pascalgpt_use_causal_mask
        self.pascalgpt_use_rope = pascalgpt_use_rope
        self.pascalgpt_rope_layout = pascalgpt_rope_layout
        self.rope_theta = rope_theta
        # Dolphin's default: absolute (sinusoidal) positions unless RoPE is used
        self.pascalgpt_use_absolute_pe = (not pascalgpt_use_rope) if pascalgpt_use_absolute_pe is None \
            else pascalgpt_use_absolute_pe
        self.use_cache = use_cache
        self.unk_token_id = unk_token_id
        if n_embd % n_head:
            raise ValueError(f"n_embd ({n_embd}) must be divisible by n_head ({n_head})")
        if pascalgpt_use_rope and pascalgpt_rope_layout != "interleaved":
            raise ValueError(f"unsupported pascalgpt_rope_layout {pascalgpt_rope_layout!r} (Dolphin uses 'interleaved')")
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
