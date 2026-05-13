import numpy as np
import sys
import json

def read_safetensors_header(filename: str):
    """Reads and decodes the JSON header from a .safetensors file."""
    try:
        with open(filename, "rb") as f:
            header_len_bytes = f.read(8)
            if len(header_len_bytes) < 8:
                print(f"Error: File '{filename}' is too small to be a valid safetensors file.")
                return None

            header_len = int.from_bytes(header_len_bytes, byteorder="little", signed=False)
            header_bytes = f.read(header_len)

            # SafeTensors spec pads header with ASCII spaces (0x20). Some legacy writers used NUL (0x00).
            # We strip only trailing padding bytes here (never touches valid JSON content).
            header_bytes = header_bytes.rstrip(b" \t\r\n\x00")

            header_str = header_bytes.decode("utf-8")
            return json.loads(header_str)

    except Exception as e:
        print(f"Error reading safetensors header: {e}")
        return None


def validate_model(filename: str):
    header = read_safetensors_header(filename)
    if header is None:
        return

    print(f"--- Hugging Face Compatibility Report for '{filename}' ---\n")

    # 1) Metadata
    print("1. METADATA:")
    metadata = header.get("__metadata__", {})
    if not metadata:
        print("   - WARNING: No '__metadata__' found.")
        num_layers = -1
        embed_dim = -1
        hidden_dim = -1
        vocab_size = -1
    else:
        try:
            num_layers = int(metadata.get("num_layers", -1))
            embed_dim = int(metadata.get("embed_dim", -1))
            hidden_dim = int(metadata.get("hidden_dim", embed_dim))  # default to embed_dim if missing
            vocab_size = int(metadata.get("vocab_size", -1))

            print(f"   - num_layers: {metadata.get('num_layers', 'N/A')}")
            print(f"   - embed_dim: {metadata.get('embed_dim', 'N/A')}")
            print(f"   - hidden_dim: {metadata.get('hidden_dim', 'N/A')}")
            print(f"   - vocab_size: {metadata.get('vocab_size', 'N/A')}")
            print(f"   - dtype: {metadata.get('dtype', 'N/A')}")
        except (ValueError, TypeError):
            print("   - ERROR: Essential metadata (num_layers/embed_dim/hidden_dim) are not valid integers.")
            return

    if num_layers <= 0 or embed_dim <= 0:
        print("   - ERROR: num_layers and embed_dim must be present and > 0 for architecture checks.")
        return

    # 2) Architecture conformance (your PascalGPT naming convention)
    print("\n2. ARCHITECTURE CONFORMANCE (Llama-like Standard):")
    required_patterns = [
        "model.embed_tokens.weight",
        "model.layers.{i}.self_attn.q_proj.weight",
        "model.layers.{i}.self_attn.k_proj.weight",
        "model.layers.{i}.self_attn.v_proj.weight",
        "model.layers.{i}.self_attn.o_proj.weight",
        "model.layers.{i}.mlp.w1.weight",
        "model.layers.{i}.mlp.w1.bias",
        "model.layers.{i}.mlp.w2.weight",
        "model.layers.{i}.mlp.w2.bias",
        "model.layers.{i}.input_layernorm.weight",
        "model.layers.{i}.input_layernorm.bias",
        "model.layers.{i}.post_attention_layernorm.weight",
        "model.layers.{i}.post_attention_layernorm.bias",
        "model.final_layer_norm.weight",
        "model.final_layer_norm.bias",
        "model.lm_head.weight",
        "model.lm_head.bias",
    ]

    expected_keys = set()
    for pattern in required_patterns:
        if "{i}" in pattern:
            for i in range(num_layers):
                expected_keys.add(pattern.format(i=i))
        else:
            expected_keys.add(pattern)

    actual_keys = set(key for key in header.keys() if key != "__metadata__")
    missing_keys = expected_keys - actual_keys
    extra_keys = actual_keys - expected_keys

    print(f"   - Expected {len(expected_keys)} tensors for {num_layers} layers.")
    print(f"   - Found {len(actual_keys)} tensors in the file.")
    if missing_keys:
        print(f"   - MISSING TENSORS ({len(missing_keys)}):")
        for key in sorted(list(missing_keys)):
            print(f"     - {key}")
    else:
        print("   - All expected tensors found! -> OK")

    if extra_keys:
        print(f"   - EXTRA TENSORS (not in standard) ({len(extra_keys)}):")
        for key in sorted(list(extra_keys)):
            print(f"     - {key}")
    else:
        print("   - No extra tensors found. -> OK")

    # If vocab_size is missing/invalid, infer from embed_tokens / lm_head shapes
    if vocab_size <= 0:
        embed_shape = header.get("model.embed_tokens.weight", {}).get("shape", [])
        lm_head_shape = header.get("model.lm_head.weight", {}).get("shape", [])
        inferred = -1
        if len(embed_shape) == 2:
            if embed_shape[0] == embed_dim:
                inferred = embed_shape[1]
            elif embed_shape[1] == embed_dim:
                inferred = embed_shape[0]
        if inferred <= 0 and len(lm_head_shape) == 2:
            if lm_head_shape[0] == embed_dim:
                inferred = lm_head_shape[1]
            elif lm_head_shape[1] == embed_dim:
                inferred = lm_head_shape[0]
        if inferred > 0:
            vocab_size = inferred
            print(f"   - Inferred vocab_size: {vocab_size} from tensor shapes.")
        else:
            print("   - WARNING: Could not infer vocab_size from tensor shapes.")

    # 3) Tensor details & consistency
    print("\n3. TENSOR DETAILS AND CONSISTENCY:")

    def is_layernorm_vector(shape_tuple):
        """HF expects LN gamma/beta as 1D (D,). Accept legacy row/col vectors too."""
        return shape_tuple == (embed_dim,) or shape_tuple == (1, embed_dim) or shape_tuple == (embed_dim, 1)

    for key in sorted(list(actual_keys)):
        tensor_info = header[key]
        shape_tuple = tuple(tensor_info.get("shape", []))
        dtype = tensor_info.get("dtype", "N/A")

        # Pretty formatting: 1D tensors display as [D] to match your report style
        if len(shape_tuple) == 1:
            shape_str = f"[{shape_tuple[0]}]"
        else:
            shape_str = str(shape_tuple)

        status = "OK"

        # Embeddings / lm_head weight
        if key in ("model.embed_tokens.weight", "model.lm_head.weight"):
            if vocab_size > 0:
                ok = (shape_tuple == (embed_dim, vocab_size)) or (shape_tuple == (vocab_size, embed_dim))
                if not ok:
                    status = f"SHAPE ERROR: Expected ({embed_dim}, {vocab_size}) or ({vocab_size}, {embed_dim})"

        # LayerNorm gamma/beta
        elif (".input_layernorm." in key) or (".post_attention_layernorm." in key) or (".final_layer_norm." in key):
            # Both weight and bias are vectors of embed_dim in HF conventions
            if not is_layernorm_vector(shape_tuple):
                status = f"SHAPE ERROR: Expected ({embed_dim},) (or legacy (1,{embed_dim})/({embed_dim},1))"

        # Self-attention projections
        elif ".self_attn." in key:
            if key.endswith(".weight"):
                if shape_tuple != (embed_dim, embed_dim):
                    status = f"SHAPE ERROR: Expected ({embed_dim}, {embed_dim})"
            elif key.endswith(".bias"):
                if shape_tuple != (embed_dim,):
                    status = f"SHAPE ERROR: Expected ({embed_dim},)"

        # MLP / FFN
        elif ".mlp." in key:
            # Your PascalGPT uses w1: embed_dim -> hidden_dim, w2: hidden_dim -> embed_dim
            if key.endswith("w1.weight"):
                ok = (shape_tuple == (embed_dim, hidden_dim)) or (shape_tuple == (hidden_dim, embed_dim))
                if not ok:
                    status = f"SHAPE ERROR: Expected ({embed_dim}, {hidden_dim}) or ({hidden_dim}, {embed_dim})"
            elif key.endswith("w2.weight"):
                ok = (shape_tuple == (hidden_dim, embed_dim)) or (shape_tuple == (embed_dim, hidden_dim))
                if not ok:
                    status = f"SHAPE ERROR: Expected ({hidden_dim}, {embed_dim}) or ({embed_dim}, {hidden_dim})"
            elif key.endswith("w1.bias"):
                if shape_tuple != (hidden_dim,):
                    status = f"SHAPE ERROR: Expected ({hidden_dim},)"
            elif key.endswith("w2.bias"):
                if shape_tuple != (embed_dim,):
                    status = f"SHAPE ERROR: Expected ({embed_dim},)"
            else:
                # Fallback: do not hard-fail unknown MLP tensors (keeps script future-proof)
                status = "OK"

        # Generic bias tensors
        elif key.endswith(".bias"):
            # If it's not caught above, assume bias is 1D
            if len(shape_tuple) != 1:
                status = "SHAPE ERROR: Expected 1D bias tensor"

        print(f"   - {key}: Shape={shape_str}, Dtype={dtype} -> {status}")

    print("\n--- End of Report ---")


if __name__ == "__main__":
    print("🤗 Huffing Face safetensors file validator for PascalGPT")
    print("")
    if len(sys.argv) != 2:
        print("Usage: python validate_safetensors.py <path/to/your/model.safetensors>")
    else:
        validate_model(sys.argv[1])
