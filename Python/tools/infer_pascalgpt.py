"""Interactive generation with a model exported by the Dolphin trainer.

Usage:
    python infer_pascalgpt.py <model_folder>

The trainer writes everything transformers needs into the model folder (config.json with auto_map,
model.safetensors, configuration_pascalgpt.py, modeling_pascalgpt.py, tokenizer.json), so the model
loads with trust_remote_code; no local import is needed.
"""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

if len(sys.argv) < 2:
    print("- Usage: python infer_pascalgpt.py <path_to_model_folder>")
    sys.exit(1)

model_path = sys.argv[1]
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"» Loading model from: {model_path}")
try:
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True).to(device).eval()
except Exception as e:  # noqa: BLE001
    print(f"* Error loading model: {e}")
    sys.exit(1)
context = model.config.n_positions  # the context the model was trained on
print(f"* Model loaded ({sum(p.numel() for p in model.parameters()):,} parameters, context {context} tokens)\n")

print("=" * 40)
print("   CHAT MODE (Type /quit or /exit to stop)")
print("=" * 40)

while True:
    try:
        user_input = input("\n» User: ")
    except (EOFError, KeyboardInterrupt):
        print("\nExiting...")
        break
    if user_input.strip().lower() in ["/quit", "/exit"]:
        print("Exiting...")
        break
    if not user_input.strip():
        continue

    # keep prompt + answer inside the trained context
    ids = tokenizer(user_input, return_tensors="pt").input_ids[:, -(context - 1):].to(device)
    with torch.no_grad():
        out = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=max(1, min(50, context - ids.shape[1])),
            do_sample=True,
            top_k=50,
            top_p=0.95,
            temperature=0.7,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    print(f"»» {tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)}")
