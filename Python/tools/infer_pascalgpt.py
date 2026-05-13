import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

# --- 1. Import local modeling code ---
from modeling_pascalgpt import PascalGPTForCausalLM, PascalGPTConfig

# --- 2. Register the architecture ---
AutoConfig.register("pascalgpt", PascalGPTConfig)
AutoModelForCausalLM.register(PascalGPTConfig, PascalGPTForCausalLM)

# --- 3. Parse Command Line Arguments ---
if len(sys.argv) < 2:
    print("- Usage: python infer_pascalgpt.py <path_to_model_folder>")
    sys.exit(1)

model_path = sys.argv[1]

# --- 4. Load Tokenizer and Model (Do this ONCE before the loop) ---
print(f"» Loading model from: {model_path}")

try:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    print("* Model loaded successfully!\n")
except Exception as e:
    print(f"* Error loading model: {e}")
    sys.exit(1)

# --- 5. Interactive Inference Loop ---
print("=" * 40)
print("   CHAT MODE (Type /quit or /exit to stop)")
print("=" * 40)

while True:
    try:
        # Get input from user
        user_input = input("\n» User: ")
        
        # Check for exit commands
        if user_input.strip().lower() in ["/quit", "/exit"]:
            print("Exiting...")
            break

        # Skip if empty
        if not user_input.strip():
            continue

        # Tokenize
        inputs = tokenizer(user_input, return_tensors="pt").to(model.device)

        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=50,
                do_sample=True,
                top_k=50,
                top_p=0.95,
                temperature=0.7,
                pad_token_id=tokenizer.pad_token_id
            )

        # Decode and print only the new part (optional, but cleaner)
        # Option A: Print full text (Prompt + Answer)
        # full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # print(f"Model: {full_text}")

        # Option B: Print only the answer 
        # We calculate how long the input was and slice the output from there
        input_length = inputs['input_ids'].shape[1]
        generated_tokens = outputs[0][input_length:]
        generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        print(f"»» {generated_text}")

    except KeyboardInterrupt:
        # Allow Ctrl+C to exit gracefully
        print("\n\nExiting via KeyboardInterrupt...")
        break