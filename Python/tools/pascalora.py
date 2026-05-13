#!/usr/bin/env python3
"""
PascaLoRa.py
Fine-tune a PascalGPT-trained model using LoRA.

Usage:
  python PascaLoRa.py \
    --base_model ./my_pascalgpt_model \
    --dataset ./new_dataset.jsonl \
    --output_dir ./pascalgpt-lora-adapters \
    --lora_r 32 \
    --lora_alpha 64 \
    --batch_size 4 \
    --epochs 3

Assumes your base model has:
  - config.json (with num_layers, embed_dim, hidden_dim, etc.)
  - model.safetensors or pytorch_model.bin
  - tokenizer.json (or uses AutoTokenizer fallback)
"""
#
# PascalGPT/
# ├── models/
# │   └── model_name/          
# │       ├── config.json
# │       └── model.safetensors
# ├── tools/
# │   └── PascaLoRa.py
# ├── examples/
# │   └── new_task.jsonl ... etc
# └── README.md


import argparse
import json
import os
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType
import torch

def load_dataset_from_jsonl(path: str) -> Dataset:
    """Load a dataset from a .jsonl file with 'text' field."""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return Dataset.from_list(data)

def main():
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for PascalGPT models")
    parser.add_argument("--base_model", type=str, required=True, help="Path to base PascalGPT model (with config.json and weights)")
    parser.add_argument("--dataset", type=str, required=True, help="Path to .jsonl dataset (each line: {\"text\": \"...\"})")
    parser.add_argument("--output_dir", type=str, default="./pascalgpt-lora", help="Output directory for LoRA adapter")
    parser.add_argument("--tokenizer", type=str, default=None, help="Tokenizer path (default: same as base_model)")
    
    # LoRA config
    parser.add_argument("--lora_r", type=int, default=32, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=64, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout")
    parser.add_argument("--lora_target_modules", type=str, nargs="+", 
                        default=["q_proj", "k_proj", "v_proj", "o_proj", "w1", "w2"],
                        help="Target modules for LoRA (space-separated)")

    # Training
    parser.add_argument("--batch_size", type=int, default=4, help="Per-device train batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4, help="Gradient accumulation")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--max_seq_length", type=int, default=512, help="Max sequence length")
    parser.add_argument("--fp16", action="store_true", help="Use FP16 (recommended for 4090/5090)")

    args = parser.parse_args()

    # Load tokenizer
    tokenizer_path = args.tokenizer if args.tokenizer else args.base_model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load base model
    print(f"Loading base model from {args.base_model}...")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16 if args.fp16 else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )

    # Freeze base model
    for param in model.parameters():
        param.requires_grad = False

    # Apply LoRA
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.lora_target_modules,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # Load dataset
    print(f"Loading dataset from {args.dataset}...")
    raw_dataset = load_dataset_from_jsonl(args.dataset)
    
    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, max_length=args.max_seq_length, padding="max_length")

    tokenized_dataset = raw_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    tokenized_dataset.set_format("torch")

    # Training setup
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        fp16=args.fp16,
        logging_steps=10,
        save_strategy="epoch",
        optim="paged_adamw_8bit",  # works well with LoRA
        lr_scheduler_type="cosine",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    print("Starting LoRA fine-tuning...")
    trainer.train()

    # Save adapter
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"✅ LoRA adapter saved to {args.output_dir}")

    # Optional: run a quick generation
    if torch.cuda.is_available():
        model.cuda()
    try:
        input_text = "Once upon a time"
        inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
        outputs = model.generate(**inputs, max_new_tokens=50)
        print("\nSample generation:\n", tokenizer.decode(outputs[0], skip_special_tokens=True))
    except Exception as e:
        print("⚠️ Generation test failed (likely due to architecture mismatch):", e)

if __name__ == "__main__":
    main()