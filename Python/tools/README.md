# 🐬 Dolphin 🐍 Python Tools

This directory contains essential Python utilities to **validate, load, and fine-tune** PascalGPT models in the Hugging Face ecosystem. These tools enable seamless interoperability between your Pascal-trained models and standard ML workflows (LoRA, inference, evaluation, etc.).

All scripts assume your PascalGPT model is saved with:
- `config.json` (Hugging Face–compatible)
- `model.safetensors` (weights)
- `tokenizer.json` and the HF model code (written by the trainer)

---

## Included Tools

### 1. Model code: [`../hf/`](../hf/)
**Purpose**: `configuration_pascalgpt.py` and `modeling_pascalgpt.py` define `PascalGPTForCausalLM` for Hugging Face.

The trainer copies both files into every exported model folder and writes `auto_map` in `config.json`, so a model loads with
`AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True)` and the tokenizer with
`AutoTokenizer.from_pretrained(model_dir)`. Nothing has to be copied by hand. `Demos/trainer/parity/hf_check.py`
verifies an export (logits, KV cache, `generate()`, tokenizer).

**Interactive test**: `python infer_pascalgpt.py <model_dir>`

---

### 2. [`validate_safetensors.py`](validate_safetensors.py)
**Purpose**: Validates and inspects `.safetensors` files for PascalGPT compatibility.

**Checks**:
- Tensor names match PascalGPT architecture (e.g., `q_proj`, `w1`, `lm_head`)
- Shape consistency (embeddings, layers, heads)
- Metadata integrity (`vocab_size`, `n_embd`, etc.)

**Usage**:
```bash
python validate_safetensors.py --model_path ./my_pascalgpt_model
```
*Tip: Use this after training to ensure your weights are HF-ready.*

### 3. [`pascalora.py`](pascalora.py)  
**Purpose:** Fine-tune PascalGPT models using LoRA (Low-Rank Adaptation).

**Features:**
- Efficient parameter-efficient tuning (train <1% of model weights)
- Works on consumer GPUs (e.g., RTX 4070/4090)
- Saves lightweight adapters (not full models)
-Includes sample generation for quick validation

**Usage:**
```bash
    python pascalora.py 
      --base_model ./my_pascalgpt_model 
      --dataset ./new_dataset.jsonl 
      --output_dir ./adapters/my_task 
      --lora_r 32
```
*Note: Dataset format must be JSONL with {"text": "your training example"} per line.*

### 4. [`load_test_for_hf_embeddings.py`](load_test_for_hf_embeddings.py)
**Purpose:** Verifies embedding loading and tensor properties.

**Output:**

```bash
    Embedding matrix shape ([vocab_size, n_embd])
    Data type (float64, float32, etc.)
    Memory layout flags (C_CONTIGUOUS, OWNDATA, etc.)
    Sample embedding values (for sanity checks)
```

**Usage:** 
```nash
python load_test_for_hf_embeddings.py --model_path ./my_pascalgpt_model
```

*Tip:* Ideal for debugging weight loading issues or dtype mismatches.

### 5. Requirements

Install dependencies via:
```bash
pip install torch transformers peft bitsandbytes datasets safetensors
```

All scripts use standard Hugging Face libraries—no custom dependencies.

**Expected Model Directory Structure**

For full compatibility, your PascalGPT model folder should look like:
```code
my_pascalgpt_model/
├── config.json                 # Model architecture + metadata (auto_map)
├── model.safetensors           # Trained weights (float32)
├── configuration_pascalgpt.py  # Config class (copied by the trainer)
├── modeling_pascalgpt.py       # Model class (copied by the trainer)
├── tokenizer.json              # Tokenizer (+ tokenizer_config.json, special_tokens_map.json, vocab.json, merges.txt)
└── ...                         # Dolphin's own files: caches, Embeddings.npy, parity/tokenizer probes
```

### 6. Getting Started

- Train your model with the Dolphin trainer: the model folder is ready for Hugging Face as written
- Check it with `Demos/trainer/parity/hf_check.py <model_dir>`
- Validate with validate_safetensors.py
- Fine-tune with pascalora.py or inspect embeddings with load_test_for_hf_embeddings.py
