# Dolphin 🐬 How It All Works

A quick manual for Dolphin, to understand the  Pascal GPT for developers with zero or mixed ML background.

This is not a full API reference.  
It is a guided map of the main ideas, the pipeline, and what each stage produces.

## 1. What You Are Building

**Dolphin** is a decoder-only Transformer framework (GPT-style) implemented in Object Pascal.

At a high level, it does this:

1. Read raw text data.
2. Convert text into tokens (numbers).
3. Learn vector representations (embeddings).
4. Train a Transformer to predict the next token.
5. Save artifacts (weights, vocab, configs, logs) for reuse and inference.

Think of it as a factory pipeline:

`dataset -> tokenizer/vocab -> token ids -> embeddings -> transformer training -> artifacts -> text generation`

Quick intuition:
- If the training text often contains "`PascalGPT uses BPE`", the model gradually learns that after "`PascalGPT uses`", "`BPE`" is a likely next token.

## 2. LLM Concepts in 10 Minutes

Use this as a quick dictionary before diving into code.

| Term | Short meaning | Why it matters |
|---|---|---|
| Token | A text unit mapped to an integer ID | The model does math on token IDs, not raw strings |
| Vocabulary | The full set of known tokens | Defines what text fragments the model can represent directly |
| Tokenizer | Rules to split text into tokens | Strongly affects quality, speed, and memory |
| Embedding | Dense vector for each token | Converts IDs into learnable numeric features |
| Context Window | Max number of tokens seen at once | Controls memory cost and long-range understanding |
| Attention | Mechanism to relate tokens to each other | Core operation that gives Transformers flexibility |
| Transformer Block | Repeated layer stack (attention + feedforward) | Main capacity of the model |
| Loss (Cross-Entropy) | Training error signal | Lower loss usually means better next-token predictions |
| Perplexity | Exponential form of loss | Human-friendly quality indicator for language modeling |
| Checkpoint / Artifact | Saved output files from a stage | Lets you resume, evaluate, or deploy |

Tiny example:
- Raw text: "`Machine learning is practical`"
- Possible token IDs: `[421, 993, 77, 5012]` (illustrative only)
- During training, the model may receive `[421, 993, 77]` and learn to predict `5012`

## 2.1 Core Terms You Will See Often

Use these quick definitions as anchors while reading the pipeline rooms.

- BPE (Byte Pair Encoding):
  - A subword tokenization algorithm that repeatedly merges frequent symbol pairs.
  - Practical effect: fewer unknowns and usually shorter token sequences than pure character-level tokenization.
- Merge Rule:
  - A learned instruction from BPE, like combining "`train`" + "`ing`" into a more useful token unit.
 - APE (Absolute Positional Encoding):
    - A positional encoding method that adds a fixed or trained vector directly to the word embedding.
    - Practical effect: provides the model with the exact coordinate (e.g., "I am at position 5") of each token in the sequence, but has difficulty generalizing to text lengths longer than those seen in training.
    - Approach: "Where am I in the sentence?"
- RoPE (Rotary Positional Embedding):
  - A positional encoding method that rotates query/key vectors by position.
  - Practical effect: helps attention represent relative positions efficiently, especially in long contexts.
   - Approach: "How far am I from you?"
- Attention Head:
  - One parallel attention subspace inside multi-head attention.
  - Practical effect: different heads can specialize in different token relationships.
- LayerNorm (Layer Normalization):
  - A normalization step applied to token representations inside transformer blocks.
  - Practical effect: stabilizes activations and helps training remain consistent.
- Gradient:
  - A numeric signal from the loss that indicates how each weight should change.
  - Practical effect: the optimizer uses gradients to update model parameters.
- Checkpoint:
  - A saved snapshot of model state at a specific training point.
  - Practical effect: lets you resume training or evaluate an intermediate model.
- Safetensors:
  - A secure, structured format for storing model weights.
  - Practical effect: fast loading and safer serialization than arbitrary binary pickle-like formats.

## 3. End-to-End Pipeline (Why, What, How in PascalGPT)

### Room 1: Dataset Processing

Why:
- Data quality sets the upper bound of model quality.
- Clean, representative text usually matters more than exotic training tricks.

What happens:
- Load text corpus.
- Build train/validation splits.
- Create training sequences based on sequence mode.

How PascalGPT does it:
- Main units: `PascalGPT.Dataset.pas`, `PascalGPT.DatasetUtils.pas`.
- Sequence modes from config:
  - `Truncate`: clips to max length
  - `Chunk`: overlapping windows for long text
  - `Packed`: dense stream for efficiency

**Structured Data (DataFrames):**
For structured ML data (e.g., CSVs with numerical features and categories), PascalGPT provides `TDataFrame` (`PascalGPT.DataFrame.pas`), which acts as a fully-featured pre-processing engine for Machine Learning. Key capabilities include:
- **Data Statistics:** High-performance calculation of `Min`, `Max`, `Mean`, and `StdDev` (via Welford's algorithm) that gracefully ignores Null values across all numeric types.
- **Index Shuffling:** Fast, in-place Fisher-Yates dataset shuffling using virtual indices, ensuring zero-copy read reordering and transparency during sequential access.
- **Label Encoding:** Transforming string columns (e.g., categories) into unique integer IDs (`ctInt32`) automatically.
- **Normalization (Z-Score):** In-place mathematical optimization of numeric features with different scales.
- **Batch Iteration (GPU):** Direct slicing and extraction of tensor batches into GPU VRAM (`TDeviceMatrix` via `GetBatchAsDeviceMatrix`) for immediate training workflows, gracefully handling trailing batches.

Output:
- Prepared token-ready samples (and later training batches).

Beginner example:
- Dataset line: "`Pascal is fast and explicit.`"
- With `MaxSeqLen=4` and `Truncate`, extra tokens are cut.
- With `Chunk`, long text is split into overlapping windows to keep more context.

### Room 2: Tokenization and Vocabulary

Why:
- Tokenization defines the language interface between text and model.
- Better tokenization can reduce sequence length and improve efficiency.

Small intro:
- BPE, or Byte Pair Encoding, starts with small text units and learns frequent merges.
- It is a strong default for GPT-style models because it balances vocabulary size and flexibility.

Common tokenizers in industry (quick view):
- BPE variants (common in GPT-style models)
- WordPiece (common in BERT-style models)
- SentencePiece/Unigram (common in many multilingual and modern stacks)

How PascalGPT does it:
- Uses BPE with `PascalGPT.BPETokenizer.pas` and `PascalGPT.Vocabulary.pas`.
- Learns merge rules from corpus statistics.
- Encodes text to IDs and decodes IDs back to text.

Typical artifacts:
- `vocab` data (`vocab.json`, `vocab.db`, depending on flow)
- `merges.txt`

Beginner example:
- Text: "`training pipeline`"
- Tokenizer might split into `["train", "ing", " pipeline"]` or other subword pieces.
- These pieces become integer IDs used by the model.

### Room 3: Embeddings and Position Information

Why:
- Token IDs alone are categorical and have no geometric meaning.
- Embeddings map tokens into a continuous vector space where learning happens.

Small intro:
- Positional encoding tells the model where each token sits in the sequence.
- RoPE (Rotary Positional Embedding) is one common method that injects position directly into attention math.

What happens:
- Token embeddings are looked up.
- Position information is added (absolute positional encoding or RoPE).

How PascalGPT does it:
- Main unit: `PascalGPT.Embeddings.pas`.
- Position options include RoPE and absolute positional encoding.

Output:
- Numeric vectors ready for Transformer blocks.

Beginner example:
- Token ID `42` becomes a vector like `[0.12, -0.44, 0.08, ...]`.
- Position encoding adds sequence position so token #1 and token #20 are treated differently.

### Room 4: Transformer Training

Why:
- This is where the model learns language patterns via next-token prediction.

Small intro:
- LayerNorm helps keep internal values stable across layers.
- The loss generates gradients (how weights should change).
- The optimizer applies those gradients using the learning rate.

What happens:
- Forward pass computes predictions.
- Loss compares prediction vs target next token.
- Backward pass computes gradients.
- Optimizer updates weights.

How PascalGPT does it:
- Core units:
  - `PascalGPT.Model.pas`
  - `PascalGPT.TransformerBlock.pas`
  - `PascalGPT.Attention.Training.pas`
  - `PascalGPT.FeedForward.pas`
  - `PascalGPT.Optimizer.pas`
  - `PascalGPT.Training.pas`
- Supports practical features:
  - micro-batching
  - mixed precision
  - early stopping
  - optional GPU path

**LLM-driven Hyperparameter Tuning (Optional):**
At epoch end, an external LLM can propose hyperparameter updates (for example LearningRate, GradientClipNorm, Dropout, WeightDecay, and micro-batch settings). Requires `LLMTUNNING` and optional MakerAi integration. Library hook only (`OnLLMOptimize`): the trainer demo no longer wires it up.

Output:
- Updated model parameters and training metrics.

Beginner example (single step):
1. Input tokens: "`PascalGPT learns from`"
2. Target next token: "`text`"
3. Model predicts probabilities for all vocabulary tokens.
4. Loss is high if "`text`" got low probability, then gradients update weights.

### Room 4.1: Instruction Tuning (The Instructor)

Why:
- Standard training (pretraining) merely teaches the model to predict the next word in a document. It doesn't teach the model to follow instructions or act as an assistant.
- Instruction tuning refines the pretrained model to respond usefully to specific prompts.

Small intro:
- Think of pretraining as reading the entire internet to learn the language. Instruction tuning is like going to etiquette school to learn how to answer questions.
- Datasets like Alpaca provide examples of how to follow instructions effectively.

What happens:
- `PascalGPT.Instructor` provides a specialized training loop targeted at prompt-response pairs.
- It ignores the instruction tokens when backpropagating error, so that the model only learns to generate the answer (the output) rather than wasting capacity memorizing the prompt.

How PascalGPT does it:
- Main unit: `PascalGPT.Instructor.pas`.
- It calculates loss only against the specific target responses rather than the whole context block.

Beginner example:
- Alpaca dataset format often includes an `instruction`, an optional `input`, and an `output`.
  - instruction: "Translate to French"
  - input: "Good morning"
  - output: "Bonjour"
- The instructor formats this into a single string sequence. The model weights are updated specifically based on how well it predicts the "Bonjour" part.

### Room 5: Artifacts and Inference

Why:
- Artifacts are the reusable result of training and preprocessing.

Small intro:
- An artifact is any file produced by the pipeline that is needed later.
- In practice, missing one key artifact (for example vocab or config) can break reproducibility even if weights exist.

Common PascalGPT artifacts:
- `model.safetensors`: trained weights/checkpoint
- `config.json`: architecture/training settings
- vocabulary files: tokenizer state
- training logs (`.jsonl`): step/epoch metrics
- optional embedding exports (objective-dependent): `embeddings.npy`, cached files

Inference flow:
1. Encode prompt text into token IDs.
2. Run model forward to get next-token probabilities.
3. Sample next token (temperature/top-k/top-p).
4. Repeat until stop condition.
5. Decode tokens into final text.

Main inference unit:
- `PascalGPT.Generation.pas`

Beginner example:
- Prompt: "`Object Pascal is`"
- Model might continue with high-probability tokens such as "`a`", "`powerful`", "`language`" depending on learned patterns and sampling config.

### One Toy Walkthrough

Use one sentence to visualize the full pipeline:

1. Start with text: "`I like clean APIs.`"
2. Tokenizer converts it to IDs (example): `[15, 221, 904, 77, 9]`
3. Embeddings map each ID to vectors.
4. Transformer learns to predict each next token in sequence.
5. Saved artifacts (weights + vocab + config) allow later generation from new prompts.

## 4. Practical Study Flow

Use this order when onboarding a new developer.

1. Stage A: Pipeline mental model
- Goal: explain the full path from raw text to generated text in one whiteboard sketch.
- Read: this file Sections 1-3.
- Mini exercise: explain the path for one sentence of your own domain text.
- Done when: person can explain each room in 1-2 sentences.

2. Stage B: Data and tokenizer first
- Goal: understand why data + tokenization decisions dominate downstream behavior.
- Read: `DOCS/WIKI.md` sections on Usage Guide and Core Components.
- Mini exercise: compare token length of the same sentence under two tokenizer settings/corpora.
- Done when: person can choose between `Truncate`, `Chunk`, and `Packed` and justify it.

3. Stage C: Training mechanics
- Goal: connect loss curves to what is happening in the model.
- Read: `DOCS/WIKI.md` sections Training Features and JSONL Training Logs.
- Mini exercise: observe 1 epoch and explain one likely reason for a rising validation loss.
- Done when: person can interpret a bad run (overfitting, unstable loss, OOM risk) and propose a change.

4. Stage D: Artifacts and reproducibility
- Goal: know what files must be preserved to reproduce results.
- Read: `DOCS/WIKI.md` sections Training Objectives and Usage Guide.
- Mini exercise: write a checklist of required files for running inference on another machine.
- Done when: person can list minimum required artifacts for inference and resume training.

5. Stage E: Deeper internals (optional)
- Goal: inspect implementation-level behavior.
- Read units directly (`PascalGPT.*.pas`) starting from Model, Training, Tokenizer.
- Done when: person can trace one batch from dataset to optimizer step.

## 5. Minimal Command View (Optional)

Concept-first remains the priority.  
If you want the smallest practical loop:

```bash
demos\trainer\pascalgpt.trainer.exe -c config.json -train config.train.json dataset.txt
demos\finetuner\pascalgpt.finetuner.exe
demos\runner\pascalgpt.runner.exe -c config.json -m model.safetensors
```
Note: finetuner demo relies on instruction.json for its configuration.

## 6. Frequent Misunderstandings

- "Bigger model always wins":
  - Not if data quality/tokenization are weak.
- "Low training loss means real quality":
  - You still need validation behavior and generation checks.
- "Tokenizer is just preprocessing":
  - Tokenizer choices can change sequence length, memory, and quality a lot.
- "Artifacts are optional":
  - Missing vocab/merges/config can make checkpoints hard to reuse correctly.

## 7. Where to Learn More

Start with project docs:

- `DOCS/WIKI.md` (full technical reference)
- `DOCS/WIKI.md` -> Architecture Overview
- `DOCS/WIKI.md` -> Training Features
- `DOCS/WIKI.md` -> GPU Architecture
- `DOCS/WIKI.md` -> Troubleshooting

Then use external learning in this order:

1. Intro Transformer visual explanations (for intuition).
2. Tokenization guides (BPE, WordPiece, SentencePiece) for text-to-token tradeoffs.
3. Practical training diagnostics (loss curves, perplexity, overfitting patterns).

The goal is not to memorize theory.  
The goal is to quickly reason about pipeline decisions and their artifact-level consequences in PascalGPT.