# Dolphin 🐬 How It All Works

This guide follows a text corpus through the Dolphin trainer and shows how to generate text from the exported model with the Dolphin runner.

## 1. What You Are Building

**Dolphin** is a decoder-only Transformer framework (GPT-style) implemented in Object Pascal.

With the default `FullModel` objective, the trainer and runner take these steps.

1. Read raw text data.
2. Convert text into tokens (numbers).
3. Look up a vector (embedding) for each token.
4. Train the embeddings and Transformer weights together to predict the next token.
5. Export the model and tokenizer. The runner loads them to generate text from a new prompt.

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

On a fresh run, the trainer loads the corpus and builds the BPE vocabulary from all examples (Room 2). For next-token training, it then shuffles and splits the example indices into training and validation sets. Each set is tokenized and converted to sequences separately, so windows from one example stay in the same set.

How PascalGPT does it:
- Main units: `PascalGPT.Dataset.pas`, `PascalGPT.DatasetUtils.pas`.
- Sequence modes from config:
  - `Truncate`: clips to max length
  - `Chunk` splits each long example into windows. `ChunkLen` sets the window length and `ChunkStride` sets the distance between starts.
  - `Packed` joins tokenized examples within each split into a stream and slices it into context-sized sequences.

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
- With `MaxSeqLength=4` and `Truncate`, extra tokens are cut.
- With `ChunkLen=4` and `ChunkStride=2`, adjacent full windows share two tokens. A stride of four gives consecutive windows with no overlap.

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

The trainer exports `tokenizer.json`, which the runner reads. It also writes the vocabulary and BPE merge rules as `vocab.json` and `merges.txt`. Choosing `TokenizerOnly` ends the run here.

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
- With absolute positional encoding, position vectors are added to the embeddings. With RoPE, attention rotates the query and key vectors according to their positions.

How PascalGPT does it:
- Main unit: `PascalGPT.Embeddings.pas`.
- Position options include RoPE and absolute positional encoding.

Output:
- Numeric vectors ready for Transformer blocks.
- The `EmbeddingsOnly` objective stops after exporting the tokenizer and initial embedding table, before Transformer training.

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
- `SentenceEmbeddings` takes a separate training path that reads sentence pairs from JSONL and trains with a contrastive objective.

Beginner example (single step):
1. Input tokens: "`PascalGPT learns from`"
2. Target next token: "`text`"
3. Model predicts probabilities for all vocabulary tokens.
4. Loss is high if "`text`" got low probability, then gradients update weights.

### Room 4.1: Instruction Tuning (The Instructor)

This is an optional step after pretraining. On a fresh run the trainer's `FineTune` objective starts with new weights. To train an existing export on instruction/response examples, use the [finetuner demo](finetuner/pascalgpt.finetuner.dpr). Its [instruction.json](finetuner/instruction.json) specifies the base weights and instruction dataset.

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

The trainer writes each run under `model\<dataset>` in its working directory, using the dataset filename without its extension.

| What you want to do | Files to look for |
|---|---|
| Generate text from a Dolphin export | Keep `model.safetensors` (weights), `config.json` (architecture), and `tokenizer.json` together. Pass the folder to the runner. |
| Continue an interrupted run | Use the same dataset and compatible settings with `-resume`. The trainer checks its per-model cache and restores the weights and training position from `cache\checkpoint.bin`. It removes this checkpoint after a completed run. |
| Inspect the training setup and results | `<dataset>.json` is a copy of the base trainer configuration. Keep any separate `-train` overrides used for the run. The `.jsonl` logs record training metrics, and `Embeddings.npy` contains the exported embedding table. |

The [runner](runner/pascalgpt.runner.dpr) encodes the prompt, computes scores for the next token and chooses one using greedy decoding or sampling. It streams decoded text until it reaches a stop token, the requested token limit, or the context limit.

Dolphin exports support interactive completion, single-prompt inference, and piped prompts. The runner also supports compatible GPT-2, Qwen2/Qwen2.5 and Llama-family SafeTensors models. GGUF loading is specific to Qwen2, and multi-turn `--chat` requires a Qwen2.5 GGUF with a supported embedded ChatML template. See the [runner README](runner/README.md) for supported tokenizers, weight formats, and GPU requirements.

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
- Read the wiki's [Usage Guide](../WIKI.md#usage-guide) and [Core Components](../WIKI.md#core-components).
- Mini exercise: compare token length of the same sentence under two tokenizer settings/corpora.
- Done when: person can choose between `Truncate`, `Chunk`, and `Packed` and justify it.

3. Stage C: Training mechanics
- Goal: connect loss curves to what is happening in the model.
- Read [Training Features](../WIKI.md#training-features) and [JSONL Training Logs](../WIKI.md#jsonl-training-logs).
- Mini exercise: observe 1 epoch and explain one likely reason for a rising validation loss.
- Done when: person can interpret a bad run (overfitting, unstable loss, OOM risk) and propose a change.

4. Stage D: Artifacts and reproducibility
- Goal: know what files must be preserved to reproduce results.
- Read [Training Objectives](../WIKI.md#training-objectives) and the [runner usage examples](runner/README.md#usage).
- Mini exercise: write a checklist of required files for running inference on another machine.
- Done when: person can list minimum required artifacts for inference and resume training.

5. Stage E: Deeper internals (optional)
- Goal: inspect implementation-level behavior.
- Read units directly (`PascalGPT.*.pas`) starting from Model, Training, Tokenizer.
- Done when: person can trace one batch from dataset to optimizer step.

## 5. Minimal Command View (Optional)

Build the trainer and the runner (via the Delphi IDE or CLI; [build_trainer.bat](trainer/build_trainer.bat) and [build_runner.bat](runner/build_runner.bat) are included as example build scripts). From your chosen working directory — with the compiled executables, `PascalGPT_Inference.ptx` beside the runner (and `PascalGPT_MathKernels.ptx` available to the trainer when training on GPU), and a plain-text corpus containing more than 1,000 words (for example `dataset.txt`) — run:

```powershell
.\pascalgpt.trainer.exe -c <repo>\PresetTraining\training.debug.json dataset.txt
.\runner.exe infer --model .\model\dataset --prompt "Object Pascal is" --greedy --max-tokens 20
```

The debug preset trains on CPU. The Win64 runner uses an NVIDIA GPU (compute capability 7.5 or newer with the default PTX).

For interactive completions from the same export, run this from the same directory. Each prompt starts a new completion.

```powershell
.\runner.exe --model .\model\dataset
```

## 6. Frequent Misunderstandings

- "Bigger model always wins":
  - Not if data quality/tokenization are weak.
- "Low training loss means real quality":
  - You still need validation behavior and generation checks.
- "Tokenizer is just preprocessing":
  - Tokenizer choices can change sequence length, memory, and quality a lot.
- "Artifacts are optional":
  - A Dolphin export needs its matching tokenizer and architecture configuration for the runner to load the weights.

## 7. Where to Learn More

Start with project docs:

- [Project wiki](../WIKI.md) for the architecture, training features, GPU implementation and troubleshooting.
- [Runner README](runner/README.md) for building the executable, choosing a compatible model and running inference.

Then use external learning in this order:

1. Intro Transformer visual explanations (for intuition).
2. Tokenization guides (BPE, WordPiece, SentencePiece) for text-to-token tradeoffs.
3. Practical training diagnostics (loss curves, perplexity, overfitting patterns).

The goal is not to memorize theory.  
The goal is to quickly reason about pipeline decisions and their artifact-level consequences in PascalGPT.
