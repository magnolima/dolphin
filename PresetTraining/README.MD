# Dolphin 🐬 Training Presets & Configuration

This directory contains pre-configured JSON templates for different model sizes and hardware capabilities. You can use these as a starting point for your own training tasks.

## Usage

When running the PascalGPT training demo, you can specify configurations via command-line flags:

- `-c <path>`: Specifies the main model architecture configuration (blocks, heads, embeddings).
- `-train <path>`: Specifies training hyper-parameters (learning rate, batch size, etc.) to override defaults.

Example:
```bash
PascalGPT_Demo.exe -c training.presets/training.small.json -train training.presets/training.small.json
```

---

## Configuration Reference

### 1. General
Basic metadata and logging controls.
- `Description` (string): Human-readable name/tag for the configuration.
- `LogLevel` (string): Controls console output detail (`none`, `normal`, `full`).
- `TrainingObjective` (string): Control where the training pipeline stops, enabling specialized workflows for different use cases.
- `UseLLMOptimizer` (string): You can use an external LLM to help tunning the model during the training. This happens at the end of each epoch. Check the trainer demo provided for more information.

| Objective | Description | Exports | Model Created |
|-----------|-------------|---------|---------------|
| **FullModel** | Default. Complete pipeline with full model training | safetensors, config.json, vocab | ✅ Yes |
| **TokenizerOnly** | Stop after BPE tokenizer training | vocab.json, merges.txt | ❌ No |
| **EmbeddingsOnly** | Stop after embedding training | embeddings.npy, embeddings.cached, vocab | ❌ No |
| **PretrainOnly** | Train model but save as checkpoint | safetensors (checkpoint) | ✅ Yes |
| **FineTune** | Same as FullModel (starts from pretrained weights) | safetensors, config.json, vocab | ✅ Yes |
| **SentenceEmbeddings** | Same as FullModel (used for semantic search/RAG) | safetensors, config.json, vocab | ✅ Yes |

### 2. Vocabulary
- `MinFrequency` (integer): Minimum occurrences of a word in the corpus to be considered for the vocabulary. Words below this threshold are treated as `<UNK>`.

### 3. Dataset
Configuration for how the training data is processed and fed into the model.
- `SequenceMode` (string):
    - `Truncate`: Clips every sequence to `MaxSeqLength`.
    - `Chunk`: Splits long documents into overlapping chunks using `ChunkStride`.
    - `Packed`: Concatenates sequences into a continuous stream for maximum density/efficiency.
- `ChunkLen` (integer): The length of segments when using `Chunk` mode.
- `ChunkStride` (integer): The step size between chunks (determines overlap).

### 4. Embeddings
Core layer settings that define the input representation.
- `VocabSize` (integer): Total number of unique tokens in the embedding matrix.
- `EmbedDim` (integer): Dimensionality of the token vectors (e.g., 128, 256, 512).
- `MaxSeqLength` (integer): The maximum context window the model can process.
- `Activation` (string): Activation function used in the embedding layers (e.g., `actGELU`, `actReLU`).
- `BroadcastAxis` (string): Mathematical axis for bias/norm operations (typically `baRow`).
- `UseAbsolutePositionalEncoding` (boolean): Flag to enable/disable standard sinus/cosinus positional embeddings.

### 5. Transformer
Defines the depth and complexity of the model.
- `NumLayers` (integer): Number of Transformer blocks (depth).
- `NumHeads` (integer): Number of attention heads. `EmbedDim` must be divisible by `NumHeads`.
- `HiddenDim` (integer): Dimensionality of the FeedForward expansion layer (typically 4x `EmbedDim`).
- `UseRoPE` (boolean): Enables Rotary Position Embeddings for better long-context handling.
- `UseBias` (boolean): Enables bias terms in linear transformations (Query, Key, Value, Projections).

### 6. Training
Hyper-parameters for the optimization process.

#### Core Loop
- `Epochs` (integer): Total number of passes through the entire dataset.
- `BatchSize` (integer): Number of sequences processed together in one optimization step.
- `LearningRate` (double): Initial weight update step size (e.g., `0.0005`).
- `WeightDecay` (double): L2 regularization factor to prevent overfitting.
- `Dropout` (double): Probability [0..1] of randomly zeroing neurons.
- `GradientClipNorm` (double): Caps gradients at this value to prevent "exploding gradients" instability.
- `ValidationSplit` (float): Fraction of data reserved for testing (e.g., `0.15`).

#### GPU & Memory Optimization
- `UseGPUTraining` (boolean): Enables CUDA acceleration.
- `GPUAutoBatchSize` (boolean): Automatically calculates the largest batch that fits in VRAM.
- `MaxVRAMUsage` (float): VRAM threshold for auto-batching (default `0.8` for 80%).
- `MinBatchSize` / `MaxBatchSize`: Lower/upper bounds for auto-batching.
- `GradientAccumulationSteps` (integer): Splits the batch into smaller micro-batches to reduce peak VRAM usage. Set to `1` to disable (default). Higher values (e.g., `4`, `8`) reduce VRAM at the cost of ~10-20% throughput. Effective batch size remains unchanged (training quality identical).
- `UseGradientCheckpointing` (boolean): Enables aggressive activation cache clearing after each backward pass. Reduces VRAM by ~30-40% at cost of ~10-15% throughput. Works best combined with `GradientAccumulationSteps`.
- `CheckpointEveryNLayers` (integer): When checkpointing is enabled, clears caches every N layers (default `1` = all layers).
- `UseMixedPrecision` (boolean): Enables FP16/FP32 mixed precision training. Reduces VRAM by ~30-50% with minimal accuracy loss (~1-2%). Requires `LossScaling` for numerical stability.
- `LossScaling` (float): Scale factor for gradients in mixed precision mode (default `1024.0`). Increase if training is unstable, decrease if gradients overflow.

#### Batching Strategies
- `UseTrueBatch` (boolean): Decouples sequences within a batch to prevent cross-sequence attention leakage.
- `MicroBatchSize` (integer): Sub-divides a large `BatchSize` into smaller chunks that fit in VRAM. Gradients are accumulated over these chunks.
- `MicroBatchMaxTokens` (integer): Limits micro-batches by token count rather than sequence count.
- `IsolateBatchAttention` (boolean): Optimization to stop attention from spanning across different sequences in a flattened batch.

#### Checkpoints & Logs
- `LogEveryNSteps` (integer): Frequency of training progress updates.
- `SaveEveryNSteps` (integer): Frequency of model checkpointing.
- `EmaSpan` (integer): Window size for Exponential Moving Average of the loss.

#### Early Stopping
- `Enabled` (boolean): Automatically stop training when validation improvement halts.
- `Monitor` (string): Metric to watch (`val_loss` or `val_ppl`).
- `Mode` (string): `min` for loss/perplexity, `max` for accuracy.
- `MinDelta` (double): Smallest improvement needed to reset the patience timer.
- `Patience` (integer): Number of epochs to wait before stopping.
- `RestoreBestWeights` (boolean): Reverts to the best checkpointed model upon stopping.

#### Epoch Settings
Allows overriding hyper-parameters at specific epochs (e.g., learning rate decay).
```json
"EpochSettings": [
  { "Epoch": 5, "LearningRate": 0.0001, "Dropout": 0.2 }
]
```
