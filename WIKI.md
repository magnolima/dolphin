# Dolphin 🐬 Wiki

Welcome to the official documentation for **Dolphin**, a Delphi-native framework for building and experimenting with GPT-style models.

## Table of Contents
1. [Introduction](#introduction)
2. [Repository Layout](#repository-layout)
3. [Installation & Setup](#installation--setup)
4. [Quick Start (Delphi Developer)](#quick-start-delphi-developer)
5. [Architecture Overview](#architecture-overview)
6. [Configuration Guide](#configuration-guide)
7. [Training Features](#training-features)
8. [GPU Architecture](#gpu-architecture)
9. [Usage Guide](#usage-guide)
10. [Data Science & DataFrame](#data-science--dataframe)
11. [Memory & Performance Notes (MrMath, FP16, CUDA, FastMM)](#memory--performance-notes-mrmath-fp16-cuda-fastmm)
12. [API Reference](#api-reference)
13. [Troubleshooting](#troubleshooting)

---

## Introduction

**Dolphin** is designed for developers who want full control over the entire LLM pipeline from tokenization to neural network logic implemented entirely in Object Pascal. It serves as a research-grade framework capable of handling large-scale text embeddings and experiments comparable to early GPT-style architectures.

PascalGPT is built on top of the **MrMath** numerical library, which provides the core matrix types and operations used throughout the framework (e.g. `TDoubleMatrix`, FP16 storage, basic linear algebra).

### Key Features

- **Pure Delphi Implementation**: No external Python runtimes required.
- **CUDA Acceleration**: GPU support via NVIDIA CUDA with full GPU residency chain for minimal data transfers.
- **FP16 Support**: Half-precision matrix storage for efficient memory usage.
- **Custom BPE Tokenizer**: Built-in Byte Pair Encoding training and inference.
- **Flexible Architecture**: Modular design allowing easy modification of Attention, FeedForward, Embedding layers and training loop.
- **Advanced Training**: True batch processing, micro-batching, early stopping, and multiple sequence modes.
- **Start-of-the-Art Sentence Embeddings**: Contrastive learning (InfoNCE) with symmetric loss and multiple pooling strategies.
- **Modern Positional Encoding**: Support for both Sinusoidal and Rotary Position Embeddings (RoPE).

---

## Repository Layout

Paths below are relative to the repository root. The Pascal units live in `Lib`.

- **`Lib/Cuda`**
  - CUDA-related units and kernel definitions.
  - Contains `.cu` source files and a Windows batch script (`CompileCuda2PTX.bat`) to compile kernels to PTX format.
  - Used by `PascalGPT.CUDA` and `PascalGPT.CUDA.Math` for GPU acceleration.

- **`/demos`**
  - Demo applications showing how to wire up tokenizer, model, training loop, configuration files and text generation.
  - **`trainer/`** - `pascalgpt.trainer.dpr` - Main training application
  - **`runner/`** - `pascalgpt.runner.dpr` - CLI text generation interface

  - **`finetuner/`** loads an existing trainer export for instruction tuning.
  - **`gradcheck/`** checks model gradients.

- **`/PresetTraining`**
  - Example JSON configuration files for training.
  - Contains presets for different model sizes:
    - `training.tiny.json` - Very small models (quick experiments)
    - `training.small.json` - Small models
    - `training.medium.json` - Medium models (10-50MB dataset)
    - `training.debug.json` - Debug configuration

- **`/Python`**
  - Python utilities for experimentation and interoperability.
  - **`hf/`** - Hugging Face configuration and model classes for Dolphin exports.
  - **`tools/`** - Validation and LoRA fine-tuning tools:
    - `validate_safetensors.py` - SafeTensors file validation
    - `pascalora.py` - LoRA fine-tuning
    - `infer_pascalgpt.py` - Inference utilities
  - **`/training_console`** - Python dashboard for real-time training visualization

- **`/logserver`**
  - HTTP server for training visualization.
  - Web-based dashboard to monitor training progress in real-time.
  - See the [log server guide](logserver/html/README.md).

- **Documentation** includes this wiki at the repository root and the [pipeline walkthrough](Demos/HOW_IT_ALL_WORKS.md).

- **Core Library Units** (in `/lib`)
  - **Model Architecture:**
    - `PascalGPT.Model.pas` - Main GPT model class
    - `PascalGPT.TransformerBlock.pas` - Transformer block composition
    - `PascalGPT.Attention.pas` - Attention interface unit
    - `PascalGPT.Attention.Training.pas` - Training attention implementation
    - `PascalGPT.Attention.Inference.pas` - Inference attention implementation
    - `PascalGPT.FeedForward.pas` - FFN layers (GELU activation)
    - `PascalGPT.Embeddings.pas` - Token and positional embeddings
    - `PascalGPT.Linear.pas` - Linear layers with weight management

  - **Training System:**
    - `PascalGPT.Training.pas` - Training loop orchestration
    - `PascalGPT.Optimizer.pas` - AdamW optimizer implementation
    - `PascalGPT.Dataset.pas` - Dataset loading and batching
    - `PascalGPT.DatasetUtils.pas` - Dataset processing helpers
    - `PascalGPT.DataFrame.pas` - DataFrame API for structured data handling
    - `PascalGPT.SentenceEmbeddings.pas` - Contrastive learning and pooling strategies
    - `PascalGPT.Training.Logger.pas` - JSONL logging for visualization
    - `PascalGPT.Training.VRAMOptimization.pas` - Memory-efficient training utilities
    - `PascalGPT.Instructor.pas` - Specialized instruction tuning loop

  - **CUDA Acceleration:**
    - `PascalGPT.CUDA.pas` - CUDA initialization and device management
    - `PascalGPT.CUDA.Math.pas` - GPU-accelerated matrix operations
    - `PascalGPT.CUDA.Kernels.pas` - Custom CUDA kernel wrappers

  - **Tokenization & I/O:**
    - `PascalGPT.BPETokenizer.pas` - Byte Pair Encoding tokenizer
    - `PascalGPT.Vocabulary.pas` - Vocabulary management
    - `PascalGPT.IO.SafeTensors.pas` - SafeTensors format reader/writer
    - `PascalGPT.Storage.pas` - SQLite caches for vocabulary, sequences and embeddings

  - **Utilities:**
    - `PascalGPT.FP16Matrix.pas` - Half-precision matrix storage
    - `PascalGPT.Helper.Configuration.pas` - Configuration helpers
    - `PascalGPT.Helpers.pas` - General helper functions
    - `PascalGPT.ChromaDB.pas` - ChromaDB embeddings integration
    - `Matrix.pas` - Core matrix library (read-only reference)

---

## Installation & Setup

### Prerequisites

- **Delphi 12 Athens** (or newer).
- **Windows 10/11** (64-bit).
- **[MrMath](https://github.com/mikerabat/mrmath)**  
  - PascalGPT relies heavily on MrMath for matrix and numerical operations.  
  - MrMath is a hard dependency: the core types (like `TDoubleMatrix`) and most math routines come from it.
- **Optional LLM tuning integration**: applications compiled with `LLMTUNNING` can supply their own `OnLLMOptimize` callback.
- **NVIDIA GPU** for CUDA training and for the Win64 inference runner. The debug trainer preset uses CPU. The default runner PTX targets compute capability 7.5 or newer. See the [runner requirements](Demos/runner/README.md#requirements).
- **FastMM 4** (Optional, development / debugging)  
  - A high-performance memory manager for Delphi.  
  - Strongly recommended while developing with PascalGPT to:
    - detect memory leaks,
    - catch invalid frees,
    - get detailed leak reports during shutdown.

### Step-by-Step Installation

1. **Clone the Repository**

   ```bash
   git clone https://github.com/magnolima/dolphin.git
   ```

2. **Install Dependencies**

   Add `Lib` and the bundled `ThirdParty\MrMath` to the Win64 project search path. A separate MrMath checkout needs the [Dolphin matrix overloads](ThirdParty/MrMath/MRMATH_PATCH.md). The standard trainer demo runs without an LLM optimizer callback.

3. **Prepare the CUDA modules**

   The repository includes [PascalGPT_MathKernels.ptx](Lib/Cuda/PascalGPT_MathKernels.ptx) for the trainer. Place it in the trainer's working directory. The runner loads `PascalGPT_Inference.ptx` from the directory containing its executable. Its build instructions cover the CUDA Toolkit and MSVC tools used to compile that module.

4. **Build for Windows 64-bit**

   Open [the trainer project](Demos/trainer/pascalgpt.trainer.dpr) in Delphi, or use the [trainer build script](Demos/trainer/build_trainer.bat). Build the runner using the [runner README](Demos/runner/README.md#building). The example scripts use local toolchain paths and place their outputs in `output\` by default. The runner script creates `runner.exe`. A direct Delphi build produces `pascalgpt.runner.exe`.

---

## Quick Start (Delphi Developer)

For a first run, use the [debug preset](PresetTraining/training.debug.json). It trains a small model on CPU for two epochs. With the default build layout, place a plain-text corpus of **more than 1,000 words** at `output\dataset.txt`. Run these commands in PowerShell, starting at the repository root.

```powershell
Copy-Item .\Lib\Cuda\PascalGPT_MathKernels.ptx .\output\
Set-Location .\output
.\pascalgpt.trainer.exe -c ..\PresetTraining\training.debug.json dataset.txt
.\runner.exe infer --model .\model\dataset --prompt "Object Pascal is" --greedy --max-tokens 20
```

The trainer creates `model\dataset\` under its working directory. Keep `model.safetensors`, `config.json` and `tokenizer.json` together for the runner. For an IDE build, use your executable names and set the working directory and preset path accordingly.

### Adapting a preset

Copy a [training preset](PresetTraining/) to customize it. The example below describes a larger GPU run. Its 16 attention heads each receive 64 of the 1,024 embedding dimensions.

```json
{
  "General": {
    "LogLevel": "full",
    "Description": "Example 12-layer GPU training run",
    "TrainingObjective": "FullModel",
    "UseLLMOptimizer": false
  },
  "Embeddings": {
    "VocabSize": 32000,
    "EmbedDim": 1024,
    "MaxSeqLength": 386,
    "Activation": "actGELU",
    "BroadcastAxis": "baRow"
  },
  "Vocabulary": {
    "MinFrequency": 5
  },
  "Dataset": {
    "SequenceMode": "Chunk",
    "ChunkLen": 256,
    "ChunkStride": 128
  },
  "Transformer": {
    "NumLayers": 12,
    "NumHeads": 16,
    "HiddenDim": 3072,
    "UseAbsolutePositionalEncoding": false,
    "UseRoPE": true,
    "UseBias": false,
    "UsePreNorm": true
  },
  "Training": {
    "UseGPUTraining": true,
    "UseGPULoss": true,
    "Epochs": 10,
    "AutoBatchSize": true,
	"UseTrueBatch": true,
	"MaxVRAMUsage": 0.8,
	"MinBatchSize": 4,
	"MaxBatchSize": 2048,
    "BatchSize": 32,
    "MicroBatchSize": 8,
    "MicroBatchMaxTokens": 256,
    "GradientAccumulationSteps": 4,
    "LearningRate": 0.00003,
    "WeightDecay": 0.01,
    "Dropout": 0.1,
    "GradientClipNorm": 1.0,
    "LRDecayRate": 1.0,
    "ShuffleEachEpoch": true,
    "ValidationSplit": 0.05,
    "LogEveryNSteps": 50,
    "SaveEveryNSteps": 500,
    "EmaSpan": 20,
    "IsolateBatchAttention": true,
    "UseMixedPrecision": true,
    "LossScaling": 1024,
    "SentenceEmbedding": {
      "Pooling": "mean",
      "Normalize": true,
      "Temperature": 0.05,
      "SymmetricLoss": true
    },
    "EarlyStopping": {
      "Enabled": true,
      "Monitor": "val_loss",
      "Mode": "min",
      "MinDelta": 0.001,
      "Patience": 6,
      "MinEpochs": 5,
      "RestoreBestWeights": true
    },
    "EpochSettings": [
      {
        "Epoch": 1,
        "LearningRate": 0.00003,
        "Dropout": 0.1,
        "WeightDecay": 0.01
      },
      {
        "Epoch": 2,
        "LearningRate": 0.00005,
        "Dropout": 0.1,
        "WeightDecay": 0.01
      },
      {
        "Epoch": 3,
        "LearningRate": 0.00008,
        "Dropout": 0.05,
        "WeightDecay": 0.01
      }
    ]
  }
}

```

The [training console](Python/training_console/README.md) helps edit configurations, and the [log server](logserver/html/README.md) displays training metrics. To reuse a base configuration with different training settings, pass a supported override file with `-train`. To continue an interrupted run, use the same dataset, compatible configuration and `-resume`.

## Architecture Overview

PascalGPT follows a standard decoder-only transformer architecture, similar to GPT-2.

```
graph TD
    A[Input Text] --> B[BPE Tokenizer];
    B --> C[Token IDs];
    C --> D[Embedding Layer];
    D --> E[Positional Encoding];
    E --> F[Transformer Blocks];
    F --> G[Layer Norm];
    G --> H[LM Head (Linear)];
    H --> I[Softmax];
    I --> J[Next Token Probabilities];
    
    subgraph Transformer Block
    T1[Layer Norm 1] --> T2[Multi-Head Attention];
    T2 --> T3[Residual Add];
    T3 --> T4[Layer Norm 2];
    T4 --> T5[Feed Forward Network];
    T5 --> T6[Residual Add];
    end
```

## Core Components

- Tokenizer (PascalGPT.BPETokenizer)
Handles text-to-token conversion using Byte Pair Encoding (BPE). Also responsible for training merge rules and storing vocab.

- Vocabulary (PascalGPT.Vocabulary)
Manages the vocabulary database, token frequencies, and merge rules for BPE tokenization.

- Embeddings (PascalGPT.Embeddings)
Maps token IDs to dense vectors and can add sinusoidal position vectors. With RoPE, attention applies position-dependent rotations to queries and keys.

- Transformer Block (PascalGPT.TransformerBlock)
The heart of the model, combining LayerNorm, Multi-Head Attention, FeedForward sublayers and residual connections.

- Attention (Split Architecture)
The attention mechanism is split into three separate units for optimization:
  - **PascalGPT.Attention** - Interface unit defining common types and methods
  - **PascalGPT.Attention.Training** - Training-specific attention implementation with full backward pass
  - **PascalGPT.Attention.Inference** - Inference-optimized attention with KV-cache support
Implements scaled dot-product attention with causal masking, so the model only attends to previous tokens in the sequence.

- FeedForward (PascalGPT.FeedForward)
The position-wise feed-forward network applied after attention inside each transformer block. Uses GELU activation by default.

- Linear Layers (PascalGPT.Linear)
Provides linear transformation layers with weight initialization, GPU caching support, and SafeTensors serialization.

- Model (PascalGPT.Model)
Ties everything together: embeddings, multiple transformer blocks, final normalization and linear head. Manages the complete forward and backward passes.

- Dataset (PascalGPT.Dataset & PascalGPT.DatasetUtils)
Handles dataset loading, preprocessing, and batching. Supports multiple sequence modes (Truncate, Chunk, Packed) and creates training/validation splits.

- Optimizer (PascalGPT.Optimizer)
Implements the AdamW optimizer with weight decay, learning rate scheduling, and gradient clipping.

- Training (PascalGPT.Training)
Provides the training loop, batching logic, early stopping, and optimizer integration. Supports GPU acceleration, mixed precision training, and micro-batching.

- Instructor (PascalGPT.Instructor)
Specialized training loop for instruction tuning your models with prompt-response datasets (like Alpaca).

- Training Logger (PascalGPT.Training.Logger)
Generates JSONL format training logs for real-time monitoring and visualization with the Python dashboard.

- VRAM Optimization (PascalGPT.Training.VRAMOptimization)
Utilities for memory-efficient training including GPU cache management and micro-batch calculations.

- Inference (PascalGPT.Inference.*)
GPU inference runner units: model loading (Dolphin, SafeTensors, GGUF), tokenizers and sampling (temperature, top-k, top-p). See `Demos/runner/README.md`.

- Storage (PascalGPT.Storage)
Stores vocabulary, embeddings and tokenized sequences in SQLite caches. `TPascalGPTModel` handles checkpoint and SafeTensors I/O.

- ChromaDB Integration (PascalGPT.ChromaDB)
Optional integration with ChromaDB for vector embeddings storage and retrieval (requires `UseChromaDB` compile flag).


## Configuration Guide

PascalGPT uses JSON files for configuration. The demo accepts:

- `-c` for the main model configuration
- `-train` for training-specific overrides (only the keys present are applied, e.g. a file with just `{"Training": {"UseGPUTraining": true}}` turns a CPU config into a GPU run)
- `-y` to run unattended (starts a new run unless `-resume` is given)
- `-resume` to continue an interrupted run with compatible settings and cached data. The trainer restores weights and the training position from `model\<dataset>\cache\checkpoint.bin` and removes the checkpoint after normal completion.
- `-cpu` / `-gpu` to train on the CPU or the GPU whatever `Training.UseGPUTraining` says (handy to run the same configuration both ways)
- `-listgpu` to list all available CUDA devices and exit.

You can also specify exactly which GPU device index to use for your configuration via `DefaultGPUIndex` inside the `"General"` section of `config.json`.

---

## Training Features

### Epochs: Learning-Rate Decay and Shuffling

- **Shuffling.** The trainer demo shuffles the examples once (fixed seed 1337) before splitting them into training and validation sets, so the split is reproducible. Epoch 1 trains in that order. With `ShuffleEachEpoch` (default `true`) every later epoch visits the training sequences in a new order. That order depends only on the epoch number, so an interrupted run resumed with `-resume` replays exactly the batches it had not trained yet. Set it to `false` to train every epoch in the same order.
- **Learning-rate decay.** `LRDecayRate` multiplies the learning rate once per epoch: epoch *n* uses `LearningRate × LRDecayRate^(n−1)` (`1.0` = no decay, `0.95` = 5% less per epoch). When `EpochSettings` sets a new learning rate for an epoch, the decay starts again from that value. The rate is computed from the epoch number, so it is also correct after a resume.

```json
{
  "Training": {
    "Epochs": 3,
    "LearningRate": 0.001,
    "LRDecayRate": 0.5,
    "ShuffleEachEpoch": true
  }
}
```

With these values the three epochs train at 0.001, 0.0005 and 0.00025.

### Sequence Modes

PascalGPT supports three sequence processing modes for handling variable-length inputs:

| Mode | Description | Best For |
|------|-------------|----------|
| **Truncate** | Clips each example to `MaxSeqLength` | Short examples |
| **Chunk** | Starts a window of up to `ChunkLen` tokens every `ChunkStride` tokens | Long individual documents |
| **Packed** | Joins examples within each split and slices the stream into context-sized sequences | Making fuller use of each sequence |

On a fresh run, BPE learns from the whole corpus. The trainer then splits example indices before tokenizing and constructing sequences for each split. With the settings below, neighboring full windows share 128 tokens. Setting the stride to 256 makes them adjacent.

```json
{
  "Dataset": {
    "SequenceMode": "Chunk",
    "ChunkLen": 256,
    "ChunkStride": 128
  }
}
```

### Micro Batching

Enables training with larger effective batch sizes on limited VRAM by subdividing batches:

```json
{
  "Training": {
    "MicroBatchSize": 4,
    "MicroBatchMaxTokens": 2048,
    "IsolateBatchAttention": true
  }
}
```

- **MicroBatchSize**: Maximum sequences per micro-batch
- **MicroBatchMaxTokens**: Token budget per micro-batch (0 = unlimited)
- **IsolateBatchAttention**: Ensures attention doesn't cross sequence boundaries

### Early Stopping

Automatically stops training when validation metrics stop improving:

```json
{
  "Training": {
    "EarlyStopping": {
      "Enabled": true,
      "Monitor": "val_loss",
      "Mode": "min",
      "MinDelta": 0.01,
      "Patience": 3,
      "MinEpochs": 5,
      "RestoreBestWeights": true
    }
  }
}
```

| Parameter | Description |
|-----------|-------------|
| **Monitor** | Metric to monitor (`val_loss` or `val_ppl`) |
| **Mode** | The parser accepts this field. The trainer currently checks for decreases in `val_loss` or `val_ppl`. |
| **MinDelta** | Minimum improvement to qualify as progress |
| **Patience** | Epochs to wait before stopping |
| **MinEpochs** | Minimum epochs before early stopping can trigger |
| **RestoreBestWeights** | Parsed and logged. On early stopping the trainer exports the weights from the stopping epoch. |

### Auto Batch Size

Automatically determines batch size from currently available GPU VRAM.

This setting is about **who decides the batch size**:

- `UseTrueBatch` controls **how** a batch is executed
- `AutoBatchSize` controls **who decides how large that batch is**

These are not opposites, so both can be `true` at the same time.

```json
{
  "Training": {
    "AutoBatchSize": true,
    "UseTrueBatch": true,
    "MaxVRAMUsage": 0.8,
    "MinBatchSize": 4,
    "MaxBatchSize": 2048
  }
}
```

**How it works**

When `AutoBatchSize=true`, PascalGPT queries the NVIDIA driver for **free VRAM** at runtime and estimates the memory cost of one sample using model shape values such as:

- `MaxSeqLength`
- `EmbedDim`
- `HiddenDim`
- `NumLayers`
- `NumHeads`

It then computes a detected batch size, targets up to `MaxVRAMUsage` of the currently free VRAM, and clamps the result between `MinBatchSize` and `MaxBatchSize`.

**What `AutoBatchSize` overrides at runtime**

When active, Auto Batch owns the effective optimizer-step batch and overrides batch-shaping settings that would otherwise silently change the real batch behavior:

- `BatchSize` -> replaced by the detected batch size
- `GradientAccumulationSteps` -> forced to `1`

If `UseTrueBatch=true`, PascalGPT also overrides the internal execution split so the detected batch remains the real batch used for VRAM sizing:

- `MicroBatchSize` -> forced to the detected batch size
- `MicroBatchMaxTokens` -> forced to `0`
- `IsolateBatchAttention` -> forced to `true` if needed

**What `UseTrueBatch` means here**

`UseTrueBatch` does **not** mean "always use my manual `BatchSize` from config". It means "use true-batch execution logic for the current batch size". If `AutoBatchSize=false`, that batch size comes from your config. If `AutoBatchSize=true`, that batch size comes from VRAM detection.

**Practical modes**

- `AutoBatchSize=false`, `UseTrueBatch=false`
  Manual batching, regular execution path
- `AutoBatchSize=false`, `UseTrueBatch=true`
  Manual batch size from config, executed with true-batch logic
- `AutoBatchSize=true`, `UseTrueBatch=true`
  Batch size is detected from VRAM, then executed with true-batch logic

**Important**

When `AutoBatchSize=true`, the manual values of `BatchSize`, `GradientAccumulationSteps`, `MicroBatchSize`, and `MicroBatchMaxTokens` should be treated as fallback/default values only. They are not the final effective runtime values.

> **When NOT to use AutoBatchSize:** Leave it `false` on experiments where you need strict, absolute mathematical reproducibility across runs. Because Free VRAM fluctuates based on OS background tasks (like Windows rendering or Chrome tabs), the framework might pick `BatchSize=120` in one run and `BatchSize=118` in the next, subtly changing the gradient updates per step.

### GPU Loss (UseGPULoss)

Enables a GPU-resident cross-entropy loss and gradient path. This keeps the final
layer norm, linear head, and loss computation on device and reduces CPU<->GPU transfers.
Requires `UseGPUTraining=true` and a CUDA-capable GPU. The training loop will fall back
to CPU loss if GPU loss fails for any reason.

```json
{
  "Training": {
    "UseGPULoss": true
  }
}
```

### Training Objectives

The objective selects the last stage of the run and, for model training, the loss used to update the weights.

#### Available Objectives

| Objective | What the trainer does | Main outputs |
|---|---|---|
| `FullModel` (default) | Trains the Transformer and token embeddings for next-token prediction | Model weights, architecture config and tokenizer |
| `TokenizerOnly` | Learns the BPE vocabulary and merge rules, then exits | `tokenizer.json`, `vocab.json`, `merges.txt` |
| `EmbeddingsOnly` | Initializes the token embedding table and exits before Transformer training | Tokenizer files, `Embeddings.npy` and the embedding cache |
| `SentenceEmbeddings` | Trains on JSONL sentence pairs with contrastive loss | Trained Dolphin model, config and tokenizer |
| `FineTune` | Runs the full next-token loop. A fresh trainer run initializes new weights. | Same export as `FullModel` |

#### Configuration

Set `General.TrainingObjective` in the **base file passed to `-c`**. The separate `-train` file overrides selected fields inside `Training`. Merge the examples in this section into a complete base preset.

```json
{
  "General": {
    "Description": "my-embeddings-project",
    "LogLevel": "full",
    "TrainingObjective": "EmbeddingsOnly"
  }
}
```

#### Choosing an objective

For text generation, use `FullModel`. After pretraining, the [finetuner demo](Demos/finetuner/pascalgpt.finetuner.dpr) can load the exported weights and learn from instruction/response examples. Legacy configurations specifying `PretrainOnly` map to `FullModel`.

Use `EmbeddingsOnly` to inspect the initial vector assigned to each vocabulary token. For semantic retrieval, choose `SentenceEmbeddings` and supply related text pairs such as a question and its answer. The trainer pools token representations into sentence vectors and updates the weights with InfoNCE loss. The demo supplies training pairs only, so evaluate retrieval quality separately on held-out pairs.

#### Configuration Examples

**Example 1: Building a Custom Tokenizer**
```json
{
  "General": {
    "TrainingObjective": "TokenizerOnly"
  },
  "Vocabulary": {
    "MinFrequency": 2
  }
}
```

**Example 2: Exporting the initial token embeddings**
```json
{
  "General": {
    "TrainingObjective": "EmbeddingsOnly"
  },
  "Embeddings": {
    "VocabSize": 10000,
    "EmbedDim": 256,
    "MaxSeqLength": 512
  },
  "Vocabulary": {
    "MinFrequency": 5
  }
}
```

**Example 3: Sentence Embeddings Training**
```json
{
  "General": {
    "TrainingObjective": "SentenceEmbeddings"
  },
  "Training": {
    "SentenceEmbedding": {
      "Pooling": "mean",
      "Normalize": true,
      "Temperature": 0.05,
      "SymmetricLoss": true
    }
  }
}
```

Pass the pair dataset on the command line, for example `.\pascalgpt.trainer.exe -c sentence-config.json pairs.jsonl`. Each JSONL line can use `sentence1` and `sentence2` for the two texts.

**Example 4: Training for Later Fine-Tuning**
```json
{
  "General": {
    "TrainingObjective": "FullModel"
  },
  "Training": {
    "Epochs": 10,
    "BatchSize": 32
  }
}
```

#### Files after training

For a dataset named `dataset.txt`, the trainer exports to `model\dataset\`. The runner reads the architecture from `config.json`, the BPE tokenizer from `tokenizer.json` and weights from `model.safetensors`. The trainer also saves a copy of the base configuration as `dataset.json`. Preserve any separate `-train` overrides to reproduce the run.

To continue an interrupted run, keep the original dataset and the per-model `cache\` directory, including `checkpoint.bin`. The exported SafeTensors weights serve inference and the separate finetuner.

### JSONL Training Logs

The trainer writes one JSON object per line. These examples show selected fields from four records.

```jsonl
{"type":"meta","vocab_size":10000,"embed_dim":256,"num_layers":6}
{"type":"step","epoch":1,"step":10,"batch_loss":4.3210,"avg_loss":4.4567}
{"type":"epoch_end","epoch":1,"train_loss":3.8912,"val_loss":4.0123}
{"type":"training_end","total_duration_sec":1234.5,"reason":"completed"}
```

**Features:**

- **Real-time Updates**: Logs are flushed periodically (default every 10 steps) during training
- **Structured Format**: Each line is valid JSON for easy parsing
- **Comprehensive Metrics**: Tracks loss, perplexity, gradient norms, tokens/sec, and more
- **Dashboard Integration**: Compatible with external monitoring tools and web dashboards

**Log Types:**

| Type | Description | When Written |
|------|-------------|-------------|
| **meta** | Training configuration and model architecture | Start of training |
| **step** | Per-step metrics (loss, gradients, throughput) | Every training step |
| **epoch_end** | Epoch summary with validation metrics | End of each epoch |
| **training_end** | Final summary and completion reason | Training completion |

**File Handling:**

The trainer writes `processing.jsonl` in the model directory for live monitoring. At completion it copies that file to `training_<yyyymmdd_hhnnss>_<dataset>.jsonl` in the same directory and keeps the live log.

**Training Dashboards:**

PascalGPT includes two options for real-time training monitoring:

**Option 1: Python Dashboard**

A Python-based web dashboard for training visualization:

```bash
# From the project directory
python Python/training_console/training_console.py
```

The Python dashboard provides:
- Live loss and perplexity charts
- Training speed metrics (tokens/sec)
- Gradient statistics and clipping indicators
- Progress tracking and ETA estimates

**Option 2: HTTP Log Server (logserver)**

The [HTTP log server](logserver/html/README.md) serves `processing.jsonl` from the model directory.

The HTTP server provides:
- Web-based interface accessible from any browser
- Real-time training metrics without Python dependency
- Lightweight alternative to the Python dashboard
- JSONL log file streaming

**Configuration:**

```pascal
// In your training code
Logger := TTrainingLogger.Create('logs/training.jsonl', 10); // Flush every 10 steps
try
  Logger.LogMetadata(TrainingConfig, VocabSize, EmbedDim, NumLayers, NumHeads, MaxSeqLen);
  // ... training loop
finally
  Logger.FinalizeLog; // Copies to final filename
  Logger.Free;
end;
```

---


## GPU Architecture

### GPU Residency Chain

PascalGPT implements a **full GPU residency chain** that minimizes data transfers between CPU and GPU. Once data is uploaded, it stays on the GPU throughout all transformer sub-layers.

```mermaid
graph TD
    CPU_In[CPU Input] -- H2D --> GPU_In[GPU d_Input]
    GPU_In -- Resident --> LN1[LayerNorm 1]
    LN1 -- Resident --> Att[Attention]
    Att -- GPU Add --> Res1[Residual 1]
    Res1 -- Resident --> LN2[LayerNorm 2]
    LN2 -- Resident --> FF[FeedForward]
    FF -- GPU Add --> Res2[Residual 2]
    Res2 -- D2H --> CPU_Out[CPU Result]
```

**Key optimizations:**
- **Single Upload / Single Download**: Exactly 1 H2D (input) and 1 D2H (result) per transformer block
- **Weight Caching**: Weights are uploaded once and kept GPU-resident via `RegisterWeight()`
- **Device-to-Device Operations**: All intermediate operations use `MatMulDeviceToDevice`
- **Memory Pool**: Intermediate tensors are allocated from `TCUDAMemoryPool` for efficient reuse

### Weight Registration & Caching

Weights must be explicitly registered for GPU caching to work:

```pascal
// Called by TPascalGPTModel.UploadWeightsToGPU
TCUDAMath.RegisterWeight(WeightMatrix, d_GPUPointer);
```

**Cache behavior:**
- **HIT**: Weight found in GPU cache, no transfer needed
- **MISS (expected)**: During calibration or when VRAM is insufficient
- **WARNING: Weight MISS!**: Anomaly - registered weight not found (indicates bug)

> **Note**: `CalibrateThresholds` uses random matrices and does not register weights, so MISS logs during calibration are expected.

### GPU Backward Pass

The backward pass supports GPU acceleration with some current limitations:

- **FeedForward GPU backward**: Uses cached GPU activations; falls back to CPU for non-GELU activations
- **Attention GPU backward**: Uses GPU cache with CPU fallback for RoPE (temporary)
- **LayerNorm**: CPU backward with forward recompute (GPU kernels in development)

For kernel sources and compilation instructions, see the [CUDA documentation](Lib/Cuda/README.MD).

---

## Usage Guide

### 1. Preparing Data

For next-token training, provide a text corpus with more than 1,000 words. A fresh run learns the BPE vocabulary from the corpus, then prepares training and validation sequences using the configured [sequence mode](#sequence-modes). The [Quick Start](#quick-start-delphi-developer) includes a complete example.

### 2. Training the Model

From the working directory used in the Quick Start, use the same preset to continue an interrupted run with a compatible checkpoint.

```powershell
.\pascalgpt.trainer.exe -resume -c ..\PresetTraining\training.debug.json dataset.txt
```

To change training settings for a new run, put supported fields in an override file, for example `{"Training":{"Epochs":3}}`, and pass its path with `-train`. Keep architecture, sequence mode and objective in the base preset.

### 3. Text Generation

The runner can generate a single completion with `infer` (shown in the Quick Start), accept one UTF-8 prompt per line from a pipe, or start an interactive completion session. From the same working directory, run:

```powershell
.\runner.exe --model .\model\dataset
```

Each prompt starts an independent completion. Multi-turn `--chat` requires a Qwen2.5 GGUF with the supported embedded ChatML template. SafeTensors support includes compatible Dolphin, GPT-2, Qwen2/Qwen2.5 and Llama-family exports. GGUF support is specific to Qwen2. See the [runner README](Demos/runner/README.md#supported-models) for tokenizer, weight format and hardware requirements.

## Data Science & DataFrame

PascalGPT provides a `TDataFrame` component inside `PascalGPT.DataFrame` for standard, structured machine-learning data manipulation. It acts as a memory-efficient, columnar data store compatible directly with both CPU matrices and GPU device memory.

### Key Features
- **Multi-threaded CSV Loading**: Loads large datasets efficiently by using `TParallel.For` to map-reduce chunks.
- **Native Data Ingestion**: Load directly from any `TDataSet` (e.g., FireDAC `TFDMemTable`, SQL queries) via `LoadFromDataSet` with automatic type mapping and pre-allocation.
- **Pandas-like Inspection**: `Head` to preview rows and `Describe` to get dataset statistics.
- **Fast Shuffling**: `Shuffle` uses the Fisher-Yates algorithm to randomize a virtual index list `FIndices`, fully avoiding expensive raw data shuffling.
- **Z-Score Normalization**: The `Normalize` method scales continuous numerical attributes (`ctFloat32`, `ctFloat64`) for better neural network convergence.
- **Label Encoding**: Map categorical text (`ctString`) into dense integer features (`ctInt32`) via `LabelEncode`.
- **GPU Batch Extraction**: `GetBatchAsDeviceMatrix` creates a stacked pointer memory buffer directly inside the GPU (`TDeviceMatrix`), avoiding redundant allocations.
- **IDataProvider Architecture**: Generic `TDataFrameProvider` wraps DataFrames to yield `TTensorBatch` (separate `Features` and `Targets` matrices) for training loops, decoupling structured data from NLP token pipelines.
- **Zero-Copy Dataset Splits**: Dynamically split DataFrames into Train and Validation views via `IDataProvider.Split` using index slicing without duplicating data in memory.
- **LoRA & Fine-Tuning Ready**: Structured tabular data feeds purely numeric feature/target tensors directly into the network, designed to natively support future LoRA layers.

### Example usage

```pascal
var
  DF: TDataFrame;
  GPUFeatures: TDeviceMatrix;
begin
  DF := TDataFrame.Create;
  try
    DF.LoadFromCSV('data.csv');
    DF.LabelEncode('StrCategory', 'TargetClass');
    DF.Normalize('NumericFeature');
    DF.Shuffle; // Randomize rows for training

    // Directly extract batch 0 containing 128 rows into the GPU
    GPUFeatures := DF.GetBatchAsDeviceMatrix(128, 0, ['NumericFeature', 'TargetClass']);
    try
      // Use GPUFeatures pointer for your Neural Network ...
    finally
      if GPUFeatures.IsValid then
        TCUDAContext.FreeDeviceMemory(GPUFeatures.d_Ptr);
      GPUFeatures.Clear;
    end;
  finally
    DF.Free;
  end;
end;
```

## Memory & Performance Notes (MrMath, FP16, CUDA, FastMM)

**MrMath Dependency**

PascalGPT builds on the MrMath library for all core numerical operations:

- TDoubleMatrix is used for:
 - activations,
 - gradients,
 - most internal computations.
 - Many operations are designed assuming MrMath s matrix convention (width   height).
- CUDA acceleration (PascalGPT.CUDA.Math) works in tandem with MrMath s data layout.

Because of this:

- MrMath must be available in your Delphi Library Path for compilation.
- PascalGPT is not intended to be used without MrMath.

**FP16 Storage (PascalGPT.FP16Matrix)**

For better memory efficiency, large weight matrices can be stored using FP16:

- Weights and embeddings can be stored in TFP16Matrix-style structures internally.
- Activations and certain critical operations still run in Double for numerical stability.
- This strategy:
 - reduces RAM usage (often significantly),
 - allows loading larger models on the same machine.

From a user perspective, most of this is transparent: you configure the model as usual, and the library manages FP16 vs Double internally.

**CUDA Acceleration**

If you have a compatible NVIDIA GPU:

- PascalGPT.CUDA.pas manages context creation and device discovery.
- PascalGPT.CUDA.Math.pas contains GPU-accelerated operations (matmul, softmax, etc.).
- When enabled, heavy linear algebra operations are offloaded to the GPU when possible.

CPU training uses MrMath. The standalone Win64 inference runner requires a compatible NVIDIA GPU.

**FastMM 4 (Optional but Recommended During Development)**

FastMM 4 is not a hard requirement for PascalGPT to work, but it is extremely useful when:
- Developing new layers or modifying the internal code.
- Tracking down leaks or incorrect memory ownership in your own integration code.

Typical benefits:

- Detailed leak reports at application shutdown.
- Detection of:
  - double frees,
  - invalid pointers,
  - memory corruption scenarios.

Basic idea to use it (simplified):

```
program PascalGPT_Demo;

uses
  FastMM4,
  System.SysUtils,
  PascalGPT.Model;
  // other units...
begin
  // Your application initialization and main code here.
end.
```
> You can enable FastMM in Debug builds and disable it for final Release builds if you want minimal overhead.


## API Reference

| Class | Relevant entry points | Source |
|---|---|---|
| `TPascalGPTDataset` | Load examples with `LoadFromTextFile`. The trainer then splits example indices and prepares sequences. | [Dataset](Lib/PascalGPT.Dataset.pas) |
| `TBPEProcessor` | Learn BPE merges with `BuildMergeRules`, convert text with `Encode` and `Decode`, and write runner tokenizer files with `ExportHFTokenizer`. | [BPE tokenizer](Lib/PascalGPT.BPETokenizer.pas) |
| `TPascalGPTModel` | Run token IDs through `ForwardWithTokens` or `ForwardBatch`. Export weights with `SaveSafetensors`. Save and restore training checkpoints with `SaveCheckpoint` and `LoadCheckpoint`. | [Model](Lib/PascalGPT.Model.pas) |
| `TPascalGPTTrainer` | Call `Train` on prepared sequences. For sentence embeddings, supply the vocabulary and call `SetSentencePairs` before training. | [Training loop](Lib/PascalGPT.Training.pas) |
| `TAdamOptimizer` | Apply parameter updates with `Step`, clear gradients with `ZeroGrad` and adjust the `LearningRate` property. | [Optimizer](Lib/PascalGPT.Optimizer.pas) |
| `TInferenceModel` | The runner uses the architecture-specific `Forward` implementation for next-token scores. Tokenization, sampling and console output are separate parts of the generation loop. | [Inference model](Lib/PascalGPT.Inference.Model.pas) and [runner](Demos/runner/pascalgpt.runner.dpr) |
| `TCUDAContext` and `TCUDAMath` | Initialize CUDA and query devices with `TCUDAContext`. The training math layer supplies matrix operations such as `MatMul` and caches weights with `RegisterWeight`. | [CUDA context](Lib/PascalGPT.CUDA.pas) and [CUDA math](Lib/PascalGPT.CUDA.Math.pas) |
| `TTrainingLogger` | Write metadata, step and epoch records with `LogMetadata`, `LogStepEx` and `LogEpochEnd`. Call `FinalizeLog` to archive the live log. | [Training logger](Lib/PascalGPT.Training.Logger.pas) |
| `TVRAMOptimizationHelper` | Clear model caches with `ClearAllModelCaches` and calculate micro-batch size with `GetMicroBatchSize`. | [VRAM optimization](Lib/PascalGPT.Training.VRAMOptimization.pas) |

## Troubleshooting

### "MemSet is undefined"

-   **Cause**: Older version of `PascalGPT.CUDA.Math.pas` or missing CUDA declarations.
    
-   **Fix**: Update to the latest version of the library where `cuMemsetD32` and related calls are exported correctly.
    

### "Out of Memory" (GPU)

-   **Cause**: Batch size or model dimensions are too large for available VRAM.
    
-   **Fix**:
    
    -   With manual batching, reduce `Training.BatchSize` in the base configuration or the `-train` override.
        
    -   Reduce `Embeddings.EmbedDim`, `Transformer.NumLayers` or `Embeddings.MaxSeqLength` in the base configuration.
        
    -   Verify that no other heavy GPU workloads are running.
        

### "Broadcast dimension mismatch"

-   **Cause**: Incompatible matrix shapes during operations (e.g. wrong sequence length or inconsistent model parameters).
    
-   **Fix**:
    
    -   Check `Embeddings.MaxSeqLength` against the input sequence length and verify that `Embeddings.EmbedDim` is divisible by `Transformer.NumHeads`.
        
    -   Double-check all dimensions in `config.json` are consistent.
        

### "Unit MrMath.* not found"

-   **Cause**: MrMath is not in the Delphi Library Path.
    
-   **Fix**:
    
    -   Add the path to the MrMath source directory in:
        
        -   **Tools ? Options ? Language ? Delphi ? Library ? Library Path** (Win64).
            
    -   Rebuild the project.
        

###  FastMM leak report at shutdown 

-   **Cause**: FastMM is correctly reporting allocations that were not freed before application exit.
    
-   **Fix**:
    
    -   Inspect the log produced by FastMM.
        
    -   Ensure model, tokenizer, datasets and other objects are properly freed.
        
    -   This is a development aid, not a PascalGPT runtime requirement.
        

----------

_Documentation for PascalGPT (development snapshot). Details may change as the library evolves._
