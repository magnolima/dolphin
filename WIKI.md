# Dolphi 🐬 Wiki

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

The Dolphin repository root is the `/lib` directory, which contains all framework components. The structure is organized as follows:

- **`/Cuda`**
  - CUDA-related units and kernel definitions.
  - Contains `.cu` source files and a Windows batch script (`CompileCuda2PTX.bat`) to compile kernels to PTX format.
  - Used by `PascalGPT.CUDA` and `PascalGPT.CUDA.Math` for GPU acceleration.

- **`/demos`**
  - Demo applications showing how to wire up tokenizer, model, training loop, configuration files and text generation.
  - **`trainer/`** - `pascalgpt.trainer.dpr` - Main training application
  - **`runner/`** - `pascalgpt.runner.dpr` - CLI text generation interface

- **`/tests`**
  - Test applications for GPU residency and functionality validation.
  - **`TestGPUResidency.dpr`** - CUDA memory and performance tests

- **`/PresetTraining`**
  - Example JSON configuration files for training.
  - Contains presets for different model sizes:
    - `training.tiny.json` - Very small models (quick experiments)
    - `training.small.json` - Small models
    - `training.medium.json` - Medium models (10-50MB dataset)
    - `training.debug.json` - Debug configuration

- **`/Python`**
  - Python utilities for experimentation and interoperability.
  - **`/tools`** - Validation and LoRA fine-tuning tools:
    - `modeling_pascalgpt.py` - Hugging Face model class
    - `validate_safetensors.py` - SafeTensors file validation
    - `pascalora.py` - LoRA fine-tuning
    - `infer_pascalgpt.py` - Inference utilities
  - **`/training_console`** - Python dashboard for real-time training visualization

- **`/logserver`**
  - HTTP server for training visualization.
  - Web-based dashboard to monitor training progress in real-time.
  - See `logserver/README.md` for details.

- **`/DOCS`**
  - Additional documentation files.
  - **`WIKI.md`** - This document, a complete reference and step-by-step guide.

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
    - `PascalGPT.CUDA.BatchBuffers.pas` - GPU memory pooling

  - **Tokenization & I/O:**
    - `PascalGPT.BPETokenizer.pas` - Byte Pair Encoding tokenizer
    - `PascalGPT.Vocabulary.pas` - Vocabulary management
    - `PascalGPT.IO.SafeTensors.pas` - SafeTensors format reader/writer
    - `PascalGPT.Storage.pas` - Model checkpoint management
    - `PascalGPT.Generation.pas` - Text generation utilities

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
- **[MakerAi](https://github.com/gustavoeenriquez/MakerAi)** (Optional, only for LLM Optimizer)
  - Required only if you enable LLM-based hyperparameter optimization.
- **NVIDIA GPU** (Optional but recommended)  
  - Compute Capability 6.0+ for CUDA acceleration.
- **FastMM 4** (Optional, development / debugging)  
  - A high-performance memory manager for Delphi.  
  - Strongly recommended while developing with PascalGPT to:
    - detect memory leaks,
    - catch invalid frees,
    - get detailed leak reports during shutdown.

### Step-by-Step Installation

1. **Clone the Repository**

   ```bash
   git clone https://github.com/magnolima/PascalGPT.git
   ```

2. **Install Dependencies**

- Clone MrMath and add its src path to your Delphi Library Path (Win64).
- If you plan to use LLM Optimizer, clone MakerAi and add its src path to your Delphi Library Path (Win64).
- Make sure the PascalGPT root folder (which is the `/lib` directory) is in your project search path.
- Define `LLMTUNNING` only when using LLM Optimizer (a library hook, `OnLLMOptimize`; the trainer demo no longer wires it up). If you do not want the optimizer, leave `LLMTUNNING` undefined and keep `UseLLMOptimizer` disabled.

3. **CUDA Setup (Optional)**
 - Ensure you have the latest NVIDIA drivers installed.
 - Install the CUDA Toolkit if you plan to recompile kernels.
 - PascalGPT dynamically loads nvcuda.dll at runtime.
 - Any PTX/kernels required by PascalGPT.CUDA.Math should either:
   - be located in the application directory, or
   - be compiled/embedded according to the CUDA helper scripts under `Cuda/CompileCuda2PTX.bat`.

4. **Build the Demo**
- Open `demos/trainer/pascalgpt.trainer.dpr` in Delphi.
- Select configuration Release and platform Windows 64-bit.
- Build the project.
- The resulting `pascalgpt.trainer.exe` will be your main entry point for running quick experiments.

---
**Quick Start (Delphi Developer)**

This section is for Delphi developers who just want to see PascalGPT working end-to-end as soon as possible.

1. **Create a plain text file, for example**

- dataset.txt

Populate it with some sample text (a few paragraphs or multiple documents). For first experiments, use a small corpus just to validate the pipeline. Try different training objectives such as `EmbeddingsOnly` or `FullModel`.

- Note: `SentenceEmbeddings` typically requires more compute and memory. In our current pipeline, the dataset is provided as raw text pairs, so tokenization happens during training (per step/batch), unlike regular pretraining where data can be pre-tokenized/packed ahead of time. For this objective, we recommend setting UseGPUTraining = true.

2. **Use or Adapt a Training Preset**

In the `/PresetTraining` folder you can:

- pick an existing `config.json` and `config.train.json`, or
- copy one of them and adjust parameters such as `embed_dim`, `num_layers`, `batch_size`, etc.

Below a full `config.json` example:

```
{
  "General": {
    "LogLevel": "full",
    "Description": "GPT-2ish - STABLE",
    "TrainingObjective": "FullMode",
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
    "NumHeads": 12,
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

Side-note: look at /Python/training_console folder, this is an UI Python for properly create the JSON config file with all sections set in place.

We have also a html simple http server side project (/logserver), to help visualize the training process, look at the README.MD there inside for details.

For training you can have a separated configuration file, so you can keep experimenting without the need to process the whole model from the scratch, the demo allows you to skip straight to the training phase.

The demo will:

- Load the configuration files.
- Load and tokenize the dataset.
- Train or load the BPE tokenizer (depending on whether the vocab already exists).
- Initialize the PascalGPT model according to config.json.
- Run the training loop according to config.train.json.
- Save model weights to model.safetensors.

4. **Generate Text from Delphi Code** (WIP)

In Delphi, you can generate text using the generator class:

```
var
  Generator: TPascalGPTGenerator;
  GenConfig: TGenerationConfig;
begin
  GenConfig := TGenerationConfig.Default;
  GenConfig.Temperature := 0.8;

  Generator := TPascalGPTGenerator.Create(Model, Tokenizer);
  try
    Writeln(Generator.Generate('Once upon a time', GenConfig));
  finally
    Generator.Free;
  end;
end;
```
> Note: In the demo, model loading and generator creation is usually already wired; you mostly need to adjust configs and then call generation.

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
Maps token IDs to dense vectors and adds positional information. Supports both sinusoidal and Rotary Position Embeddings (RoPE).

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

- Generation (PascalGPT.Generation)
Implements text generation with sampling strategies (temperature, top-k, top-p) for inference.

- Storage (PascalGPT.Storage)
Manages model checkpoints, saving/loading weights, and SafeTensors format handling.

- ChromaDB Integration (PascalGPT.ChromaDB)
Optional integration with ChromaDB for vector embeddings storage and retrieval (requires `UseChromaDB` compile flag).


## Configuration Guide

PascalGPT uses JSON files for configuration. The demo accepts:

- `-c` for the main model configuration
- `-train` for training-specific overrides (only the keys present are applied, e.g. a file with just `{"Training": {"UseGPUTraining": true}}` turns a CPU config into a GPU run)
- `-y` to run unattended (never prompt; starts a new run unless `-resume` is given)
- `-resume` to continue this dataset's interrupted run from `model\<dataset>\cache\checkpoint.bin`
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
| **Truncate** | Clips sequences to `MaxSeqLen` | Simple datasets, fixed-length inputs |
| **Chunk** | Splits long sequences with overlap using `ChunkStride` | Preserving all data, long documents |
| **Packed (Stream)** | Concatenates sequences into a dense stream | Maximum GPU utilization, efficiency |

Configure in JSON:
```json
{
  "Training": {
    "SequenceMode": "Packed",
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
| **Mode** | `min` for loss, `max` for accuracy-like metrics |
| **MinDelta** | Minimum improvement to qualify as progress |
| **Patience** | Epochs to wait before stopping |
| **MinEpochs** | Minimum epochs before early stopping can trigger |
| **RestoreBestWeights** | Load best checkpoint when stopping |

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

**Training Objectives** control where the training pipeline stops, enabling specialized workflows for different use cases such as tokenizer-only builds, embedding generation for RAG systems, or checkpoint creation for continued training.

#### Available Objectives

| Objective | Description | Pipeline Stops After | Exports | Model Created |
|-----------|-------------|---------------------|---------|---------------|
| **FullModel** | Default. Complete training pipeline | Final model export | safetensors, config.json, vocab, merges | ? Yes |
| **TokenizerOnly** | Build vocabulary and tokenizer only | BPE vocabulary creation | vocab.json, merges.txt | ? No |
| **EmbeddingsOnly** | Train embeddings without Transformer | Embeddings export | embeddings.npy, embeddings.cached, vocab, merges | ? No |
| **SentenceEmbeddings** | Train sentence embeddings | Contrastive Loss Training | safetensors, config.json, vocab, merges | ? Yes |
| **FineTune** | Same as FullModel | Final model export | safetensors, config.json, vocab, merges | ? Yes |

#### Configuration

Add to your `config.json` or `train_config.json`:

```json
{
  "General": {
    "Description": "my-embeddings-project",
    "LogLevel": "full",
    "TrainingObjective": "EmbeddingsOnly"
  }
}
```

**Default Behavior:**
- If `TrainingObjective` is not specified, defaults to `FullModel`
- No breaking changes to existing configurations

#### Pipeline Behavior

**TokenizerOnly:**
```
Dataset Load ? Vocabulary Creation ? Export vocab.json/merges.txt ? EXIT
```
- Skips: Embeddings, Model, Training
- Use case: Build vocabularies for external tools or analysis

**EmbeddingsOnly:**
```
Dataset Load ? Vocabulary Creation ? Embeddings Training ? Export .npy/.sqlite ? EXIT
```
- Skips: Transformer model creation, Training loop
- Use case: Generate embeddings for RAG, semantic search, or vector databases
- Exports both NumPy format and SQLite cache

**SentenceEmbeddings:**
```
Dataset Load (JSONL Pairs) ? Vocabulary ? Embeddings ? Encoder ? Contrastive Loss ? EXIT
```
- Trains the model to align sentence pairs (e.g., questions and answers)
- Uses InfoNCE loss with symmetric option
- Exports: Validated Sentence Transformer model
- Use case: Semantic Search, Clustering, RAG

> **💡 Concept: Normal LLMs vs. Sentence Embeddings**
> 
> **Normal LLMs (Language Models)** are designed to **predict the next word**. They act as highly advanced autocomplete engines.
> - **Objective:** Cross-entropy loss over the vocabulary (predicting the next token).
> - **Use Cases:** Text generation, conversation (chatbots), translation, and summarization.
> 
> **Sentence Embeddings** use contrastive learning to **compare sentences**. They compress an entire sentence into a single high-dimensional coordinate (a vector). Similar sentences are plotted close together; different sentences are plotted far apart.
> - **Objective:** Contrastive loss (InfoNCE) over pairs in a batch (measuring vector distance).
> - **Use Cases:** Semantic search, document clustering, and Retrieval-Augmented Generation (RAG).


**FullModel / FineTune:**
```
Dataset Load ? Vocabulary ? Embeddings ? Model ? Training ? Final Export ? EXIT
```
- Complete pipeline with production-ready artifacts
- `FineTune` is identical: the trainer demo loads no base weights (use `Demos/finetuner` to fine-tune a trained model)
- The former `PretrainOnly` was the same as `FullModel` and was removed; a config that still names it runs as `FullModel`. To continue an interrupted run use `-resume`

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

**Example 2: Generating Embeddings for RAG**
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
  "SentenceEmbedding": {
    "Pooling": "mean",
    "Normalize": true,
    "Temperature": 0.05,
    "SymmetricLoss": true
  },
  "Dataset": {
    "DatasetFilename": "pairs.jsonl"
  }
}
```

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

#### Exit Messages

When a training objective is reached, the pipeline terminates with a success message:

```
-------------------------------------------------------
Training objective reached: EmbeddingsOnly
Exported:
  - embeddings.npy
  - embeddings.cached (SQLite)
  - vocab.json, merges.txt
Pipeline terminated successfully.
-------------------------------------------------------
```

All objectives exit with **code 0** (success) when reaching their target stop point.

### JSONL Training Logs

PascalGPT generates real-time training logs in **JSONL (JSON Lines)** format for monitoring and analysis:

```json
{"type":"meta","vocab_size":10000,"embed_dim":256,"num_layers":6,...}
{"type":"step","epoch":1,"step":10,"batch_loss":4.3210,"avg_loss":4.4567,...}
{"type":"epoch_end","epoch":1,"train_loss":3.8912,"val_loss":4.0123,...}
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

During training, logs are written to `processing.jsonl` for live monitoring. Upon completion:
- Logs are copied to the final filename (e.g., `training_2026-02-08.jsonl`)
- `processing.jsonl` remains for dashboard compatibility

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

A built-in HTTP server for training visualization:

```bash
# From the project directory
cd logserver
# See logserver/README.md for detailed setup instructions
```

The HTTP server provides:
- Web-based interface accessible from any browser
- Real-time training metrics without Python dependency
- Lightweight alternative to the Python dashboard
- JSONL log file streaming

See `logserver/README.md` for detailed setup and usage instructions.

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

For details on CUDA kernels, see [CUDA Documentation](../Cuda/README.MD).

---

## Usage Guide

### 1. Preparing Data

Create a plain text file (e.g., dataset.txt) containing your training corpus. The model learns to predict the next token based on this text.

- No special markup or JSON is required.
- Multiple lines are allowed; the dataset is typically treated as a long stream of text for next-token prediction.

### 2. Training the Model

Run the trainer demo application with your configuration and dataset:

```bash
# From the lib directory
demos\trainer\pascalgpt.trainer.exe -c config.json -train config.train.json dataset.txt
```

Or build and run from Delphi IDE:
- Open `demos/trainer/pascalgpt.trainer.dpr`
- Set platform to Win64
- Build and Run (F9)

The process will:

- Load and tokenize the dataset.
- Train the BPE tokenizer (if the vocabulary does not exist yet).
- Initialize the model with the configured dimensions.
- Run the training loop for the specified epochs.
- Save the model weights to .safetensors.

### 3. Text Generation

Use the runner demo for text generation:

```bash
# From the lib directory
demos\runner\pascalgpt.runner.exe -c config.json -m model.safetensors
```

Or build and run from Delphi IDE:
- Open `demos/runner/pascalgpt.runner.dpr`
- Set platform to Win64
- Build and Run (F9)

Basic pattern in code:

```
var
  Generator: TPascalGPTGenerator;
  GenConfig: TGenerationConfig;
begin
  GenConfig := TGenerationConfig.Default;
  GenConfig.Temperature := 0.8;

  Generator := TPascalGPTGenerator.Create(Model, Tokenizer);
  try
    Writeln(Generator.Generate('Once upon a time', GenConfig));
  finally
    Generator.Free;
  end;
end;
```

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
      GPUFeatures.Clear; // Free GPU memory using the record's method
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

If CUDA is not available:

- The framework falls back to CPU (MrMath) implementations.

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


### API Reference

Below is a high-level overview of key classes. Refer to the source units in the repository for full details.

`TPascalGPTModel` `(PascalGPT.Model.pas)`

The main class representing the GPT model.

- `function Forward(Input: TDoubleMatrix): TDoubleMatrix;`
  - Runs a forward pass on a batch of token embeddings.

- `procedure SaveToFile(const FileName: string; ADtype: TDType = TDType.dtF32);`
  - Exports weights to Safetensors format.

`TPascalGPTTrainer` `(PascalGPT.Training.pas)`

Handles the training loop and optimization.

- Configures batches, runs forward/backward passes.
- Applies optimizer steps (AdamW).
- Uses configuration loaded from config.json and config.train.json.

`TAdamWOptimizer` `(PascalGPT.Optimizer.pas)`

Implements the AdamW optimizer with weight decay and learning rate scheduling.

- `procedure Update(Weights, Gradients: TDoubleMatrix);`
  - Updates weights using AdamW algorithm.

- `procedure SetLearningRate(LR: Double);`
  - Adjusts the learning rate during training.

`TPascalGPTDataset` `(PascalGPT.Dataset.pas)`

Handles dataset loading, preprocessing, and batching.

- `constructor Create(const FileName: string; Config: TDatasetConfig);`
  - Loads and tokenizes the dataset.

- `function GetBatch(Index: Integer): TBatchData;`
  - Returns a batch for training.

`TPascalGPTGenerator` `(PascalGPT.Generation.pas)`

Implements text generation from a trained model.

- `function Generate(const Prompt: string; const Config: TGenerationConfig): string;`
  - Generates text with sampling strategies (temperature, top-k, top-p).

`TCUDAContext` `(PascalGPT.CUDA.pas)`

Manages GPU resources.

- `procedure Initialize;`
  - Loads the CUDA driver and prepares the device.

- `function IsCUDAAvailable: Boolean;`
  - Returns True if a compatible GPU is found and initialized.

`TCUDAMath` `(PascalGPT.CUDA.Math.pas)`

Provides GPU-accelerated matrix operations.

- `class function MatMul(const A, B: TDoubleMatrix; TransposeB: Boolean): TDoubleMatrix;`
  - GPU-accelerated matrix multiplication with automatic dispatch.

- `class procedure RegisterWeight(Weight: TDoubleMatrix; GPUPointer: Pointer);`
  - Registers a weight matrix for GPU caching.

`TBPETokenizer` (`PascalGPT.BPETokenizer.pas`)
- Handles tokenization and detokenization.

- `procedure Train(const Corpus: string; VocabSize: Integer);`
  - Learns merge rules from training text.

- `function Encode(const Text: string): TArray<Integer>;`
  - Converts input text to token IDs.

- `function Decode(const Tokens: TArray<Integer>): string;`
  - Converts token IDs back to text.

`TTrainingLogger` (`PascalGPT.Training.Logger.pas)`

Handles JSONL training log generation.

- `procedure LogMetadata(const Config: TTrainingConfig; ...);`
  - Writes training configuration and model architecture to log.

- `procedure LogStep(Epoch, Step, TotalSteps: Integer; ...);`
  - Records per-step training metrics (loss, gradients, throughput).

- `procedure LogEpochEnd(Epoch: Integer; TrainLoss, ValLoss, TrainPpl, ValPpl, DurationSec: Double);`
  - Logs epoch-level summaries with validation metrics.

- `procedure FinalizeLog;`
  - Copies `processing.jsonl` to final filename on training completion.

`TVRAMOptimizationHelper` (`PascalGPT.Training.VRAMOptimization.pas`)

Utilities for memory-efficient training.

- `class procedure ClearAllModelCaches(Model: TPascalGPTModel);`
  - Clears GPU activation caches to free VRAM.

- `class function GetMicroBatchSize(TotalBatchSize, AccumulationSteps: Integer): Integer;`
  - Calculates optimal micro-batch size for gradient accumulation.

`function Encode(const Text: string): TArray<Integer>`;
- Converts input text to token IDs.

`function Decode(const Tokens: TArray<Integer>): string`;
- Converts token IDs back to text.

`TTrainingLogger` (`PascalGPT.Training.Logger.pas`)
- Handles JSONL training log generation.

`procedure LogMetadata(const Config: TTrainingConfig; ...)`;
- Writes training configuration and model architecture to log.

`procedure LogStep(Epoch, Step, TotalSteps: Integer; ...)`;
- Records per-step training metrics (loss, gradients, throughput).

`procedure LogEpochEnd(Epoch: Integer; TrainLoss, ValLoss, TrainPpl, ValPpl, DurationSec: Double)`;
- Logs epoch-level summaries with validation metrics.

`procedure FinalizeLog`;
- Copies `processing.jsonl` to final filename on training completion.

`TVRAMOptimizationHelper` (`PascalGPT.Training.VRAMOptimization.pas`)
- Utilities for memory-efficient training.

`class procedure ClearAllModelCaches(Model: TPascalGPTModel)`;
- Clears GPU activation caches to free VRAM.

`class function GetMicroBatchSize(TotalBatchSize, AccumulationSteps: Integer): Integer`;
- Calculates optimal micro-batch size for gradient accumulation.


## Troubleshooting

### "MemSet is undefined"

-   **Cause**: Older version of `PascalGPT.CUDA.Math.pas` or missing CUDA declarations.
    
-   **Fix**: Update to the latest version of the library where `cuMemsetD32` and related calls are exported correctly.
    

### "Out of Memory" (GPU)

-   **Cause**: Batch size or model dimensions are too large for available VRAM.
    
-   **Fix**:
    
    -   Reduce `batch_size` in `config.train.json`.
        
    -   Reduce `embed_dim`, `num_layers` or `max_seq_len` in `config.json`.
        
    -   Verify that no other heavy GPU workloads are running.
        

### "Broadcast dimension mismatch"

-   **Cause**: Incompatible matrix shapes during operations (e.g. wrong sequence length or inconsistent model parameters).
    
-   **Fix**:
    
    -   Ensure `max_seq_len` matches or exceeds the sequence length used in training and generation.
        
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
