# Dolphin Embedder Demo

Dolphin Pascal GPT is an artificial intelligence library built natively in Delphi/Object Pascal.
It allows direct inference on the CPU and GPU via the CuRAND and CUBLAS (CUDA) libraries.
Large KBs can be broken into smaller blocks using the Sliding Window (Chunk Stride) technique.
The main feature of PascalGPT is that developers do not need Python.

Ollama uses llama.cpp in the background; Dolphin uses its own engine from scratch.

## Usage

This is a standalone CLI tool for extracting Sentence Embeddings from a Knowledge Base file (.txt, .csv, or .jsonl) for RAG (Retrieval-Augmented Generation) applications.

### Command Line Interface

You can run the embedder directly from the command line:

```bash
pascalgpt.embedder.exe -c <config_file.json>
```

- `-c <file>`: Load configuration from the specified JSON file. If omitted, the tool searches for `embedder.json` in the current directory.
- `-h`: Display the help message.

### Configuration (`embedder.json`)

The embedder behavior is governed by `embedder.json`. Here are the main configuration blocks:

#### `[General]`
- **`ModelSafetensors`**: Path to the base model `.safetensors` file.
- **`VocabularyFile`**: Path to the tokenizer `vocab.json` file.
- **`DatasetFile`**: The Knowledge Base file to process:
  - Unstructured plain text (`.txt`): Uses the Sliding Window technique to break the text into manageable chunks.
  - Structured text (`.csv` / `.jsonl`): Processes each row/record as a distinct semantic document (no chunking).
- **`OutputVectors`**: Destination path for the generated embeddings (e.g., `embeddings.csv`).
- **`ChunkSize`**: The limit of tokens per text chunk (only applies to `.txt`).
- **`ChunkStride`**: How many tokens to jump forward when creating the next chunk (only applies to `.txt`). Overlap = `ChunkSize - ChunkStride`.
- **`UseGPU`**: Accelerates inference significantly when set to `true` (requires CUDA).

#### `[Transformer]`
- **`MaxSeqLength`**: The absolute maximum sequence limit allowed by the loaded transformer model block.
- **`UseRoPE` / `UseAbsolutePositionalEncoding`**: Overrides base positional encodings depending on the model architecture you're inferring against.

#### `[SentenceEmbedding]`
- **`Pooling`**: The algorithm used to squash sequence tensors into a 1D vector. Valid options are `"mean"`, `"cls"`, and `"lasttoken"`.
- **`Normalize`**: Whether to apply L2 normalization to the resulting vector. Usually highly recommended (`true`) for calculating Cosine Similarity later in Vector Databases.