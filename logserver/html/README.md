# PascalGPT Log System

This directory contains the tools for logging and visualizing the training process of PascalGPT models. It consists of a Delphi-based HTTP server for streaming logs and a web-based dashboard for real-time monitoring and configuration.

## Log Server (`delphi/logserver.exe`)

The Log Server is a standalone HTTP server built with the Horse framework. Its primary function is to serve the training logs (specifically `processing.jsonl`) to the web dashboard, enabling live updates during training.

### How to Use

1.  **Build**: Compile the project in `delphi/logserver.dproj`.
2.  **Run**: Launch the executable from the command line, specifying the directory where your training logs are located.

```bash
logserver.exe <path_to_logs_directory> [port]
```

-   **Arguments**:
    -   `<path_to_logs_directory>`: The folder containing `processing.jsonl`.
    -   `[port]`: Optional. The port to run the server on (default: `9000`).

**Example:**
```bash
logserver.exe "C:\PascalGPT\logs" 9000
```

The server will start and be accessible at `http://localhost:9000/`.

## Dashboard (`html/dashboard.html`)

The Dashboard provides a visual interface to monitor training metrics such as Loss, Gradient Norm, and Tokens/sec in real-time.

### How to Connect

1.  Open `html/dashboard.html` in your web browser.
2.  Ensure the **Log Server** is running.
3.  In the "Server URL" field at the top, enter the URL to your log file (default is `http://localhost:9000/processing.jsonl`).
4.  Click the **Connect** button.
5.  Check "Auto-refresh (5 s)" to automatically update the charts as training progresses.

Alternatively, you can load a static local file using the "Open processed JSONL file" button in the sidebar.

## Control Panel (`html/controlpanel.html`)

The Control Panel is a graphical interface for editing the `config.json` file used by the PascalGPT training pipeline. It allows you to easily modify model architecture and training hyperparameters.

### Main Options

*   **General**: Set the `LogLevel` and `TrainingObjective` (e.g., SentenceEmbeddings, FullModel, TokenizerOnly).
*   **Vocabulary**: Configure `MinFrequency` for token inclusion.
*   **Dataset**: Adjust sequence handling with `SequenceMode` (Truncate, Chunk, Packed), `ChunkLen`, and `ChunkStride`.
*   **Embeddings**: Define `VocabSize`, `EmbedDim`, `MaxSeqLength`, and activation functions (GELU, SiLU, ReLU).
*   **Transformer**: Customize the model architecture:
    *   `NumHeads`, `HiddenDim`, `NumLayers`
    *   Toggle `UseRoPE` (Rotary Positional Embeddings), `UsePreNorm`.
*   **Training**: comprehensive hyperparameter tuning:
    *   **Basics**: `Epochs`, `BatchSize`, `LearningRate`, `WeightDecay`, `Dropout`.
    *   **Optimization**: `GradientClipNorm`, `GradientAccumulationSteps`, `LossScaling`.
    *   **Hardware**: Enable `UseGPUTraining`, `UseMixedPrecision` (FP16), and `UseGPULoss`.
    *   **Sentence Embedding Specifics**: Pooling strategy (mean, max, cls), Normalization, and Temperature.
*   **Early Stopping**: Configure automatic training stoppage based on validation loss or accuracy.
