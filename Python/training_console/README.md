# Dolphin 🐬 Training Log Viewer

A lightweight real-time visualizer for Dolphin training logs.

## Features

- **Real-time monitoring**: Auto-refresh every 2 seconds with automatic completion detection
- **Manual refresh**: Button to reload data on demand
- **Training status display**: Shows current state (In Progress/Completed/Interrupted) with timestamp
- **Elapsed time tracking**: Live display of training duration (updates with total when completed)
- **Progress indicator**: Progress bar showing current epoch, step, and overall completion percentage
- **Dataset title**: Prominently displayed dataset name above graphs
- **Metadata display**: Shows all training configuration parameters
- **Epoch summary table**: Displays train/val loss, perplexity, and duration for each epoch
  - In-progress epochs shown with asterisk and highlighted background
- **Interactive graphs**:
  - Loss over time (batch, average, EMA)
  - Gradient norm tracking (pre-clip and post-clip)
  - Time per step
  - Epoch boundaries marked with vertical blue dashed lines and labels
  - Lines break between epochs to avoid misleading vertical connections

## Installation

### Recommended: Using Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Alternative: Global Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python training_viewer.py
```

1. Click "Open Log File" and select your `.jsonl` training log
2. The viewer will automatically refresh when the file is updated
3. Toggle "Auto-refresh" off if you want manual control
4. Use "Refresh" button to manually reload data

## Log Format

The viewer expects JSONL format with three types of entries:

### Meta (training configuration)
```json
{"type":"meta","dataset":"IMDB_cleaned","vocab_size":10000,"embed_dim":256,"num_layers":6,"num_heads":8,"max_seq_len":256,"lr":0.0005,"weight_decay":0.0001,"dropout":0.1,"batch_size":64,"epochs":2,"grad_clip":3.0,"timestamp":"2025-12-30T21:28:24"}
```

### Step (per-batch metrics)
```json
{"type":"step","epoch":1,"step":1,"total_steps":306,"batch_loss":9.2163,"avg_loss":9.2163,"ema":9.2163,"grad_norm":3.0,"tokens":16384,"time_ms":75168}
```

### Epoch End (epoch summary)
```json
{"type":"epoch_end","epoch":1,"train_loss":3.4521,"val_loss":3.6789,"train_ppl":31.56,"val_ppl":39.67,"duration_sec":456.7}
```

## Requirements

- Python 3.7+
- tkinter (usually included with Python)
- matplotlib
- watchdog

## Interface Layout

```
┌─────────────────────────────────────────────────────────────┐
│ [Open Log] [Refresh] [✓ Auto-refresh]  Current file: ...   │
├──────────────┬──────────────┬──────────────────────────────┤
│              │              │                              │
│  Training    │   Epoch      │                              │
│  Config      │   Summary    │      Loss Graph              │
│  (Metadata)  │   Table      │                              │
│              │              │                              │
│              │              ├──────────────────────────────┤
│              │              │   Gradient Norm Graph        │
│              │              ├──────────────────────────────┤
│              │              │   Time per Step Graph        │
└──────────────┴──────────────┴──────────────────────────────┘
│ Status: Last updated: HH:MM:SS                             │
└─────────────────────────────────────────────────────────────┘
```

## Notes

- Lightweight implementation using tkinter (native Python GUI)
- Minimal dependencies for easy deployment
- Epoch boundaries are marked with red dashed lines on graphs
- All graphs share the same x-axis (training steps)
