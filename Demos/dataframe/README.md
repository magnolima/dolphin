# 🐬Dolphin - TDataFrame & DataFrameDemo

This directory contains `DataFrameDemo.dpr`, which demonstrates the capabilities of `TDataFrame` -- PascalGPT's native columnar data structure for Machine Learning pipelines and tabular data manipulation.

**Unit:** `PascalGPT.DataFrame.pas` | **Version:** v0.3.0 | **Delphi:** 12+

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Type Reference](#type-reference)
4. [TColumn\<T\> -- Typed Columnar Storage](#tcolumnt----typed-columnar-storage)
5. [TDataFrame -- The DataFrame](#tdataframe----the-dataframe)
6. [TTensorBatch -- GPU Batch Payload](#ttensorbatch----gpu-batch-payload)
7. [IDataProvider & TDataFrameProvider -- Training Pipeline](#idataprovider--tdataframeprovider----training-pipeline)
8. [Usage Guide](#usage-guide)
9. [Running the Demo](#running-the-demo)

---

## Overview

`TDataFrame` is a high-performance, strongly-typed columnar data structure designed to load, process, scale, and extract tabular datasets. It bridges the gap between raw data sources (CSV files, database result sets) and the tensor types (`TDoubleMatrix`, `TDeviceMatrix`, `TFP16Matrix`) consumed by PascalGPT's neural network engine.

### Key Features

- **Multi-threaded CSV Loading** -- Parallel Map-Reduce parsing using `TParallel.For`, one thread per CPU core.
- **Strongly Typed Columns** -- Contiguous `TArray<T>` storage per column with O(1) random access via `TDictionary`.
- **6 Column Types** -- `ctFloat16`, `ctFloat32`, `ctFloat64`, `ctInt32`, `ctString`, `ctBool`.
- **Missing Value Handling** -- Packed `UInt64` bitmasks (1 bit per row) track nulls without polluting numerical data.
- **Statistical Analysis** -- `Mean`, `StdDev` (Welford's numerically stable algorithm), `Min`, `Max` -- all null-aware.
- **Pre-processing** -- `LabelEncode` (categorical string to integer mapping), `Normalize` (Z-Score, in-place).
- **Virtual Shuffling** -- Fisher-Yates on an index array; actual columnar data never moves in memory.
- **Train/Validation Split** -- Zero-copy splits via index slices; both providers share the same underlying DataFrame.
- **Multi-Tier Extraction:**
  - **FP64 (CPU):** `ExtractToDoubleMatrix` -> `TDoubleMatrix`
  - **FP32 (GPU):** `ExtractToDeviceMatrix` -> `TDeviceMatrix` (single `cuMemcpyHtoD` call)
  - **FP16 (Storage):** `TColumn<T>.ToFP16Matrix` -> `TFP16Matrix`
- **Batch Iteration** -- `IDataProvider` / `TDataFrameProvider` provide memory-efficient batch extraction for training loops.

---

## Architecture

```
                +-----------------------------+
                |        Data Sources         |
                |   CSV File  |  TDataSet     |
                +------+------+-------+-------+
                       |              |
               LoadFromCSV     LoadFromDataSet
            (multi-threaded)    (single-thread)
                       |              |
                +------v--------------v-------+
                |          TDataFrame          |
                |  FColumns: Dict<IBaseColumn> |
                |  FIndices: Virtual Row Map   |
                +------+-----------+----------+
                       |           |
                  Direct API    IDataProvider
                       |           |
            +----------+---+  +----+---------------+
            |              |  |                    |
     ExtractToDouble  ExtractTo  TDataFrameProvider
       Matrix(CPU)    Device     .GetBatch(GPU)
                      Matrix     .Split(Train/Val)
                      (GPU)
```

**Memory layout:** Each column is a contiguous `TArray<T>`. Multi-column extractions produce matrices shaped `[NumCols x NumRows]` (Width = columns, Height = rows). GPU uploads use a single `cuMemcpyHtoD` for the entire interleaved buffer.

**Ownership rules:**
- `TDataFrame` owns all its `IBaseColumn` instances. Destroying the DataFrame releases them.
- `TDataFrameProvider` does **not** own the DataFrame. The caller must keep the DataFrame alive.
- All returned matrices (`TDoubleMatrix`, `TDeviceMatrix`, `TFP16Matrix`) and `TTensorBatch` records are owned by the caller and **must be freed** after use.

---

## Type Reference

### TColumnType

Enum that declares the precision tier of a column:

| Value | Backing Type | Use Case |
|---|---|---|
| `ctFloat16` | `THalf` (Word) | Compact weight/embedding storage |
| `ctFloat32` | `Single` | GPU default, ML training data |
| `ctFloat64` | `Double` | CPU compute, `TDoubleMatrix` interop |
| `ctInt32` | `Integer` | Labels, token IDs, class targets |
| `ctString` | `string` | Categorical text (pre-encoding) |
| `ctBool` | `Boolean` | Binary flags |

---

## TColumn\<T\> -- Typed Columnar Storage

`TColumn<T>` is the generic, contiguous-memory column that implements `IBaseColumn`. Each column holds its typed `TArray<T>` plus a packed `UInt64` null bitmask.

### Construction

Columns are created through `TDataFrame.AddColumn<T>`:

```pascal
var Col: TColumn<Single>;
Col := DF.AddColumn<Single>('feature_a', ctFloat32);
```

### Data Access

| Member | Description |
|---|---|
| `Items[Index]: T` | Default indexed property (read/write, O(1), bounds-checked) |
| `RawData: TArray<T>` | Direct pointer to the backing array (for `Move()` or raw iteration) |
| `Add(Value)` | Append a typed value (auto-grows capacity) |
| `AddNull` | Append a null entry (sets bitmask bit, does not write data) |
| `IsNull(Index): Boolean` | Check if row `Index` is null (inline, O(1)) |
| `SetNull(Index, Value)` | Manually set/clear the null flag for a row |
| `EnsureCapacity(N)` | Pre-allocate to at least N elements (capacity doubles each growth) |
| `Clear` | Release all data and reset count to 0 |

### Statistics (Null-Aware)

All statistics skip null rows automatically. Only meaningful for numeric column types (`ctFloat16`, `ctFloat32`, `ctFloat64`, `ctInt32`).

| Method | Description |
|---|---|
| `Mean: Double` | Arithmetic mean via Welford's online algorithm |
| `StdDev: Double` | Population standard deviation (Welford's two-pass) |
| `Min: Double` | Minimum value across non-null rows |
| `Max: Double` | Maximum value across non-null rows |

### Per-Column Tensor Extraction

Each column can independently produce a **column vector** (`Width=1, Height=Count`):

| Method | Output Type | Precision |
|---|---|---|
| `ToDoubleMatrix` | `TDoubleMatrix` | FP64, nulls become `0.0` |
| `ToDeviceMatrix` | `TDeviceMatrix` | FP32, GPU upload via CUDA |
| `ToFP16Matrix` | `TFP16Matrix` | FP16, compact storage |

### Properties

| Property | Type | Description |
|---|---|---|
| `Name` | `string` | Column identifier |
| `ColumnType` | `TColumnType` | Declared precision tier |
| `Count` | `Integer` | Number of rows (including nulls) |

---

## TDataFrame -- The DataFrame

### Construction & Lifecycle

```pascal
var DF: TDataFrame;
DF := TDataFrame.Create;
try
  // ... use DF ...
finally
  DF.Free;  // releases all columns
end;
```

### Column Management

| Method | Description |
|---|---|
| `AddColumn<T>(Name, DataType): TColumn<T>` | Register a typed column. Raises if name already exists. |
| `Col<T>(Name): TColumn<T>` | O(1) typed access by name. Raises if not found. |
| `HasColumn(Name): Boolean` | Check if a column with the given name exists. |
| `ColCount: Integer` | Number of registered columns. |
| `RowCount: Integer` | Number of loaded rows. |

### Data Loading (I/O)

#### LoadFromCSV

```pascal
procedure LoadFromCSV(const FileName: string; Separator: Char = ',');
```

Multi-threaded Map-Reduce CSV loader:
1. **Header parsing** -- First line is treated as column names.
2. **Auto-registration** -- Columns in the CSV header that were not pre-declared via `AddColumn<T>` are auto-registered as `ctString`.
3. **Map phase** -- File is split into `ProcessorCount` chunks; each thread parses its chunk into thread-local arrays (lock-free).
4. **Reduce phase** -- Thread results are stitched sequentially into contiguous final column arrays via `Move()`.

Pre-declaring columns before loading locks their type:

```pascal
DF.AddColumn<Single>('price', ctFloat32);  // CSV values parsed as Single
DF.LoadFromCSV('data.csv');
// 'price' is ctFloat32; undeclared columns default to ctString
```

#### LoadFromDataSet

```pascal
procedure LoadFromDataSet(DataSet: TDataSet);
```

Loads from any `TDataSet` descendant (`TFDMemTable`, FireDAC queries, etc.):
- Auto-maps `TFieldType` to `TColumnType` (e.g. `ftInteger` -> `ctInt32`, `ftFloat` -> `ctFloat32`, `ftBoolean` -> `ctBool`, others -> `ctString`).
- Pre-allocates capacity using `DataSet.RecordCount`.
- Preserves null fields via `AddNull`.
- DataSet must be active (open) before calling.

### Inspection

| Method | Description |
|---|---|
| `Head(N: Integer = 5)` | Print the first N rows to console (tab-separated, respects shuffle order via `FIndices`). |
| `Describe` | Print column summary table: name, type, count, mean (numeric columns only). |

### Pre-processing

#### Shuffle

```pascal
procedure Shuffle;
```

Fisher-Yates shuffle on the virtual index array `FIndices`. The actual column data is **never moved** in memory -- only the index mapping changes. This means `Head` and batch extraction reflect the shuffled order, while `Items[physicalIndex]` always accesses the original physical position.

#### LabelEncode

```pascal
procedure LabelEncode(const SourceColName, DestColName: string);
```

Maps unique string values from `SourceColName` to sequential integer IDs (0, 1, 2, ...) in a new `ctInt32` column named `DestColName`. The encoding is deterministic and operates on physical row order (shuffle-independent). Null source values produce null destination entries.

```pascal
DF.LabelEncode('category', 'category_id');
// 'cat_0' -> 0, 'cat_1' -> 1, ...
```

#### Normalize

```pascal
procedure Normalize(const ColName: string);
```

Applies in-place Z-Score normalization: `x' = (x - mean) / stddev`. Supports `ctFloat32` and `ctFloat64` columns only. If `stddev = 0`, uses `1.0` to avoid division by zero. Null values are skipped.

### ML Output Paths (Matrix Extraction)

#### Multi-Column CPU Extraction

```pascal
function ExtractToDoubleMatrix(const ColNames: array of string): TDoubleMatrix;
```

Stacks selected numeric columns into a single `TDoubleMatrix` shaped `[NumCols x NumRows]`. String/Bool columns are skipped. Caller owns the result.

#### Multi-Column GPU Extraction

```pascal
function ExtractToDeviceMatrix(const ColNames: array of string): TDeviceMatrix;
```

Builds an interleaved FP32 buffer on the CPU, then uploads to the GPU in a single `cuMemcpyHtoD` call. Result shape: `[NumCols x NumRows]`. Respects the current shuffle order via `FIndices`. Requires CUDA to be initialized. Caller owns the result.

#### Batch GPU Extraction

```pascal
function GetBatchAsDeviceMatrix(BatchSize, BatchIndex: Integer;
                                 const ColNames: array of string): TDeviceMatrix;
```

Extracts a single batch slice (rows `[BatchIndex*BatchSize .. (BatchIndex+1)*BatchSize-1]`) from the shuffled indices directly to GPU. Result shape: `[NumCols x ActualBatchSize]`. Handles partial last batches automatically.

#### View-Based Batch Extraction

```pascal
function ExtractBatchByIndices(const ViewIndices: TArray<Integer>;
                                BatchStart, BatchCount: Integer;
                                const ColNames: array of string): TDeviceMatrix;
```

Low-level primitive used by `TDataFrameProvider.Split`. Resolves physical row positions from an arbitrary external index array, packs them into an interleaved FP32 buffer, and uploads to GPU. Caller owns the result.

### Properties

| Property | Type | Description |
|---|---|---|
| `RowCount` | `Integer` | Total number of loaded rows |
| `ColCount` | `Integer` | Number of registered columns |
| `Indices` | `TArray<Integer>` | Read-only access to the virtual shuffle map |

---

## TTensorBatch -- GPU Batch Payload

Record returned by `IDataProvider.GetBatch`:

```pascal
TTensorBatch = record
  Features:  TDeviceMatrix;   // [NumFeatureCols x BatchSize] on GPU (FP32)
  Targets:   TDeviceMatrix;   // [NumTargetCols  x BatchSize] on GPU (FP32)
  BatchSize: Integer;         // Actual row count (may be < requested for last batch)
  IsEmpty:   Boolean;         // True if no data was extracted

  procedure Free;  // Releases both GPU buffers; always call after use
end;
```

**Always check `IsEmpty` before accessing `Features`/`Targets`.** Always call `Batch.Free` when done to release GPU memory.

---

## IDataProvider & TDataFrameProvider -- Training Pipeline

### IDataProvider (Interface)

Decouples the training engine from the data source. The same interface is used for both NLP token sequences and DataFrame-backed tabular data.

| Method | Description |
|---|---|
| `GetRowCount: Integer` | Total rows visible to this provider |
| `GetBatchCount(BatchSize): Integer` | Number of full/partial batches for a given batch size |
| `Shuffle` | Randomize row order (delegates to the underlying DataFrame) |
| `GetBatch(BatchIndex, BatchSize, FeatureCols, TargetCols): TTensorBatch` | Extract one batch to GPU |
| `Split(TrainRatio, TrainProvider, ValProvider)` | Create two non-overlapping view providers |

### TDataFrameProvider (Concrete Implementation)

```pascal
TDataFrameProvider = class(TInterfacedObject, IDataProvider)
```

**Does NOT own the DataFrame.** The caller must keep the DataFrame alive for the entire lifetime of the provider.

#### Lifecycle

```pascal
// Full-dataset provider:
Provider := TDataFrameProvider.Create(DF);

// View-based providers are created internally by Split (not user-constructed).
```

#### Shuffle -> Split -> Iterate Pattern

```pascal
Provider := TDataFrameProvider.Create(DF);
Provider.Shuffle;  // randomize before splitting
Provider.Split(0.8, TrainProv, ValProv);
// TrainProv sees 80% of shuffled rows
// ValProv sees the remaining 20% -- guaranteed non-overlapping

for Epoch := 1 to NumEpochs do
begin
  TrainProv.Shuffle;  // re-shuffle training data each epoch
  for B := 0 to TrainProv.GetBatchCount(BatchSize) - 1 do
  begin
    Batch := TrainProv.GetBatch(B, BatchSize, ['feat_a', 'feat_b'], ['label']);
    try
      if not Batch.IsEmpty then
      begin
        // Forward + backward pass with Batch.Features and Batch.Targets
      end;
    finally
      Batch.Free;
    end;
  end;
end;
```

#### How Split Works Internally

1. Snapshots the current shuffled index array.
2. Slices it into two non-overlapping segments: `[0..TrainCount-1]` and `[TrainCount..N-1]`.
3. Creates two `TDataFrameProvider` view instances, each locked to its index slice.
4. No row data is ever copied -- both views read from the same column arrays.

---

## Usage Guide

### 1. Create and Load Data

```pascal
var DF: TDataFrame;
begin
  DF := TDataFrame.Create;
  try
    // Pre-declare columns to lock their type (optional but recommended)
    DF.AddColumn<Single>('feature_a', ctFloat32);
    DF.AddColumn<Integer>('label', ctInt32);

    // Load from CSV (undeclared columns auto-register as ctString)
    DF.LoadFromCSV('dataset.csv');

    // Or load from a database result set
    // DF.LoadFromDataSet(MyMemTable);

    // Preview data
    DF.Head(5);
```

### 2. Inspect and Access

```pascal
    // Summary statistics
    DF.Describe;

    // O(1) typed access
    WriteLn('feature_a[0] = ', DF.Col<Single>('feature_a')[0]:0:4);
    WriteLn('Mean:  ', DF.Col<Single>('feature_a').Mean:0:4);
    WriteLn('StdDev:', DF.Col<Single>('feature_a').StdDev:0:4);
    WriteLn('Min:   ', DF.Col<Single>('feature_a').Min:0:4);
    WriteLn('Max:   ', DF.Col<Single>('feature_a').Max:0:4);

    // Check for column existence
    if DF.HasColumn('category') then
      WriteLn('category[0] = ', DF.Col<string>('category')[0]);
```

### 3. Pre-process

```pascal
    // Convert categorical strings to integer IDs
    DF.LabelEncode('category', 'category_id');

    // Z-Score normalize a numeric column in-place
    DF.Normalize('feature_a');

    // Virtual shuffle (data stays in place)
    DF.Shuffle;
```

### 4. Extract to Framework Tensors

```pascal
    // FP64 CPU matrix
    CPUMat := DF.ExtractToDoubleMatrix(['feature_a', 'feature_b']);
    try
      WriteLn('CPU shape: ', CPUMat.Width, 'x', CPUMat.Height);
    finally
      CPUMat.Free;
    end;

    // FP16 storage (per-column)
    FP16Mat := DF.Col<Single>('feature_a').ToFP16Matrix;
    try
      WriteLn('FP16 shape: ', FP16Mat.Width, 'x', FP16Mat.Height);
    finally
      FP16Mat.Free;
    end;

    // FP32 GPU (requires CUDA)
    DevMat := DF.ExtractToDeviceMatrix(['feature_a', 'feature_b']);
    try
      WriteLn('GPU shape: ', DevMat.Width, 'x', DevMat.Height);
    finally
      DevMat.Free;
    end;
```

### 5. Training Pipeline with Batches

```pascal
var
  Provider, TrainProv, ValProv: IDataProvider;
  Batch: TTensorBatch;
begin
  Provider := TDataFrameProvider.Create(DF);
  Provider.Shuffle;
  Provider.Split(0.8, TrainProv, ValProv);

  Batch := TrainProv.GetBatch(0, 32, ['feature_a'], ['label']);
  try
    if not Batch.IsEmpty then
    begin
      // Batch.Features: [1 x 32] on GPU
      // Batch.Targets:  [1 x 32] on GPU
    end;
  finally
    Batch.Free;
  end;
```

---

## Running the Demo

The demo `DataFrameDemo.dpr` generates a dummy CSV (`dummy_dataset.csv`, 100k rows) and optionally loads a real `planets.csv` exoplanet dataset. It performs:

1. **LoadFromDataSet** -- `TFDMemTable` data ingest with mixed types (Integer, Float, String, Boolean).
2. **IDataProvider Batch Iteration** -- GPU batch extraction with `TDataFrameProvider.GetBatch`.
3. **Train/Validation Split** -- Demonstrates `Shuffle` -> `Split(0.8)` with non-overlapping index verification.
4. **Planets Dataset Analysis** -- Real-world data: `Head`, `Describe`, column statistics, discovery method distribution, multi-planet system counts, and `LabelEncode`.
5. **Multi-Tier Extraction** -- CPU (`TDoubleMatrix`), FP16 (`TFP16Matrix`), full GPU (`TDeviceMatrix`), and batch GPU (`GetBatchAsDeviceMatrix`) with timing measurements.

Compile and run `DataFrameDemo.dpr` from Delphi IDE or command line. GPU features require NVIDIA CUDA hardware and `nvcuda.dll` accessible on the system.
