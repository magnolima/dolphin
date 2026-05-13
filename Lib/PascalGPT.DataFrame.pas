{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
  It's designed for developers who want full control over tokenization, vocabulary,
  and neural network logic -- implemented natively in Object Pascal.

  # PascalGPT.DataFrame v0.3.0  API: 2026-02-24

  A columnar, Pandas-like DataFrame for data science and ML data loading.
  Key design goals:
    - Contiguous memory per column (TArray<T>) for zero-copy tensor creation.
    - Multi-threaded Map-Reduce CSV loading using TParallel.For.
    - 3 precision tiers: FP16 (storage), FP32/Single (GPU), FP64/Double (CPU).
    - O(1) column access via TDictionary.

  Author: Magno Lima
  Compatible: Delphi 12+
	License: MIT License
  =============================================================================== }

{$IFDEF DEBUG}
  {$R+} {$Q+} {$C+} {$O-}
{$ELSE}
  {$R-} {$Q-} {$C-} {$O+} {$INLINE ON}
{$ENDIF}

unit PascalGPT.DataFrame;

interface

uses
  System.SysUtils, System.Classes, System.Generics.Collections, System.Math,
  System.Threading,
  Data.DB,            // TDataSet, TField, TFieldType
  Matrix,             // TDoubleMatrix (FP64 CPU)
  PascalGPT.Types,
  PascalGPT.CUDA,     // TCUDAContext, TCUdeviceptr
  PascalGPT.CUDA.Math,// TCUDAMath, TDeviceMatrix
  PascalGPT.FP16Matrix;// TFP16Matrix, THalf

type
  // Supported column precision tiers
  TColumnType = (
    ctFloat16,  // FP16 -- compact weight/embedding storage (via THalf)
    ctFloat32,  // FP32 -- GPU default, ML training data
    ctFloat64,  // FP64 -- CPU compute, interop with TDoubleMatrix
    ctInt32,    // 32-bit integer labels, token IDs
    ctString,   // UTF-8 strings
    ctBool      // Boolean flags
  );

  // Base interface: allows typed columns to live in the same TDictionary
  IBaseColumn = interface
    ['{F4A70809-D6DF-44D1-903C-901B8AABB9C0}']
    function GetName: string;
    function GetColumnType: TColumnType;
    function GetCount: Integer;
    procedure Clear;
    property Name: string read GetName;
    property ColumnType: TColumnType read GetColumnType;
    property Count: Integer read GetCount;
  end;

  // Generic columnar storage: contiguous TArray<T> + UInt64 null bitmask
  TColumn<T> = class(TInterfacedObject, IBaseColumn)
  private
    FName: string;
    FData: TArray<T>;
    FNullMask: TArray<UInt64>; // 1 bit per row, packed into 64-bit words
    FCount: Integer;
    FAllocated: Integer;
    FColType: TColumnType;

    function GetData(Index: Integer): T;
    procedure SetData(Index: Integer; const Value: T);
    // GetNullWord is intentionally inlined into IsNull/SetNull for performance
  protected
    function GetName: string;
    function GetColumnType: TColumnType;
    function GetCount: Integer;
  public
    constructor Create(const AName: string; AColType: TColumnType);
    destructor Destroy; override;

    // Grow-on-demand allocation (doubles capacity each time)
    procedure EnsureCapacity(ACapacity: Integer);
    function IsNull(Index: Integer): Boolean; inline;
    procedure SetNull(Index: Integer; Value: Boolean); inline;

    procedure Add(const Value: T);
    procedure AddNull;
    procedure Clear;

    // Statistics using Welford's online algorithm (numerically stable, skips nulls)
    function Mean: Double;
    function StdDev: Double;
    function Min: Double;
    function Max: Double;

    // Output bridges to framework types
    function ToDoubleMatrix: TDoubleMatrix;   // FP64 CPU path
    function ToDeviceMatrix: TDeviceMatrix;  // FP32 GPU path (direct upload)
    function ToFP16Matrix: TFP16Matrix;      // FP16 storage path

    property Items[Index: Integer]: T read GetData write SetData; default;
    property Name: string read GetName;
    property ColumnType: TColumnType read GetColumnType;
    property Count: Integer read GetCount;
    property RawData: TArray<T> read FData; // Direct pointer access for Move()
  end;

  TDataFrame = class
  private
    FColumns: TDictionary<string, IBaseColumn>;
    FOrderedNames: TList<string>;
    FRowCount: Integer;
    FIndices: TArray<Integer>; // Virtual row pointers for Shuffling/Batching

    procedure InitializeIndices;

    function GetColumnCount: Integer;
    function GetRowCount: Integer;

    // Internal chunk parser executed by each thread (lock-free)
    // Optimized CSV parser using PChar for in-place parsing (no Split allocations)
    procedure ParseCSVChunkFast(const LinesBatch: TArray<string>; StartIdx, EndIdx: Integer;
                                const Separator: Char;
                                const ColNames: TArray<string>;
                                const ColTypes: TArray<TColumnType>;
                                var LocalFloatData: TArray<TArray<Single>>;
                                var LocalDblData:   TArray<TArray<Double>>;
                                var LocalIntData:   TArray<TArray<Int32>>;
                                var LocalStrData:  TArray<TArray<string>>;
                                var LocalBoolData:  TArray<TArray<Boolean>>;
                                var LocalNullMasks: TArray<TArray<UInt64>>;
                                out ChunkRowCount: Integer);
  public
    constructor Create;
    destructor Destroy; override;

    // --- Column Management ---

    // Add a typed column. Returns the concrete TColumn<T> for direct access.
    function AddColumn<T>(const Name: string; DataType: TColumnType): TColumn<T>;
    // O(1) typed access by name.
    function Col<T>(const Name: string): TColumn<T>;
    function HasColumn(const Name: string): Boolean;
    // Deep copy of the DataFrame (copies all column buffers + indices)
    function Clone: TDataFrame;
    // Shallow copy (shares columns; new index array). Useful for view-like operations (e.g., Shuffle).
    function CloneShallow: TDataFrame;
    // Drop a column by name (removes from both dictionary and ordered list).
    procedure DropColumn(const Name: string);
    // Reset virtual indices to identity order (undo Shuffle).
    procedure ResetIndices;

    // --- I/O ---

    // Multi-threaded Map-Reduce CSV loader.
    // Columns that already exist keep their declared type.
    // New columns discovered from the header default to ctString.
    // MaxThreads can be used to limit parser concurrency (0 = use processor count).
    procedure LoadFromCSV(const FileName: string; Separator: Char = ','; MaxThreads: Integer = 0);

    // Export rows to a CSV file in the current FIndices order (honours Shuffle/Split).
    // Pass an empty ColNames array ([]) to export all columns in declaration order.
    // NullValue defines the token written for null cells (default: empty string).
    procedure SaveToCSV(const FileName: string;
                        const ColNames: array of string;
                        Separator: Char = ',';
                        WriteHeader: Boolean = True;
                        const NullValue: string = '');

    // Load from any TDataSet (TFDMemTable, FireDAC, etc.).
    // Columns that already exist keep their declared type.
    // New columns are auto-registered based on TFieldType.
    procedure LoadFromDataSet(DataSet: TDataSet);

    // --- Inspection (Pandas-like) ---

    // Print first N rows to console.
    procedure Head(N: Integer = 5);
    // Print column summary: name, type, count, mean (numeric cols).
    procedure Describe;
    // Print data quality report: NULL counts and percentages for all columns.
    procedure ReportDataQuality;

    // --- Pre-processing & Operations ---

    // Shuffle the virtual indices using Fisher-Yates
    procedure Shuffle;

    // Map string categories to integer IDs (new ctInt32 column)
    procedure LabelEncode(const SourceColName, DestColName: string);

    // Normalize (Z-Score) a numeric column in-place
    procedure Normalize(const ColName: string);
    // Normalize (Z-Score) a numeric source column into a NEW destination column (non-destructive).
    // If Overwrite=True and DestColName exists, it will be dropped and recreated.
    procedure NormalizeTo(const SourceColName, DestColName: string; Overwrite: Boolean = False);

    // Get top N rows sorted by a numeric column (descending order by default)
    // FilterCol: column name to check for filter condition (e.g., 'valor_centavos')
    // FilterValue: rows where FilterCol <= this value are excluded (use 0 to exclude zeros)
    // SortCol: column to sort by (e.g., 'valor_centavos')
    // ResultCols: columns to include in output
    // Ascending: True to sort min-to-max, False to sort max-to-min
    // Returns array of physical row indices
    function GetTopN(const FilterCol: string; FilterValue: Single;
                     const SortCol: string; N: Integer;
                     const ResultCols: array of string;
                     Ascending: Boolean = False): TArray<Integer>;

    // Search for rows where a string column contains the search term (case-insensitive)
    // Returns array of physical row indices
    function SearchContains(const ColName: string; const SearchTerm: string): TArray<Integer>;

    // --- ML Output Paths ---

    // Stack selected columns into a TDoubleMatrix [ColCount x RowCount] (CPU FP64).
    // Caller owns the returned object.
    function ExtractToDoubleMatrix(const ColNames: array of string): TDoubleMatrix;

    // Upload selected columns into a TDeviceMatrix on the GPU (FP32).
    // Requires CUDA to be initialized. Caller owns the returned TDeviceMatrix.
    function ExtractToDeviceMatrix(const ColNames: array of string): TDeviceMatrix;

    // Extract a specific batch mapping using FIndices
    function GetBatchAsDeviceMatrix(BatchSize, BatchIndex: Integer; const ColNames: array of string): TDeviceMatrix;

    // Extract a batch from an arbitrary external index array (used by view-based split).
    // Indices[BatchStart .. BatchStart+BatchCount-1] are the physical row indices to read.
    // Caller owns the returned TDeviceMatrix.
    function ExtractBatchByIndices(const ViewIndices: TArray<Integer>;
                                   BatchStart, BatchCount: Integer;
                                   const ColNames: array of string): TDeviceMatrix;

    property RowCount: Integer read GetRowCount;
    property ColCount: Integer read GetColumnCount;
    // Read-only access to the virtual index array (used by TDataFrameProvider.Split)
    property Indices: TArray<Integer> read FIndices;
  end;

  // -------------------------------------------------------------------------
  // Batch payload returned by IDataProvider.
  // Features  = input  matrix [NumFeatureCols x BatchSize] on GPU (FP32).
  // Targets   = output matrix [NumTargetCols  x BatchSize] on GPU (FP32).
  // IsEmpty flags an exhausted or invalid batch (caller must check before use).
  // -------------------------------------------------------------------------
  TTensorBatch = record
    Features:  TDeviceMatrix;
    Targets:   TDeviceMatrix;
    BatchSize: Integer;
    IsEmpty:   Boolean;

    // Release GPU memory. Always call after use if IsEmpty = False.
    procedure Free;
  end;

  // -------------------------------------------------------------------------
  // Generic data source interface for the training engine.
  // Keeps the trainer decoupled from both NLP token sequences and DataFrames.
  // -------------------------------------------------------------------------
  IDataProvider = interface
    ['{A9C3F4D1-7B2E-4A1C-8D5F-0E6B2C3A4D5F}']
    // Total rows available in this provider.
    function GetRowCount: Integer;
    // Number of full batches for a given batch size.
    function GetBatchCount(BatchSize: Integer): Integer;
    // Randomize row order (virtual Fisher-Yates on the underlying DataFrame).
    procedure Shuffle;
    // Extract one batch. Caller must call Batch.Free when done.
    function GetBatch(BatchIndex, BatchSize: Integer;
                      const FeatureCols: array of string;
                      const TargetCols:  array of string): TTensorBatch;
    // Create two view providers sharing the same DataFrame memory.
    // TrainRatio = fraction for training (e.g. 0.8 = 80% train, 20% val).
    // Call Shuffle before Split to randomize which rows go to each split.
    procedure Split(TrainRatio: Single;
                    out TrainProvider, ValProvider: IDataProvider);
    property RowCount: Integer read GetRowCount;
  end;

  // -------------------------------------------------------------------------
  // Concrete IDataProvider backed by a TDataFrame.
  // Does NOT own the DataFrame -- the caller must keep DF alive.
  // -------------------------------------------------------------------------
  TDataFrameProvider = class(TInterfacedObject, IDataProvider)
  private
    FDataFrame:   TDataFrame;
    // FViewIndices holds the exact physical row indices this provider is allowed
    // to access. When nil, the provider covers all rows (full DataFrame mode).
    FViewIndices: TArray<Integer>;

    function GetRowCount: Integer;
    function GetBatchCount(BatchSize: Integer): Integer;

    // Private constructor used by Split to create view providers
    constructor CreateView(ADataFrame: TDataFrame; const AViewIndices: TArray<Integer>);
  public
    // Full-dataset constructor: provider sees all rows via the DataFrame's FIndices.
    constructor Create(ADataFrame: TDataFrame);

    procedure Shuffle;
    function GetBatch(BatchIndex, BatchSize: Integer;
                      const FeatureCols: array of string;
                      const TargetCols:  array of string): TTensorBatch;

    // Split into train and validation views (no data copied).
    // Must call Shuffle first to ensure random distribution across splits.
    procedure Split(TrainRatio: Single;
                    out TrainProvider, ValProvider: IDataProvider);

    property RowCount: Integer read GetRowCount;
  end;

implementation

{ ============ Helpers ============ }


{ ============ TColumn<T> ============ }

constructor TColumn<T>.Create(const AName: string; AColType: TColumnType);
begin
  inherited Create;
  FName    := AName;
  FColType := AColType;
  FCount   := 0;
  FAllocated := 0;
end;

destructor TColumn<T>.Destroy;
begin
  Clear;
  inherited;
end;

procedure TColumn<T>.Clear;
begin
  SetLength(FData, 0);
  SetLength(FNullMask, 0);
  FCount := 0;
  FAllocated := 0;
end;

procedure TColumn<T>.EnsureCapacity(ACapacity: Integer);
var
  NewCap, MaskWords: Integer;
begin
  if ACapacity <= FAllocated then Exit;
  
  NewCap := FAllocated;
  if NewCap = 0 then NewCap := 16;
  while NewCap < ACapacity do
    NewCap := NewCap * 2;
    
  SetLength(FData, NewCap);
  MaskWords := (NewCap + 63) div 64;
  SetLength(FNullMask, MaskWords);
  FAllocated := NewCap;
end;


function TColumn<T>.IsNull(Index: Integer): Boolean;
begin
  Result := (FNullMask[Index div 64] and (UInt64(1) shl (Index mod 64))) <> 0;
end;

procedure TColumn<T>.SetNull(Index: Integer; Value: Boolean);
var
  W, B: Integer;
begin
  W := Index div 64;
  B := Index mod 64;
  if Value then
    FNullMask[W] := FNullMask[W] or  (UInt64(1) shl B)
  else
    FNullMask[W] := FNullMask[W] and not (UInt64(1) shl B);
end;

function TColumn<T>.GetName: string;
begin
  Result := FName;
end;

function TColumn<T>.GetColumnType: TColumnType;
begin
  Result := FColType;
end;

function TColumn<T>.GetCount: Integer;
begin
  Result := FCount;
end;

function TColumn<T>.GetData(Index: Integer): T;
begin
  if (Index < 0) or (Index >= FCount) then
    raise EArgumentOutOfRangeException.CreateFmt('Column "%s": index %d out of bounds (%d rows).', [FName, Index, FCount]);
  Result := FData[Index];
end;

procedure TColumn<T>.SetData(Index: Integer; const Value: T);
begin
  if (Index < 0) or (Index >= FCount) then
    raise EArgumentOutOfRangeException.CreateFmt('Column "%s": index %d out of bounds (%d rows).', [FName, Index, FCount]);
  FData[Index] := Value;
  SetNull(Index, False);
end;

procedure TColumn<T>.Add(const Value: T);
begin
  EnsureCapacity(FCount + 1);
  FData[FCount] := Value;
  SetNull(FCount, False);
  Inc(FCount);
end;

procedure TColumn<T>.AddNull;
begin
  EnsureCapacity(FCount + 1);
  SetNull(FCount, True);
  Inc(FCount);
end;

function TColumn<T>.Mean: Double;
var
  I: Integer;
  M, Delta, X: Double;
  ValidCount: Integer;
begin
  Result := 0.0;
  M := 0.0;
  ValidCount := 0;
  for I := 0 to FCount - 1 do
  begin
    if IsNull(I) then Continue;
    // Read value as Double regardless of T; only makes sense for numeric types
    X := 0;
    case FColType of
      ctFloat16: X := PWord(@FData[I])^; // raw -- caller should use typed col
      ctFloat32: X := PSingle(@FData[I])^;
      ctFloat64: X := PDouble(@FData[I])^;
			ctInt32:   X := PInteger(@FData[I])^;
    else
      Continue; // String/Bool stats not supported
    end;
    Inc(ValidCount);
    // Welford's online update
    Delta := X - M;
    M := M + Delta / ValidCount;
  end;
  Result := M;
end;

function TColumn<T>.StdDev: Double;
var
  I: Integer;
  M, M2, Delta, Delta2, X: Double;
  ValidCount: Integer;
begin
  Result := 0.0;
  M  := 0.0;
  M2 := 0.0;
  ValidCount := 0;
  for I := 0 to FCount - 1 do
  begin
    if IsNull(I) then Continue;
    X := 0;
    case FColType of
      ctFloat16: X := PWord(@FData[I])^;
      ctFloat32: X := PSingle(@FData[I])^;
      ctFloat64: X := PDouble(@FData[I])^;
			ctInt32:   X := PInteger(@FData[I])^;
    else
      Continue;
    end;
    Inc(ValidCount);
    // Welford's two-pass online variance
    Delta  := X - M;
    M      := M + Delta / ValidCount;
    Delta2 := X - M;
    M2     := M2 + Delta * Delta2;
  end;
  if ValidCount > 1 then
    Result := Sqrt(M2 / ValidCount) // Population stddev
  else
    Result := 0.0;
end;

function TColumn<T>.Min: Double;
var
  I: Integer;
  X: Double;
  ValidCount: Integer;
begin
  Result := 0.0;
  ValidCount := 0;
  for I := 0 to FCount - 1 do
  begin
    if IsNull(I) then Continue;
    X := 0;
    case FColType of
      ctFloat16: X := PWord(@FData[I])^;
      ctFloat32: X := PSingle(@FData[I])^;
      ctFloat64: X := PDouble(@FData[I])^;
      ctInt32:   X := PInteger(@FData[I])^;
    else
      Continue;
    end;
    if (ValidCount = 0) or (X < Result) then
      Result := X;
    Inc(ValidCount);
  end;
end;

function TColumn<T>.Max: Double;
var
  I: Integer;
  X: Double;
  ValidCount: Integer;
begin
  Result := 0.0;
  ValidCount := 0;
  for I := 0 to FCount - 1 do
  begin
    if IsNull(I) then Continue;
    X := 0;
    case FColType of
      ctFloat16: X := PWord(@FData[I])^;
      ctFloat32: X := PSingle(@FData[I])^;
      ctFloat64: X := PDouble(@FData[I])^;
      ctInt32:   X := PInteger(@FData[I])^;
    else
      Continue;
    end;
    if (ValidCount = 0) or (X > Result) then
      Result := X;
    Inc(ValidCount);
  end;
end;

function TColumn<T>.ToDoubleMatrix: TDoubleMatrix;
var
  I: Integer;
  PDst: PDouble;
begin
  // Returns a Width=1, Height=FCount matrix (column vector)
  Result := TDoubleMatrix.Create(1, FCount);
  PDst := Result.StartElement;
  for I := 0 to FCount - 1 do
  begin
    if IsNull(I) then
      PDst^ := 0.0  // Nulls become 0.0 in the matrix
    else
      case FColType of
        ctFloat16: PDst^ := PWord(@FData[I])^;
        ctFloat32: PDst^ := PSingle(@FData[I])^;
        ctFloat64: PDst^ := PDouble(@FData[I])^;
				ctInt32:   PDst^ := PInteger(@FData[I])^;
        ctBool:    PDst^ := Integer(PBoolean(@FData[I])^);
      else
        PDst^ := 0.0;
      end;
    Inc(PDst);
  end;
end;

function TColumn<T>.ToDeviceMatrix: TDeviceMatrix;
var
  FloatBuf: TArray<Single>;
  I: Integer;
  ByteSize: SIZE_T;
begin
  Result := TDeviceMatrix.Empty;
  if FCount = 0 then Exit;

  if not TCUDAContext.IsCUDAAvailable then
    raise Exception.Create('TColumn.ToDeviceMatrix: CUDA not available.');

  // Build a contiguous FP32 buffer (converting from source type if needed)
  SetLength(FloatBuf, FCount);
  for I := 0 to FCount - 1 do
  begin
    if IsNull(I) then
      FloatBuf[I] := 0.0
    else
      case FColType of
        ctFloat16: FloatBuf[I] := PWord(@FData[I])^;
        ctFloat32: FloatBuf[I] := PSingle(@FData[I])^;
        ctFloat64: FloatBuf[I] := PDouble(@FData[I])^; // Narrows Double->Single
				ctInt32:   FloatBuf[I] := PInteger(@FData[I])^;
        ctBool:    FloatBuf[I] := Integer(PBoolean(@FData[I])^);
      else
        FloatBuf[I] := 0.0;
      end;
  end;

  // Upload to GPU as a [1 x FCount] column vector
  ByteSize := SIZE_T(FCount) * SizeOf(Single);
  Result.Width       := 1;
  Result.Height      := FCount;
  Result.ElementSize := SizeOf(Single);
  Result.d_Ptr := TCUDAContext.AllocateDeviceMemory(ByteSize);
  TCUDAContext.CopyHostToDevice(Result.d_Ptr, @FloatBuf[0], ByteSize);
end;

function TColumn<T>.ToFP16Matrix: TFP16Matrix;
var
  I: Integer;
  V: Single;
begin
  // [1 x FCount] FP16 column vector
  Result := TFP16Matrix.Create(1, FCount);
  for I := 0 to FCount - 1 do
  begin
    if IsNull(I) then
      V := 0.0
    else
      case FColType of
        ctFloat16: V := PWord(@FData[I])^;
        ctFloat32: V := PSingle(@FData[I])^;
        ctFloat64: V := PSingle(@FData[I])^;
        ctInt32:   V := PInteger(@FData[I])^;
        ctBool:    V := Integer(PBoolean(@FData[I])^);
      else
        V := 0.0;
      end;
    Result.Items[0, I] := V;
  end;
end;

{ ============ TDataFrame ============ }

constructor TDataFrame.Create;
begin
  FColumns      := TDictionary<string, IBaseColumn>.Create;
  FOrderedNames := TList<string>.Create;
  FRowCount     := 0;
  FIndices      := nil;
end;

destructor TDataFrame.Destroy;
begin
  FOrderedNames.Free;
  FColumns.Free; // Releases all IBaseColumn references
  inherited;
end;

function TDataFrame.Clone: TDataFrame;
var
  ColName: string;
  Pair: TPair<string, IBaseColumn>;
  DataSize: Integer;
  NullMaskSize: Integer;
begin
  Result := TDataFrame.Create;
  try
    // Fast copy all columns using Move() instead of Add() loops
    for Pair in FColumns do
    begin
      ColName := Pair.Key;
      case Pair.Value.ColumnType of
        ctFloat32:
          begin
            var SrcCol := Col<Single>(ColName);
            var DstCol := Result.AddColumn<Single>(ColName, ctFloat32);

            // Fast copy using Move() - ~20x faster than Add() loop
            SetLength(DstCol.FData, SrcCol.Count);
            if SrcCol.Count > 0 then
              Move(SrcCol.FData[0], DstCol.FData[0], SrcCol.Count * SizeOf(Single));

            // Copy null mask
            SetLength(DstCol.FNullMask, Length(SrcCol.FNullMask));
            if Length(SrcCol.FNullMask) > 0 then
              Move(SrcCol.FNullMask[0], DstCol.FNullMask[0], Length(SrcCol.FNullMask) * SizeOf(UInt64));

            DstCol.FCount := SrcCol.Count;
            DstCol.FAllocated := SrcCol.Count;
          end;
        ctFloat64:
          begin
            var SrcCol := Col<Double>(ColName);
            var DstCol := Result.AddColumn<Double>(ColName, ctFloat64);

            SetLength(DstCol.FData, SrcCol.Count);
            if SrcCol.Count > 0 then
              Move(SrcCol.FData[0], DstCol.FData[0], SrcCol.Count * SizeOf(Double));

            SetLength(DstCol.FNullMask, Length(SrcCol.FNullMask));
            if Length(SrcCol.FNullMask) > 0 then
              Move(SrcCol.FNullMask[0], DstCol.FNullMask[0], Length(SrcCol.FNullMask) * SizeOf(UInt64));

            DstCol.FCount := SrcCol.Count;
            DstCol.FAllocated := SrcCol.Count;
          end;
        ctInt32:
          begin
            var SrcCol := Col<Integer>(ColName);
            var DstCol := Result.AddColumn<Integer>(ColName, ctInt32);

            SetLength(DstCol.FData, SrcCol.Count);
            if SrcCol.Count > 0 then
              Move(SrcCol.FData[0], DstCol.FData[0], SrcCol.Count * SizeOf(Integer));

            SetLength(DstCol.FNullMask, Length(SrcCol.FNullMask));
            if Length(SrcCol.FNullMask) > 0 then
              Move(SrcCol.FNullMask[0], DstCol.FNullMask[0], Length(SrcCol.FNullMask) * SizeOf(UInt64));

            DstCol.FCount := SrcCol.Count;
            DstCol.FAllocated := SrcCol.Count;
          end;
        ctString:
          begin
            var SrcCol := Col<string>(ColName);
            var DstCol := Result.AddColumn<string>(ColName, ctString);

            // Strings must be copied individually (reference types)
            DstCol.EnsureCapacity(SrcCol.Count);
            for var I := 0 to SrcCol.Count - 1 do
              DstCol.Add(SrcCol[I]);

            // Copy null mask
            SetLength(DstCol.FNullMask, Length(SrcCol.FNullMask));
            if Length(SrcCol.FNullMask) > 0 then
              Move(SrcCol.FNullMask[0], DstCol.FNullMask[0], Length(SrcCol.FNullMask) * SizeOf(UInt64));
          end;
        ctBool:
          begin
            var SrcCol := Col<Boolean>(ColName);
            var DstCol := Result.AddColumn<Boolean>(ColName, ctBool);

            SetLength(DstCol.FData, SrcCol.Count);
            if SrcCol.Count > 0 then
              Move(SrcCol.FData[0], DstCol.FData[0], SrcCol.Count * SizeOf(Boolean));

            SetLength(DstCol.FNullMask, Length(SrcCol.FNullMask));
            if Length(SrcCol.FNullMask) > 0 then
              Move(SrcCol.FNullMask[0], DstCol.FNullMask[0], Length(SrcCol.FNullMask) * SizeOf(UInt64));

            DstCol.FCount := SrcCol.Count;
            DstCol.FAllocated := SrcCol.Count;
          end;
      end;
    end;

    Result.FRowCount := FRowCount;
    SetLength(Result.FIndices, Length(FIndices));
    Move(FIndices[0], Result.FIndices[0], Length(FIndices) * SizeOf(Integer));
  except
    Result.Free;
    raise;
  end;
end;

function TDataFrame.CloneShallow: TDataFrame;
var
  Pair: TPair<string, IBaseColumn>;
  I: Integer;
begin
  Result := TDataFrame.Create;
  try
    // Share column interfaces (no data copy)
    for Pair in FColumns do
      Result.FColumns.Add(Pair.Key, Pair.Value);

    // Preserve original order
    for I := 0 to FOrderedNames.Count - 1 do
      Result.FOrderedNames.Add(FOrderedNames[I]);

    // Same shape; fresh indices
    Result.FRowCount := FRowCount;
    Result.InitializeIndices;
  except
    Result.Free;
    raise;
  end;
end;

procedure TDataFrame.DropColumn(const Name: string);
var
  Idx: Integer;
begin
  if not HasColumn(Name) then
    raise Exception.CreateFmt('DropColumn: Column "%s" not found.', [Name]);

  FColumns.Remove(Name);
  Idx := FOrderedNames.IndexOf(Name);
  if Idx >= 0 then
    FOrderedNames.Delete(Idx);
end;

procedure TDataFrame.ResetIndices;
begin
  InitializeIndices;
end;

procedure TDataFrame.InitializeIndices;
var
  I: Integer;
begin
  SetLength(FIndices, FRowCount);
  for I := 0 to FRowCount - 1 do
    FIndices[I] := I;
end;

procedure TDataFrame.Shuffle;
var
  I, J, Temp: Integer;
begin
  if FRowCount <= 1 then Exit;
  for I := FRowCount - 1 downto 1 do
  begin
    J := Random(I + 1);
    Temp := FIndices[I];
    FIndices[I] := FIndices[J];
    FIndices[J] := Temp;
  end;
end;

procedure TDataFrame.LabelEncode(const SourceColName, DestColName: string);
var
  Dict: TDictionary<string, Integer>;
  I, CatId, NextId: Integer;
  SrcCol: TColumn<string>;
  DstCol: TColumn<Int32>;
  StrVal: string;
  HasNulls: Boolean;
  W: Integer;
begin
  if not HasColumn(SourceColName) then
    raise Exception.CreateFmt('LabelEncode: Source column "%s" not found.', [SourceColName]);
  if FColumns[SourceColName].ColumnType <> ctString then
    raise Exception.CreateFmt('LabelEncode: Source column "%s" must be ctString.', [SourceColName]);
  if HasColumn(DestColName) then
    raise Exception.CreateFmt('LabelEncode: Dest column "%s" already exists.', [DestColName]);

  Dict := TDictionary<string, Integer>.Create;
  try
    NextId := 0;
    SrcCol := Col<string>(SourceColName);
    DstCol := AddColumn<Int32>(DestColName, ctInt32);
    DstCol.EnsureCapacity(FRowCount);
    DstCol.FCount := FRowCount;

    // Copy null mask once (avoid per-row SetNull overhead). If there are no nulls, keep the dest mask zeroed.
    HasNulls := False;
    for W := 0 to Length(SrcCol.FNullMask) - 1 do
      if SrcCol.FNullMask[W] <> 0 then
      begin
        HasNulls := True;
        Break;
      end;
    if HasNulls then
    begin
      SetLength(DstCol.FNullMask, Length(SrcCol.FNullMask));
      if Length(SrcCol.FNullMask) > 0 then
        Move(SrcCol.FNullMask[0], DstCol.FNullMask[0], Length(SrcCol.FNullMask) * SizeOf(UInt64));
    end;

    // Iterate physically (0..FRowCount-1), not via FIndices (deterministic mapping).
    for I := 0 to FRowCount - 1 do
    begin
      if HasNulls and SrcCol.IsNull(I) then
      begin
        DstCol.FData[I] := 0;
        Continue;
      end;

      StrVal := SrcCol.FData[I];
      if not Dict.TryGetValue(StrVal, CatId) then
      begin
        CatId := NextId;
        Dict.Add(StrVal, CatId);
        Inc(NextId);
      end;
      DstCol.FData[I] := CatId;
    end;
  finally
    Dict.Free;
  end;
end;

procedure TDataFrame.Normalize(const ColName: string);
var
  C: IBaseColumn;
  M, S: Double;
  I, W: Integer;
  C32: TColumn<Single>;
  C64: TColumn<Double>;
  MeanVal, M2, Delta, Delta2, X: Double;
  ValidCount: Integer;
  HasNulls: Boolean;
begin
  if not HasColumn(ColName) then
    raise Exception.CreateFmt('Normalize: Column "%s" not found.', [ColName]);

  C := FColumns[ColName];
  if C.ColumnType = ctFloat32 then
  begin
    C32 := Col<Single>(ColName);
    // Mean+StdDev in one pass (Welford), then normalize in a second pass.
    MeanVal := 0.0;
    M2 := 0.0;
    ValidCount := 0;
    HasNulls := False;
    for W := 0 to Length(C32.FNullMask) - 1 do
      if C32.FNullMask[W] <> 0 then
      begin
        HasNulls := True;
        Break;
      end;

    if HasNulls then
    begin
      for I := 0 to FRowCount - 1 do
      begin
        if C32.IsNull(I) then Continue;
        X := C32.FData[I];
        Inc(ValidCount);
        Delta := X - MeanVal;
        MeanVal := MeanVal + Delta / ValidCount;
        Delta2 := X - MeanVal;
        M2 := M2 + Delta * Delta2;
      end;
    end
    else
    begin
      for I := 0 to FRowCount - 1 do
      begin
        X := C32.FData[I];
        Inc(ValidCount);
        Delta := X - MeanVal;
        MeanVal := MeanVal + Delta / ValidCount;
        Delta2 := X - MeanVal;
        M2 := M2 + Delta * Delta2;
      end;
    end;

    M := MeanVal;
    if ValidCount > 1 then
      S := Sqrt(M2 / ValidCount)
    else
      S := 0.0;
    if S = 0 then S := 1.0;
    if HasNulls then
    begin
      for I := 0 to FRowCount - 1 do
        if not C32.IsNull(I) then
          C32.FData[I] := (C32.FData[I] - M) / S;
    end
    else
    begin
      for I := 0 to FRowCount - 1 do
        C32.FData[I] := (C32.FData[I] - M) / S;
    end;
  end
  else if C.ColumnType = ctFloat64 then
  begin
    C64 := Col<Double>(ColName);
    MeanVal := 0.0;
    M2 := 0.0;
    ValidCount := 0;
    HasNulls := False;
    for W := 0 to Length(C64.FNullMask) - 1 do
      if C64.FNullMask[W] <> 0 then
      begin
        HasNulls := True;
        Break;
      end;

    if HasNulls then
    begin
      for I := 0 to FRowCount - 1 do
      begin
        if C64.IsNull(I) then Continue;
        X := C64.FData[I];
        Inc(ValidCount);
        Delta := X - MeanVal;
        MeanVal := MeanVal + Delta / ValidCount;
        Delta2 := X - MeanVal;
        M2 := M2 + Delta * Delta2;
      end;
    end
    else
    begin
      for I := 0 to FRowCount - 1 do
      begin
        X := C64.FData[I];
        Inc(ValidCount);
        Delta := X - MeanVal;
        MeanVal := MeanVal + Delta / ValidCount;
        Delta2 := X - MeanVal;
        M2 := M2 + Delta * Delta2;
      end;
    end;

    M := MeanVal;
    if ValidCount > 1 then
      S := Sqrt(M2 / ValidCount)
    else
      S := 0.0;
    if S = 0 then S := 1.0;
    if HasNulls then
    begin
      for I := 0 to FRowCount - 1 do
        if not C64.IsNull(I) then
          C64.FData[I] := (C64.FData[I] - M) / S;
    end
    else
    begin
      for I := 0 to FRowCount - 1 do
        C64.FData[I] := (C64.FData[I] - M) / S;
    end;
  end
  else if C.ColumnType = ctInt32 then
  begin
    // To normalize an integer column in-place, we must convert it to a Float column
    // because Z-scores are fractional. We'll replace the integer column with a Float32 column.
    
    // 1. Calculate stats on the original integer column (Welford in one pass)
    var SrcI32 := Col<Int32>(ColName);
    MeanVal := 0.0;
    M2 := 0.0;
    ValidCount := 0;
    HasNulls := False;
    for W := 0 to Length(SrcI32.FNullMask) - 1 do
      if SrcI32.FNullMask[W] <> 0 then
      begin
        HasNulls := True;
        Break;
      end;

    if HasNulls then
    begin
      for I := 0 to FRowCount - 1 do
      begin
        if SrcI32.IsNull(I) then Continue;
        X := SrcI32.FData[I];
        Inc(ValidCount);
        Delta := X - MeanVal;
        MeanVal := MeanVal + Delta / ValidCount;
        Delta2 := X - MeanVal;
        M2 := M2 + Delta * Delta2;
      end;
    end
    else
    begin
      for I := 0 to FRowCount - 1 do
      begin
        X := SrcI32.FData[I];
        Inc(ValidCount);
        Delta := X - MeanVal;
        MeanVal := MeanVal + Delta / ValidCount;
        Delta2 := X - MeanVal;
        M2 := M2 + Delta * Delta2;
      end;
    end;

    M := MeanVal;
    if ValidCount > 1 then
      S := Sqrt(M2 / ValidCount)
    else
      S := 0.0;
    if S = 0 then S := 1.0;
    
    // 2. Create the new normalized Float32 column
    C32 := TColumn<Single>.Create(ColName, ctFloat32);
    C32.EnsureCapacity(FRowCount);
    C32.FCount := FRowCount;

    // Copy null mask once (avoid per-row SetNull overhead)
    if HasNulls then
    begin
      SetLength(C32.FNullMask, Length(SrcI32.FNullMask));
      if Length(SrcI32.FNullMask) > 0 then
        Move(SrcI32.FNullMask[0], C32.FNullMask[0], Length(SrcI32.FNullMask) * SizeOf(UInt64));
    end;
    
    for I := 0 to FRowCount - 1 do
    begin
      if HasNulls and SrcI32.IsNull(I) then
      begin
        C32.FData[I] := 0;
      end
      else
        C32.FData[I] := (SrcI32.FData[I] - M) / S;
    end;
    
    // 3. Swap it into the dictionary (frees the old ctInt32 column automatically)
    FColumns[ColName] := C32;
  end
  else
    raise Exception.CreateFmt('Normalize: Column "%s" must be numeric (ctFloat32/ctFloat64/ctInt32).', [ColName]);
end;

procedure TDataFrame.NormalizeTo(const SourceColName, DestColName: string; Overwrite: Boolean = False);
var
  C: IBaseColumn;
  M, S: Double;
  I, W: Integer;
  Src32: TColumn<Single>;
  Src64: TColumn<Double>;
  SrcI32: TColumn<Int32>;
  Dst32: TColumn<Single>;
  Dst64: TColumn<Double>;
  MeanVal, M2, Delta, Delta2, X: Double;
  ValidCount: Integer;
  HasNulls: Boolean;
begin
  if not HasColumn(SourceColName) then
    raise Exception.CreateFmt('NormalizeTo: Source column "%s" not found.', [SourceColName]);

  if HasColumn(DestColName) then
  begin
    if not Overwrite then
      raise Exception.CreateFmt('NormalizeTo: Dest column "%s" already exists.', [DestColName]);
    DropColumn(DestColName);
  end;

  C := FColumns[SourceColName];
  if C.ColumnType = ctFloat32 then
  begin
    Src32 := Col<Single>(SourceColName);
    MeanVal := 0.0;
    M2 := 0.0;
    ValidCount := 0;
    HasNulls := False;
    for W := 0 to Length(Src32.FNullMask) - 1 do
      if Src32.FNullMask[W] <> 0 then
      begin
        HasNulls := True;
        Break;
      end;

    if HasNulls then
    begin
      for I := 0 to FRowCount - 1 do
      begin
        if Src32.IsNull(I) then Continue;
        X := Src32.FData[I];
        Inc(ValidCount);
        Delta := X - MeanVal;
        MeanVal := MeanVal + Delta / ValidCount;
        Delta2 := X - MeanVal;
        M2 := M2 + Delta * Delta2;
      end;
    end
    else
    begin
      for I := 0 to FRowCount - 1 do
      begin
        X := Src32.FData[I];
        Inc(ValidCount);
        Delta := X - MeanVal;
        MeanVal := MeanVal + Delta / ValidCount;
        Delta2 := X - MeanVal;
        M2 := M2 + Delta * Delta2;
      end;
    end;

    M := MeanVal;
    if ValidCount > 1 then
      S := Sqrt(M2 / ValidCount)
    else
      S := 0.0;
    if S = 0 then S := 1.0;

    Dst32 := AddColumn<Single>(DestColName, ctFloat32);
    Dst32.EnsureCapacity(FRowCount);
    Dst32.FCount := FRowCount;
    if HasNulls then
    begin
      SetLength(Dst32.FNullMask, Length(Src32.FNullMask));
      if Length(Src32.FNullMask) > 0 then
        Move(Src32.FNullMask[0], Dst32.FNullMask[0], Length(Src32.FNullMask) * SizeOf(UInt64));
    end;
    for I := 0 to FRowCount - 1 do
    begin
      if HasNulls and Src32.IsNull(I) then
      begin
        Dst32.FData[I] := 0;
      end
      else
        Dst32.FData[I] := (Src32.FData[I] - M) / S;
    end;
  end
  else if C.ColumnType = ctFloat64 then
  begin
    Src64 := Col<Double>(SourceColName);
    MeanVal := 0.0;
    M2 := 0.0;
    ValidCount := 0;
    HasNulls := False;
    for W := 0 to Length(Src64.FNullMask) - 1 do
      if Src64.FNullMask[W] <> 0 then
      begin
        HasNulls := True;
        Break;
      end;

    if HasNulls then
    begin
      for I := 0 to FRowCount - 1 do
      begin
        if Src64.IsNull(I) then Continue;
        X := Src64.FData[I];
        Inc(ValidCount);
        Delta := X - MeanVal;
        MeanVal := MeanVal + Delta / ValidCount;
        Delta2 := X - MeanVal;
        M2 := M2 + Delta * Delta2;
      end;
    end
    else
    begin
      for I := 0 to FRowCount - 1 do
      begin
        X := Src64.FData[I];
        Inc(ValidCount);
        Delta := X - MeanVal;
        MeanVal := MeanVal + Delta / ValidCount;
        Delta2 := X - MeanVal;
        M2 := M2 + Delta * Delta2;
      end;
    end;

    M := MeanVal;
    if ValidCount > 1 then
      S := Sqrt(M2 / ValidCount)
    else
      S := 0.0;
    if S = 0 then S := 1.0;

    Dst64 := AddColumn<Double>(DestColName, ctFloat64);
    Dst64.EnsureCapacity(FRowCount);
    Dst64.FCount := FRowCount;
    if HasNulls then
    begin
      SetLength(Dst64.FNullMask, Length(Src64.FNullMask));
      if Length(Src64.FNullMask) > 0 then
        Move(Src64.FNullMask[0], Dst64.FNullMask[0], Length(Src64.FNullMask) * SizeOf(UInt64));
    end;
    for I := 0 to FRowCount - 1 do
    begin
      if HasNulls and Src64.IsNull(I) then
      begin
        Dst64.FData[I] := 0;
      end
      else
        Dst64.FData[I] := (Src64.FData[I] - M) / S;
    end;
  end
  else if C.ColumnType = ctInt32 then
  begin
    SrcI32 := Col<Int32>(SourceColName);
    MeanVal := 0.0;
    M2 := 0.0;
    ValidCount := 0;
    HasNulls := False;
    for W := 0 to Length(SrcI32.FNullMask) - 1 do
      if SrcI32.FNullMask[W] <> 0 then
      begin
        HasNulls := True;
        Break;
      end;

    if HasNulls then
    begin
      for I := 0 to FRowCount - 1 do
      begin
        if SrcI32.IsNull(I) then Continue;
        X := SrcI32.FData[I];
        Inc(ValidCount);
        Delta := X - MeanVal;
        MeanVal := MeanVal + Delta / ValidCount;
        Delta2 := X - MeanVal;
        M2 := M2 + Delta * Delta2;
      end;
    end
    else
    begin
      for I := 0 to FRowCount - 1 do
      begin
        X := SrcI32.FData[I];
        Inc(ValidCount);
        Delta := X - MeanVal;
        MeanVal := MeanVal + Delta / ValidCount;
        Delta2 := X - MeanVal;
        M2 := M2 + Delta * Delta2;
      end;
    end;

    M := MeanVal;
    if ValidCount > 1 then
      S := Sqrt(M2 / ValidCount)
    else
      S := 0.0;
    if S = 0 then S := 1.0;

    // Z-score output is fractional; write as Float32.
    Dst32 := AddColumn<Single>(DestColName, ctFloat32);
    Dst32.EnsureCapacity(FRowCount);
    Dst32.FCount := FRowCount;
    if HasNulls then
    begin
      SetLength(Dst32.FNullMask, Length(SrcI32.FNullMask));
      if Length(SrcI32.FNullMask) > 0 then
        Move(SrcI32.FNullMask[0], Dst32.FNullMask[0], Length(SrcI32.FNullMask) * SizeOf(UInt64));
    end;
    for I := 0 to FRowCount - 1 do
    begin
      if HasNulls and SrcI32.IsNull(I) then
      begin
        Dst32.FData[I] := 0;
      end
      else
        Dst32.FData[I] := (SrcI32.FData[I] - M) / S;
    end;
  end
  else
    raise Exception.CreateFmt('NormalizeTo: Source column "%s" must be numeric (ctFloat32/ctFloat64/ctInt32).', [SourceColName]);
end;

function TDataFrame.GetTopN(const FilterCol: string; FilterValue: Single;
                             const SortCol: string; N: Integer;
                             const ResultCols: array of string;
                             Ascending: Boolean = False): TArray<Integer>;
var
  I, J: Integer;
  SortData: TArray<TPair<Double, Integer>>; // Key=Value, Value=Index
  Temp: TPair<Double, Integer>;
  SortColType: TColumnType;
begin
  SetLength(Result, 0);

  if not HasColumn(FilterCol) or not HasColumn(SortCol) then
    Exit;

  SortColType := FColumns[SortCol].ColumnType;
  if not (SortColType in [ctInt32, ctFloat32, ctFloat64]) then
    Exit;

  // Collect rows that pass the filter
  SetLength(SortData, FRowCount);
  J := 0;
  for I := 0 to FRowCount - 1 do
  begin
    var PassesFilter := False;
    case FColumns[FilterCol].ColumnType of
      ctInt32: PassesFilter := Col<Int32>(FilterCol).FData[I] > FilterValue;
      ctFloat32: PassesFilter := Col<Single>(FilterCol).FData[I] > FilterValue;
      ctFloat64: PassesFilter := Col<Double>(FilterCol).FData[I] > FilterValue;
    end;

    if PassesFilter then
    begin
      case SortColType of
        ctInt32: SortData[J].Key := Col<Int32>(SortCol).FData[I];
        ctFloat32: SortData[J].Key := Col<Single>(SortCol).FData[I];
        ctFloat64: SortData[J].Key := Col<Double>(SortCol).FData[I];
      end;
      SortData[J].Value := I;
      Inc(J);
    end;
  end;
  SetLength(SortData, J);

  // Find Top N using a simple selection sort approach for the top N slots
  var Limit := Min(N, Length(SortData));
  for I := 0 to Limit - 1 do
  begin
    var BestIdx := I;
    for J := I + 1 to High(SortData) do
    begin
      if (Ascending and (SortData[J].Key < SortData[BestIdx].Key)) or
         (not Ascending and (SortData[J].Key > SortData[BestIdx].Key)) then
      begin
        BestIdx := J;
      end;
    end;
    if BestIdx <> I then
    begin
      Temp := SortData[I];
      SortData[I] := SortData[BestIdx];
      SortData[BestIdx] := Temp;
    end;
  end;

  // Extract top N indices
  SetLength(Result, Limit);
  for I := 0 to Limit - 1 do
    Result[I] := SortData[I].Value;
end;

function TDataFrame.SearchContains(const ColName: string; const SearchTerm: string): TArray<Integer>;
var
  I: Integer;
  LowerSearchTerm: string;
  LowerValue: string;
begin
  SetLength(Result, 0);

  if not HasColumn(ColName) then
    Exit;

  if FColumns[ColName].ColumnType <> ctString then
    Exit;

  LowerSearchTerm := LowerCase(SearchTerm);
  SetLength(Result, FRowCount);

  // Collect matching indices
  I := 0;
  for var Row := 0 to FRowCount - 1 do
  begin
    LowerValue := LowerCase(Col<string>(ColName).FData[Row]);
    if Pos(LowerSearchTerm, LowerValue) > 0 then
    begin
      Result[I] := Row;
      Inc(I);
    end;
  end;

  SetLength(Result, I);
end;

function TDataFrame.GetBatchAsDeviceMatrix(BatchSize, BatchIndex: Integer; const ColNames: array of string): TDeviceMatrix;
var
  NumCols, ActualBatchSize, C, R, Offset, RealIdx: Integer;
  FloatBuf: TArray<Single>;
  ColBase: IBaseColumn;
  ByteSize: SIZE_T;
  PDst: PSingle;
  // Typed array handles resolved once per column (avoids dict lookup inside the row loop)
  SrcF32: TArray<Single>;
  SrcF64: TArray<Double>;
  SrcI32: TArray<Int32>;
begin
  Result := TDeviceMatrix.Empty;
  NumCols := Length(ColNames);
  if NumCols = 0 then Exit;

  Offset := BatchIndex * BatchSize;
  if Offset >= FRowCount then Exit;

  ActualBatchSize := BatchSize;
  if Offset + ActualBatchSize > FRowCount then
    ActualBatchSize := FRowCount - Offset;

  if not TCUDAContext.IsCUDAAvailable then
    raise Exception.Create('GetBatchAsDeviceMatrix: CUDA not available.');

  SetLength(FloatBuf, ActualBatchSize * NumCols);

  for C := 0 to NumCols - 1 do
  begin
    ColBase := FColumns[ColNames[C]];
    PDst := @FloatBuf[C];
    case ColBase.ColumnType of

      ctFloat32:
      begin
        // Resolve TArray<Single> once to avoid dict lookup inside the row loop
        SrcF32 := Col<Single>(ColNames[C]).RawData;
        for R := 0 to ActualBatchSize - 1 do
        begin
          RealIdx := FIndices[Offset + R];
          PDst^ := SrcF32[RealIdx];
          Inc(PDst, NumCols);
        end;
      end;

      ctFloat64:
      begin
        SrcF64 := Col<Double>(ColNames[C]).RawData;
        for R := 0 to ActualBatchSize - 1 do
        begin
          RealIdx := FIndices[Offset + R];
          PDst^ := SrcF64[RealIdx];  // narrows Double -> Single
          Inc(PDst, NumCols);
        end;
      end;

      ctInt32:
      begin
        SrcI32 := Col<Int32>(ColNames[C]).RawData;
        for R := 0 to ActualBatchSize - 1 do
        begin
          RealIdx := FIndices[Offset + R];
          PDst^ := SrcI32[RealIdx];
          Inc(PDst, NumCols);
        end;
      end;

    else
      // Non-numeric column: fill slots with 0.0
      for R := 0 to ActualBatchSize - 1 do
      begin
        PDst^ := 0.0;
        Inc(PDst, NumCols);
      end;
    end;
  end;

  ByteSize := SIZE_T(ActualBatchSize) * SIZE_T(NumCols) * SizeOf(Single);
  Result.Width       := NumCols;
  Result.Height      := ActualBatchSize;
  Result.ElementSize := SizeOf(Single);
  Result.d_Ptr := TCUDAContext.AllocateDeviceMemory(ByteSize);
  TCUDAContext.CopyHostToDevice(Result.d_Ptr, @FloatBuf[0], ByteSize);
end;

function TDataFrame.GetColumnCount: Integer;
begin
  Result := FOrderedNames.Count;
end;

function TDataFrame.GetRowCount: Integer;
begin
  Result := FRowCount;
end;

function TDataFrame.HasColumn(const Name: string): Boolean;
begin
	Result := FColumns.ContainsKey(Name);
end;

function TDataFrame.AddColumn<T>(const Name: string; DataType: TColumnType): TColumn<T>;
var
  ColBase: IBaseColumn;
begin
  if FColumns.ContainsKey(Name) then
    raise Exception.CreateFmt('Column "%s" already exists.', [Name]);
  Result  := TColumn<T>.Create(Name, DataType);
  ColBase := Result;
  FColumns.Add(Name, ColBase);
  FOrderedNames.Add(Name);
end;

function TDataFrame.Col<T>(const Name: string): TColumn<T>;
var
  ColBase: IBaseColumn;
begin
  if not FColumns.TryGetValue(Name, ColBase) then
    raise Exception.CreateFmt('Column "%s" not found.', [Name]);
  Result := ColBase as TColumn<T>;
end;

procedure TDataFrame.Head(N: Integer);
  function PadLeft(const S: string; TotalWidth: Integer): string;
  begin
    if Length(S) >= TotalWidth then
      Result := S
    else
      Result := StringOfChar(' ', TotalWidth - Length(S)) + S;
  end;
var
  I, R: Integer;
  ColBase: IBaseColumn;
  Line: string;
  ColWidths: TArray<Integer>;
  RowStrs: TArray<TArray<string>>;
  ValStr: string;
  RowsToShow: Integer;
begin
  RowsToShow := Min(N, FRowCount);
  if RowsToShow = 0 then Exit;

  SetLength(ColWidths, FOrderedNames.Count);
  SetLength(RowStrs, RowsToShow);
  for R := 0 to RowsToShow - 1 do
    SetLength(RowStrs[R], FOrderedNames.Count);

  // 1. Calculate max width per column (start with header length)
  for I := 0 to FOrderedNames.Count - 1 do
    ColWidths[I] := Length(FOrderedNames[I]);

  // 2. Pre-format all values and update max widths
  for I := 0 to FOrderedNames.Count - 1 do
  begin
    ColBase := FColumns[FOrderedNames[I]];
    for R := 0 to RowsToShow - 1 do
    begin
      case ColBase.ColumnType of
        // Print Floats with 2 decimal places to be more concise (like Pandas)
        ctFloat32: ValStr := Format('%.2f', [(Col<Single>(FOrderedNames[I]))[FIndices[R]]]);
        ctFloat64: ValStr := Format('%.2f', [(Col<Double>(FOrderedNames[I]))[FIndices[R]]]);
        ctInt32:   ValStr := IntToStr((Col<Int32>(FOrderedNames[I]))[FIndices[R]]);
        ctString:  ValStr := (Col<string>(FOrderedNames[I]))[FIndices[R]];
        ctBool:    ValStr := BoolToStr((Col<Boolean>(FOrderedNames[I]))[FIndices[R]], True);
      else
        ValStr := '?';
      end;
      RowStrs[R][I] := ValStr;
      if Length(ValStr) > ColWidths[I] then
        ColWidths[I] := Length(ValStr);
    end;
  end;

  // 3. Print Header row
  Line := '    '; // Space for row index representation (up to 999 is 3 chars + space)
  for I := 0 to FOrderedNames.Count - 1 do
  begin
    Line := Line + PadLeft(FOrderedNames[I], ColWidths[I] + 1);
  end;
  Writeln(Line);

  // 4. Print Data rows
  for R := 0 to RowsToShow - 1 do
  begin
    Line := PadLeft(IntToStr(R), 3) + ' '; // Row index
    for I := 0 to FOrderedNames.Count - 1 do
    begin
      Line := Line + PadLeft(RowStrs[R][I], ColWidths[I] + 1);
    end;
    Writeln(Line);
  end;
end;

procedure TDataFrame.Describe;
const
  COL_TYPES: array[TColumnType] of string = ('float16', 'float32', 'float64', 'int32', 'string', 'bool');
var
  I: Integer;
  ColBase: IBaseColumn;
  Name: string;
  MeanStr: string;
begin
  Writeln(Format('%-24s %-10s %-10s %s', ['Column', 'Type', 'Count', 'Mean']));
  Writeln(StringOfChar('-', 60));
  for I := 0 to FOrderedNames.Count - 1 do
  begin
    Name    := FOrderedNames[I];
    ColBase := FColumns[Name];
    case ColBase.ColumnType of
      ctFloat32: MeanStr := Format('%.4f', [(Col<Single>(Name)).Mean]);
      ctFloat64: MeanStr := Format('%.4f', [(Col<Double>(Name)).Mean]);
      ctInt32:   MeanStr := Format('%.1f', [(Col<Int32>(Name)).Mean]);
    else
      MeanStr := 'N/A';
    end;
    Writeln(Format('%-24s %-10s %-10d %s', [Name, COL_TYPES[ColBase.ColumnType], ColBase.Count, MeanStr]));
  end;
end;

procedure TDataFrame.ReportDataQuality;
const
  COL_TYPES: array[TColumnType] of string = ('float16', 'float32', 'float64', 'int32', 'string', 'bool');
var
  I, J, NullCount: Integer;
  ColBase: IBaseColumn;
  Name: string;
  NullPercent: Double;
  NullMaskWord: UInt64;
  IsNull: Boolean;
begin
  Writeln(Format('%-24s %-10s %-12s %-12s', ['Column', 'Type', 'NULL Count', 'NULL %']));
  Writeln(StringOfChar('-', 70));

  for I := 0 to FOrderedNames.Count - 1 do
  begin
    Name := FOrderedNames[I];
    ColBase := FColumns[Name];

    // Count NULL values
    NullCount := 0;
    if ColBase is TColumn<Single> then
    begin
      with Col<Single>(Name) do
        for J := 0 to FRowCount - 1 do
          if IsNull(J) then Inc(NullCount);
    end
    else if ColBase is TColumn<Double> then
    begin
      with Col<Double>(Name) do
        for J := 0 to FRowCount - 1 do
          if IsNull(J) then Inc(NullCount);
    end
    else if ColBase is TColumn<Int32> then
    begin
      with Col<Int32>(Name) do
        for J := 0 to FRowCount - 1 do
          if IsNull(J) then Inc(NullCount);
    end
    else if ColBase is TColumn<string> then
    begin
      with Col<string>(Name) do
        for J := 0 to FRowCount - 1 do
          if IsNull(J) then Inc(NullCount);
    end
    else if ColBase is TColumn<Boolean> then
    begin
      with Col<Boolean>(Name) do
        for J := 0 to FRowCount - 1 do
          if IsNull(J) then Inc(NullCount);
    end;

    if FRowCount > 0 then
      NullPercent := (NullCount * 100.0) / FRowCount
    else
      NullPercent := 0.0;

    Writeln(Format('%-24s %-10s %-12d %.1f%%', [Name, COL_TYPES[ColBase.ColumnType], NullCount, NullPercent]));
  end;
end;


{ ---- Fast CSV Parser using PChar for in-place parsing ---- }
procedure TDataFrame.ParseCSVChunkFast(const LinesBatch: TArray<string>; StartIdx, EndIdx: Integer;
                                       const Separator: Char;
                                       const ColNames: TArray<string>;
                                       const ColTypes: TArray<TColumnType>;
                                       var LocalFloatData: TArray<TArray<Single>>;
                                       var LocalDblData:   TArray<TArray<Double>>;
                                       var LocalIntData:   TArray<TArray<Int32>>;
                                       var LocalStrData:  TArray<TArray<string>>;
                                       var LocalBoolData:  TArray<TArray<Boolean>>;
                                       var LocalNullMasks: TArray<TArray<UInt64>>;
                                       out ChunkRowCount: Integer);
var
  I, ColIdx, MaskWord, MaskBit, ChunkSize: Integer;
  P, PStart, PEnd: PChar;
  LineStr: string;
  ColType: TColumnType;
  FV: Single;
  DV: Double;
  IV: Int32;
  BV: Boolean;
  Len: Integer;
  Neg: Boolean;
  TempVal: Int64;
  Scale: Single;
begin
  ChunkRowCount := 0;
  ChunkSize := (EndIdx - StartIdx) + 1;
  if ChunkSize <= 0 then Exit;

  // Pre-allocate local arrays to the exact chunk size
  for ColIdx := 0 to High(ColNames) do
  begin
    ColType := ColTypes[ColIdx];
    SetLength(LocalNullMasks[ColIdx], (ChunkSize + 63) div 64);
    FillChar(LocalNullMasks[ColIdx][0], Length(LocalNullMasks[ColIdx]) * SizeOf(UInt64), 0);

    case ColType of
      ctFloat32: SetLength(LocalFloatData[ColIdx], ChunkSize);
      ctFloat64: SetLength(LocalDblData[ColIdx],   ChunkSize);
      ctInt32:   SetLength(LocalIntData[ColIdx],   ChunkSize);
      ctString:  SetLength(LocalStrData[ColIdx],   ChunkSize);
      ctBool:    SetLength(LocalBoolData[ColIdx],  ChunkSize);
    end;
  end;

  for I := StartIdx to EndIdx do
  begin
    LineStr := LinesBatch[I];
    if LineStr.IsEmpty then Continue;

    MaskWord := ChunkRowCount div 64;
    MaskBit  := ChunkRowCount mod 64;

    // Fast in-place parsing using PChar (no Split allocations)
    P := PChar(LineStr);
    ColIdx := 0;

    while (ColIdx <= High(ColNames)) and (P^ <> #0) do
    begin
      // Skip leading whitespace
      while (P^ = ' ') or (P^ = #9) do Inc(P);

      PStart := P;
      // Find separator or end of line
      while (P^ <> #0) and (P^ <> Separator) do Inc(P);
      PEnd := P;

      // Skip trailing whitespace
      while (PEnd > PStart) and ((PEnd[-1] = ' ') or (PEnd[-1] = #9)) do Dec(PEnd);

      Len := PEnd - PStart;

      ColType := ColTypes[ColIdx];

      if Len = 0 then
      begin
        // Empty value = null
        LocalNullMasks[ColIdx][MaskWord] := LocalNullMasks[ColIdx][MaskWord] or (UInt64(1) shl MaskBit);
      end
      else
      begin
        case ColType of
          ctFloat32:
            begin
              // Fast float parsing
              FV := 0;
              Neg := False;
              if PStart^ = '-' then
              begin
                Neg := True;
                Inc(PStart);
              end
              else if PStart^ = '+' then
                Inc(PStart);

              // Parse integer part
              while (PStart < PEnd) and (PStart^ >= '0') and (PStart^ <= '9') do
              begin
                FV := FV * 10.0 + (Ord(PStart^) - Ord('0'));
                Inc(PStart);
              end;

              // Parse decimal part
              if PStart < PEnd then
              begin
                if PStart^ = '.' then
                begin
                  Inc(PStart);
                  Scale := 0.1;
                  while (PStart < PEnd) and (PStart^ >= '0') and (PStart^ <= '9') do
                  begin
                    FV := FV + (Ord(PStart^) - Ord('0')) * Scale;
                    Scale := Scale * 0.1;
                    Inc(PStart);
                  end;
                end;
                // Handle exponent
                if (PStart < PEnd) and ((PStart^ = 'e') or (PStart^ = 'E')) then
                begin
                  Inc(PStart);
                  Neg := False;
                  if PStart^ = '-' then
                  begin
                    Neg := True;
                    Inc(PStart);
                  end
                  else if PStart^ = '+' then
                    Inc(PStart);
                  TempVal := 0;
                  while (PStart < PEnd) and (PStart^ >= '0') and (PStart^ <= '9') do
                  begin
                    TempVal := TempVal * 10 + (Ord(PStart^) - Ord('0'));
                    Inc(PStart);
                  end;
                  if Neg then
                    FV := FV / Power(10, TempVal)
                  else
                    FV := FV * Power(10, TempVal);
                end;
              end;

              if PStart = PEnd then
              begin
                if Neg then FV := -FV;
                LocalFloatData[ColIdx][ChunkRowCount] := FV;
              end
              else
                LocalNullMasks[ColIdx][MaskWord] := LocalNullMasks[ColIdx][MaskWord] or (UInt64(1) shl MaskBit);
            end;

          ctFloat64:
            begin
              // Same fast parsing for Double
              DV := 0;
              Neg := False;
              if PStart^ = '-' then
              begin
                Neg := True;
                Inc(PStart);
              end
              else if PStart^ = '+' then
                Inc(PStart);

              while (PStart < PEnd) and (PStart^ >= '0') and (PStart^ <= '9') do
              begin
                DV := DV * 10.0 + (Ord(PStart^) - Ord('0'));
                Inc(PStart);
              end;

              if PStart < PEnd then
              begin
                if PStart^ = '.' then
                begin
                  Inc(PStart);
                  Scale := 0.1;
                  while (PStart < PEnd) and (PStart^ >= '0') and (PStart^ <= '9') do
                  begin
                    DV := DV + (Ord(PStart^) - Ord('0')) * Scale;
                    Scale := Scale * 0.1;
                    Inc(PStart);
                  end;
                end;
                if (PStart < PEnd) and ((PStart^ = 'e') or (PStart^ = 'E')) then
                begin
                  Inc(PStart);
                  Neg := False;
                  if PStart^ = '-' then
                  begin
                    Neg := True;
                    Inc(PStart);
                  end
                  else if PStart^ = '+' then
                    Inc(PStart);
                  TempVal := 0;
                  while (PStart < PEnd) and (PStart^ >= '0') and (PStart^ <= '9') do
                  begin
                    TempVal := TempVal * 10 + (Ord(PStart^) - Ord('0'));
                    Inc(PStart);
                  end;
                  if Neg then
                    DV := DV / Power(10, TempVal)
                  else
                    DV := DV * Power(10, TempVal);
                end;
              end;

              if PStart = PEnd then
              begin
                if Neg then DV := -DV;
                LocalDblData[ColIdx][ChunkRowCount] := DV;
              end
              else
                LocalNullMasks[ColIdx][MaskWord] := LocalNullMasks[ColIdx][MaskWord] or (UInt64(1) shl MaskBit);
            end;

          ctInt32:
            begin
              // Fast integer parsing
              IV := 0;
              Neg := False;
              if PStart^ = '-' then
              begin
                Neg := True;
                Inc(PStart);
              end;

              while (PStart < PEnd) and (PStart^ >= '0') and (PStart^ <= '9') do
              begin
                IV := IV * 10 + (Ord(PStart^) - Ord('0'));
                Inc(PStart);
              end;

              if PStart = PEnd then
              begin
                if Neg then IV := -IV;
                LocalIntData[ColIdx][ChunkRowCount] := IV;
              end
              else
                LocalNullMasks[ColIdx][MaskWord] := LocalNullMasks[ColIdx][MaskWord] or (UInt64(1) shl MaskBit);
            end;

          ctString:
            begin
              SetString(LineStr, PStart, Len);  // Reuse LineStr variable
              LocalStrData[ColIdx][ChunkRowCount] := LineStr;
            end;

          ctBool:
            begin
              // Fast boolean parsing
              if (Len = 1) and (PStart^ = '1') then
                LocalBoolData[ColIdx][ChunkRowCount] := True
              else if (Len = 1) and (PStart^ = '0') then
                LocalBoolData[ColIdx][ChunkRowCount] := False
              else if (Len = 4) and (PStart[0] = 'T') and (PStart[1] = 'r') and
                       (PStart[2] = 'u') and (PStart[3] = 'e') then
                LocalBoolData[ColIdx][ChunkRowCount] := True
              else if (Len = 5) and (PStart[0] = 'F') and (PStart[1] = 'a') and
                       (PStart[2] = 'l') and (PStart[3] = 's') and (PStart[4] = 'e') then
                LocalBoolData[ColIdx][ChunkRowCount] := False
              else
                LocalNullMasks[ColIdx][MaskWord] := LocalNullMasks[ColIdx][MaskWord] or (UInt64(1) shl MaskBit);
            end;
        end;
      end;

      // Move past separator
      if P^ = Separator then Inc(P);
      Inc(ColIdx);
    end;

    // For any missing columns in this row, mark them as null
    while ColIdx <= High(ColNames) do
    begin
      LocalNullMasks[ColIdx][MaskWord] := LocalNullMasks[ColIdx][MaskWord] or (UInt64(1) shl MaskBit);
      Inc(ColIdx);
    end;

    Inc(ChunkRowCount);
  end;
end;

{ ---- LoadFromCSV: Batched Streaming Map-Reduce ---- }
procedure TDataFrame.LoadFromCSV(const FileName: string; Separator: Char; MaxThreads: Integer);
var
  Reader: TStreamReader;
  HeaderStr: string;
  Names: TArray<string>;
  ColTypes: TArray<TColumnType>;
  I, ColIdx, DataIdx, TId, EstimatedCapacity: Integer;
  
  NumProcs, BatchRows, ActualBatchSize: Integer;
  LinesBatch: TArray<string>;
  FileSizeBytes: Int64;
  ParallelDisabled: Boolean;
  SequentialRows: Integer;
  
  // Per-thread private memory (indexed by [ThreadIdx][ColIdx][RowIdx])
  TF: TArray<TArray<TArray<Single>>>;
  TD: TArray<TArray<TArray<Double>>>;
  TI: TArray<TArray<TArray<Int32>>>;
  TS: TArray<TArray<TArray<string>>>;
  TB: TArray<TArray<TArray<Boolean>>>;
  TN: TArray<TArray<TArray<UInt64>>>;
  TR: TArray<Integer>; // row counts per thread

  // Typed column handles for the Reduce phase
  CF: TColumn<Single>;
  CD: TColumn<Double>;
  CI: TColumn<Int32>;
  CS: TColumn<string>;
  CBL: TColumn<Boolean>;

  MaskWord, MaskBit, TargetWord, TargetBit: Integer;
begin
  if not FileExists(FileName) then
    raise Exception.CreateFmt('File not found: %s', [FileName]);

  Reader := TStreamReader.Create(FileName, TEncoding.UTF8, True, 65536);
  try
    if Reader.EndOfStream then Exit;
    FileSizeBytes := Reader.BaseStream.Size;

    // Large CSVs can exceed Win32 virtual memory limits (~2 GB).
    if (SizeOf(Pointer) = 4) and (FileSizeBytes > Int64(350) * 1024 * 1024) then
      raise Exception.CreateFmt(
        'LoadFromCSV: "%s" is %.1f MB. Win32 memory is insufficient for this dataset. Build and run as Win64 or use a smaller subset.',
        [ExtractFileName(FileName), FileSizeBytes / (1024.0 * 1024.0)]);

    HeaderStr := Reader.ReadLine;
    Names := HeaderStr.Split([Separator]);

    for I := 0 to High(Names) do
      Names[I] := Names[I].Trim;

    // === Type Inference: Sample first 100 rows to detect column types ===
    SetLength(ColTypes, Length(Names));
    for I := 0 to High(ColTypes) do
      ColTypes[I] := ctString;  // Default to string

    // Sample up to 100 rows for type detection
    var SampleRows := 0;
    var SampleLine: string;
    var TypeSamples: TArray<TArray<string>>;
    SetLength(TypeSamples, 100);

    while (SampleRows < 100) and (not Reader.EndOfStream) do
    begin
      SampleLine := Reader.ReadLine;
      if SampleLine.IsEmpty then Continue;
      TypeSamples[SampleRows] := SampleLine.Split([Separator]);
      Inc(SampleRows);
    end;

    // Infer types from samples
    for ColIdx := 0 to High(Names) do
    begin
      var HasFloat := False;
      var HasInt := False;
      var HasString := False;

      for var RowIdx := 0 to SampleRows - 1 do
      begin
        if ColIdx >= Length(TypeSamples[RowIdx]) then Continue;
        var Val := TypeSamples[RowIdx][ColIdx].Trim;
        if Val.IsEmpty then Continue;

        // Try to parse as integer
        var IVal: Int32;
        if TryStrToInt(Val, IVal) then
        begin
          HasInt := True;
        end
        else
        begin
          // Try to parse as float
          var FVal: Single;
          var FS: TFormatSettings;
          FS := TFormatSettings.Invariant;
          if TryStrToFloat(Val, FVal, FS) then
            HasFloat := True
          else
            HasString := True;
        end;
      end;

      // Determine column type
      if HasString then
        ColTypes[ColIdx] := ctString
      else if HasFloat then
        ColTypes[ColIdx] := ctFloat64  // Use Float64 for precision
      else if HasInt then
        ColTypes[ColIdx] := ctInt32
      else
        ColTypes[ColIdx] := ctString;  // Empty or unknown = string
    end;

    // Add columns with inferred types
    for I := 0 to High(Names) do
    begin
      if not HasColumn(Names[I]) then
      begin
        case ColTypes[I] of
          ctFloat32: AddColumn<Single>(Names[I], ctFloat32);
          ctFloat64: AddColumn<Double>(Names[I], ctFloat64);
          ctInt32:   AddColumn<Int32>(Names[I], ctInt32);
          ctString:  AddColumn<string>(Names[I], ctString);
          ctBool:    AddColumn<Boolean>(Names[I], ctBool);
        end;
      end;
    end;

    NumProcs  := Max(1, TThread.ProcessorCount);
    if MaxThreads > 0 then
      NumProcs := Min(NumProcs, MaxThreads);
      
    // Batch size of 100,000 lines is usually < 15MB for small CSVs.
    BatchRows := 100000;
    if SizeOf(Pointer) = 4 then
    begin
      // Keep worker-local buffers bounded for 32-bit processes.
      NumProcs := Min(NumProcs, 2);
      BatchRows := 20000;
    end;
    ParallelDisabled := (NumProcs = 1);
    
    SetLength(LinesBatch, BatchRows);
    
    // Allocate per-thread structures
    SetLength(TF, NumProcs);
    SetLength(TD, NumProcs);
    SetLength(TI, NumProcs);
    SetLength(TS, NumProcs);
    SetLength(TB, NumProcs);
    SetLength(TN, NumProcs);
    SetLength(TR, NumProcs);

    for TId := 0 to NumProcs - 1 do
    begin
      SetLength(TF[TId], Length(Names));
      SetLength(TD[TId], Length(Names));
      SetLength(TI[TId], Length(Names));
      SetLength(TS[TId], Length(Names));
      SetLength(TB[TId], Length(Names));
      SetLength(TN[TId], Length(Names));
    end;

    EstimatedCapacity := Integer(Min(Int64(MaxInt), FileSizeBytes div 120));
    if EstimatedCapacity < 1024 then
      EstimatedCapacity := 1024;
    if SizeOf(Pointer) = 4 then
      EstimatedCapacity := Min(EstimatedCapacity, 250000);

    for I := 0 to High(Names) do
    begin
      case ColTypes[I] of
        ctFloat32: Col<Single>(Names[I]).EnsureCapacity(EstimatedCapacity);
        ctFloat64: Col<Double>(Names[I]).EnsureCapacity(EstimatedCapacity);
        ctInt32:   Col<Integer>(Names[I]).EnsureCapacity(EstimatedCapacity);
        ctString:
          if SizeOf(Pointer) = 4 then
            Col<string>(Names[I]).EnsureCapacity(Min(EstimatedCapacity, 65536))
          else
            Col<string>(Names[I]).EnsureCapacity(Min(EstimatedCapacity, 1000000));
        ctBool:    Col<Boolean>(Names[I]).EnsureCapacity(EstimatedCapacity);
      end;
    end;

    FRowCount := 0;

    while not Reader.EndOfStream do
    begin
      ActualBatchSize := 0;
      while (ActualBatchSize < BatchRows) and (not Reader.EndOfStream) do
      begin
        LinesBatch[ActualBatchSize] := Reader.ReadLine;
        Inc(ActualBatchSize);
      end;
      
      if ActualBatchSize = 0 then Break;

      // === MAP PHASE (parallel on the current batch) ===
      if ParallelDisabled then
      begin
        ParseCSVChunkFast(LinesBatch, 0, ActualBatchSize - 1, Separator, Names, ColTypes,
                      TF[0], TD[0], TI[0], TS[0], TB[0], TN[0], SequentialRows);
        TR[0] := SequentialRows;
        for TId := 1 to NumProcs - 1 do
          TR[TId] := 0;
      end
      else
      begin
        try
          TParallel.For(0, NumProcs - 1, procedure(W: Integer)
          var
            StartIdx, EndIdx, ItemsPerThread: Integer;
            LF: TArray<TArray<Single>>;
            LD: TArray<TArray<Double>>;
            LI: TArray<TArray<Int32>>;
            LS: TArray<TArray<string>>;
            LB: TArray<TArray<Boolean>>;
            LN: TArray<TArray<UInt64>>;
            LR: Integer;
          begin
            ItemsPerThread := ActualBatchSize div NumProcs;
            StartIdx := W * ItemsPerThread;
            if W = NumProcs - 1 then
              EndIdx := ActualBatchSize - 1
            else
              EndIdx := StartIdx + ItemsPerThread - 1;

            LF := TF[W]; LD := TD[W]; LI := TI[W];
            LS := TS[W]; LB := TB[W]; LN := TN[W];
            LR := 0;
            
            if StartIdx <= EndIdx then
              ParseCSVChunkFast(LinesBatch, StartIdx, EndIdx, Separator, Names, ColTypes, LF, LD, LI, LS, LB, LN, LR);

            TF[W] := LF; TD[W] := LD; TI[W] := LI;
            TS[W] := LS; TB[W] := LB; TN[W] := LN;
            TR[W] := LR;
          end);
        except
          on EAggregateException do
          begin
            // Worker failures here are usually memory-related on large datasets.
            // Retry current batch sequentially for deterministic behavior.
            ParallelDisabled := True;
            ParseCSVChunkFast(LinesBatch, 0, ActualBatchSize - 1, Separator, Names, ColTypes,
                          TF[0], TD[0], TI[0], TS[0], TB[0], TN[0], SequentialRows);
            TR[0] := SequentialRows;
            for TId := 1 to NumProcs - 1 do
              TR[TId] := 0;
          end;
        end;
      end;

      // Clean the string batch references
      for I := 0 to ActualBatchSize - 1 do
        LinesBatch[I] := '';

      // === REDUCE PHASE (sequential stitching into final arrays) ===
      for ColIdx := 0 to High(Names) do
      begin
        case ColTypes[ColIdx] of
          ctFloat32:
          begin
            CF := Col<Single>(Names[ColIdx]);
            for TId := 0 to NumProcs - 1 do
            begin
              for DataIdx := 0 to TR[TId] - 1 do
              begin
                CF.Add(TF[TId][ColIdx][DataIdx]);
                if (TN[TId][ColIdx][DataIdx div 64] and (UInt64(1) shl (DataIdx mod 64))) <> 0 then
                  CF.SetNull(CF.Count - 1, True);
              end;
            end;
          end;

          ctFloat64:
          begin
            CD := Col<Double>(Names[ColIdx]);
            for TId := 0 to NumProcs - 1 do
            begin
              for DataIdx := 0 to TR[TId] - 1 do
              begin
                CD.Add(TD[TId][ColIdx][DataIdx]);
                if (TN[TId][ColIdx][DataIdx div 64] and (UInt64(1) shl (DataIdx mod 64))) <> 0 then
                  CD.SetNull(CD.Count - 1, True);
              end;
            end;
          end;

          ctInt32:
          begin
            CI := Col<Int32>(Names[ColIdx]);
            for TId := 0 to NumProcs - 1 do
            begin
              for DataIdx := 0 to TR[TId] - 1 do
              begin
                CI.Add(TI[TId][ColIdx][DataIdx]);
                if (TN[TId][ColIdx][DataIdx div 64] and (UInt64(1) shl (DataIdx mod 64))) <> 0 then
                  CI.SetNull(CI.Count - 1, True);
              end;
            end;
          end;

          ctString:
          begin
            CS := Col<string>(Names[ColIdx]);
            for TId := 0 to NumProcs - 1 do
            begin
              for DataIdx := 0 to TR[TId] - 1 do
              begin
                CS.Add(TS[TId][ColIdx][DataIdx]);
                if (TN[TId][ColIdx][DataIdx div 64] and (UInt64(1) shl (DataIdx mod 64))) <> 0 then
                  CS.SetNull(CS.Count - 1, True);
              end;
            end;
          end;

          ctBool:
          begin
            CBL := Col<Boolean>(Names[ColIdx]);
            for TId := 0 to NumProcs - 1 do
            begin
              for DataIdx := 0 to TR[TId] - 1 do
              begin
                CBL.Add(TB[TId][ColIdx][DataIdx]);
                if (TN[TId][ColIdx][DataIdx div 64] and (UInt64(1) shl (DataIdx mod 64))) <> 0 then
                  CBL.SetNull(CBL.Count - 1, True);
              end;
            end;
          end;
        end; // case
      end; // ColIdx

      // Accumulate FRowCount for this batch
      for TId := 0 to NumProcs - 1 do
        Inc(FRowCount, TR[TId]);
    end; // while

    InitializeIndices;

  finally
    Reader.Free;
  end;
end;

{ ---- LoadFromDataSet: loads from any TDataSet (TFDMemTable, FireDAC, etc.) ---- }
procedure TDataFrame.LoadFromDataSet(DataSet: TDataSet);

  // Maps TFieldType to a TColumnType for auto-registration
  function FieldTypeToColType(FT: TFieldType): TColumnType;
  begin
    case FT of
      ftSmallint, ftInteger, ftWord, ftShortint, ftByte, ftLargeint,
      ftAutoInc: Result := ctInt32;
      ftFloat, ftCurrency, ftBCD, ftExtended,
      ftSingle:  Result := ctFloat32;
      ftBoolean: Result := ctBool;
    else
      Result := ctString; // ftString, ftWideString, ftDate, ftTime, etc.
    end;
  end;

var
  I, Capacity: Integer;
  F: TField;
  ColType: TColumnType;
begin
  if not Assigned(DataSet) then
    raise Exception.Create('LoadFromDataSet: DataSet is nil.');
  if not DataSet.Active then
    raise Exception.Create('LoadFromDataSet: DataSet must be open before loading.');

  // Auto-register columns that are not yet declared, mapping TFieldType -> TColumnType
  for I := 0 to DataSet.FieldCount - 1 do
  begin
    F := DataSet.Fields[I];
    if not HasColumn(F.FieldName) then
    begin
      ColType := FieldTypeToColType(F.DataType);
      case ColType of
        ctFloat32: AddColumn<Single>(F.FieldName, ctFloat32);
        ctInt32:   AddColumn<Integer>(F.FieldName, ctInt32);
        ctBool:    AddColumn<Boolean>(F.FieldName, ctBool);
      else
        AddColumn<string>(F.FieldName, ctString);
      end;
    end;
  end;

  // Pre-allocate to avoid repeated doubling during the pump loop.
  // RecordCount may trigger a full dataset scan on forward-only cursors (cost paid once).
  Capacity := DataSet.RecordCount;
  if Capacity > 0 then
    for I := 0 to DataSet.FieldCount - 1 do
    begin
      F := DataSet.Fields[I];
      if not HasColumn(F.FieldName) then Continue;
      case FColumns[F.FieldName].ColumnType of
        ctFloat32: Col<Single>(F.FieldName).EnsureCapacity(Capacity);
        ctFloat64: Col<Double>(F.FieldName).EnsureCapacity(Capacity);
        ctInt32:   Col<Integer>(F.FieldName).EnsureCapacity(Capacity);
        ctBool:    Col<Boolean>(F.FieldName).EnsureCapacity(Capacity);
      else
        Col<string>(F.FieldName).EnsureCapacity(Capacity);
      end;
    end;

  // Pump all rows
  DataSet.DisableControls;
  try
    DataSet.First;
    while not DataSet.Eof do
    begin
      for I := 0 to DataSet.FieldCount - 1 do
      begin
        F := DataSet.Fields[I];
        if not HasColumn(F.FieldName) then Continue;
        if F.IsNull then
        begin
          // Append a null entry to whichever typed column holds this field
          case FColumns[F.FieldName].ColumnType of
            ctFloat32: Col<Single>(F.FieldName).AddNull;
            ctInt32:   Col<Integer>(F.FieldName).AddNull;
            ctBool:    Col<Boolean>(F.FieldName).AddNull;
          else
            Col<string>(F.FieldName).AddNull;
          end;
        end
        else
        begin
          case FColumns[F.FieldName].ColumnType of
            ctFloat32: Col<Single>(F.FieldName).Add(F.AsSingle);
            ctFloat64: Col<Double>(F.FieldName).Add(F.AsFloat);
            ctInt32:   Col<Integer>(F.FieldName).Add(F.AsInteger);
            ctBool:    Col<Boolean>(F.FieldName).Add(F.AsBoolean);
          else
            Col<string>(F.FieldName).Add(F.AsString);
          end;
        end;
      end;
      Inc(FRowCount);
      DataSet.Next;
    end;
    InitializeIndices;
  finally
    DataSet.EnableControls;
  end;
end;

{ ---- ExtractToDoubleMatrix: stacks multiple columns into one CPU matrix ---- }
function TDataFrame.ExtractToDoubleMatrix(const ColNames: array of string): TDoubleMatrix;
var
  NumCols, NumRows, C, R: Integer;
  ColBase: IBaseColumn;
  ColMat: TDoubleMatrix;
begin
  NumCols := Length(ColNames);
  NumRows := FRowCount;
  if (NumCols = 0) or (NumRows = 0) then
    Exit(TDoubleMatrix.Create(0, 0));

  // Layout: Width = NumCols, Height = NumRows
  Result := TDoubleMatrix.Create(NumCols, NumRows);

  for C := 0 to NumCols - 1 do
  begin
    ColBase := FColumns[ColNames[C]];
    ColMat  := nil;
    try
      // Each column converts itself to a [1 x RowCount] TDoubleMatrix
      case ColBase.ColumnType of
        ctFloat32: ColMat := Col<Single>(ColNames[C]).ToDoubleMatrix;
        ctFloat64: ColMat := Col<Double>(ColNames[C]).ToDoubleMatrix;
        ctInt32:   ColMat := Col<Int32>(ColNames[C]).ToDoubleMatrix;
      else
        Continue; // Skip string / bool columns
      end;

      // Copy column vector into column C of the result matrix
      for R := 0 to NumRows - 1 do
        Result[C, R] := ColMat[0, R];
    finally
      ColMat.Free;
    end;
  end;
end;

{ ---- ExtractToDeviceMatrix: stacks columns and uploads to GPU ---- }
function TDataFrame.ExtractToDeviceMatrix(const ColNames: array of string): TDeviceMatrix;
var
  NumCols, NumRows, C, R: Integer;
  FloatBuf: TArray<Single>;
  ColBase: IBaseColumn;
  ByteSize: SIZE_T;

  // Raw data pointers (resolved once per column to avoid per-element dict lookups)
  PSrc32:  PSingle;
  PSrc64:  PDouble;
  PSrc32i: PInteger;
  PDst:    PSingle;
begin
  Result := TDeviceMatrix.Empty;
  NumCols := Length(ColNames);
  NumRows := FRowCount;

  if (NumCols = 0) or (NumRows = 0) then Exit;
  if not TCUDAContext.IsCUDAAvailable then
    raise Exception.Create('ExtractToDeviceMatrix: CUDA not available.');

  // Build a contiguous row-major buffer [Row0Col0, Row0Col1, ..., Row1Col0, ...]
  SetLength(FloatBuf, NumRows * NumCols);

  for C := 0 to NumCols - 1 do
  begin
    // Resolve typed column ONCE per column -- no dictionary lookup inside the row loop
    ColBase := FColumns[ColNames[C]];
    case ColBase.ColumnType of

      ctFloat32:
      begin
        PDst := @FloatBuf[C];
        for R := 0 to NumRows - 1 do
        begin
          PDst^ := Col<Single>(ColNames[C]).FData[FIndices[R]];
          Inc(PDst, NumCols);
        end;
      end;

      ctFloat64:
      begin
        PDst := @FloatBuf[C];
        for R := 0 to NumRows - 1 do
        begin
          PDst^ := Col<Double>(ColNames[C]).FData[FIndices[R]];  // narrows Double -> Single
          Inc(PDst, NumCols);
        end;
      end;

      ctInt32:
      begin
        PDst := @FloatBuf[C];
        for R := 0 to NumRows - 1 do
        begin
          PDst^ := Col<Integer>(ColNames[C]).FData[FIndices[R]];
          Inc(PDst, NumCols);
        end;
      end;

    else
      // Non-numeric column: fill column slot with 0.0
      PDst := @FloatBuf[C];
      for R := 0 to NumRows - 1 do
      begin
        PDst^ := 0.0;
        Inc(PDst, NumCols);
      end;
    end;
  end;

  // Single cuMemcpyHtoD for the whole stacked matrix
  ByteSize := SIZE_T(NumRows) * SIZE_T(NumCols) * SizeOf(Single);
  Result.Width       := NumCols;
  Result.Height      := NumRows;
  Result.ElementSize := SizeOf(Single);
  Result.d_Ptr := TCUDAContext.AllocateDeviceMemory(ByteSize);
  TCUDAContext.CopyHostToDevice(Result.d_Ptr, @FloatBuf[0], ByteSize);
end;

{ ============ TTensorBatch ============ }

procedure TTensorBatch.Free;
begin
  // Release both GPU buffers if they hold valid device pointers
  if not Features.IsEmpty then
    Features.Clear;
  if not Targets.IsEmpty then
    Targets.Clear;
  IsEmpty := True;
end;

{ ============ TDataFrameProvider ============ }

constructor TDataFrameProvider.Create(ADataFrame: TDataFrame);
begin
  inherited Create;
  if not Assigned(ADataFrame) then
    raise Exception.Create('TDataFrameProvider: ADataFrame must not be nil.');
  FDataFrame := ADataFrame;
end;

procedure TDataFrameProvider.Shuffle;
begin
  FDataFrame.Shuffle;
end;

{ ============ TDataFrame.ExtractBatchByIndices ============ }

// Generic batch extractor that works from an external index array.
// This is the low-level primitive that enables view-based splits:
// ViewIndices[BatchStart .. BatchStart+BatchCount-1] are resolved to
// physical row positions in the columnar storage, then packed into a
// contiguous FP32 interleaved buffer and uploaded to the GPU in one call.
function TDataFrame.ExtractBatchByIndices(const ViewIndices: TArray<Integer>;
                                          BatchStart, BatchCount: Integer;
                                          const ColNames: array of string): TDeviceMatrix;
var
  NumCols, C, R, RealIdx: Integer;
  FloatBuf: TArray<Single>;
  ColBase: IBaseColumn;
  PDst: PSingle;
  ByteSize: SIZE_T;
  SrcF32: TArray<Single>;
  SrcF64: TArray<Double>;
  SrcI32: TArray<Int32>;
begin
  Result := TDeviceMatrix.Empty;
  NumCols := Length(ColNames);
  if (NumCols = 0) or (BatchCount <= 0) or (Length(ViewIndices) = 0) then Exit;

  if not TCUDAContext.IsCUDAAvailable then
    raise Exception.Create('ExtractBatchByIndices: CUDA not available.');

  // Guard: clamp to the available index range
  if BatchStart + BatchCount > Length(ViewIndices) then
    BatchCount := Length(ViewIndices) - BatchStart;
  if BatchCount <= 0 then Exit;

  // Interleaved layout: row-major [BatchCount x NumCols] for GPU
  SetLength(FloatBuf, BatchCount * NumCols);

  for C := 0 to NumCols - 1 do
  begin
    ColBase := FColumns[ColNames[C]];
    PDst := @FloatBuf[C]; // start of column C in the interleaved row
    case ColBase.ColumnType of

      ctFloat32:
      begin
        SrcF32 := Col<Single>(ColNames[C]).RawData;
        for R := 0 to BatchCount - 1 do
        begin
          RealIdx := ViewIndices[BatchStart + R];
          PDst^ := SrcF32[RealIdx];
          Inc(PDst, NumCols);
        end;
      end;

      ctFloat64:
      begin
        SrcF64 := Col<Double>(ColNames[C]).RawData;
        for R := 0 to BatchCount - 1 do
        begin
          RealIdx := ViewIndices[BatchStart + R];
          PDst^ := SrcF64[RealIdx]; // narrows Double -> Single
          Inc(PDst, NumCols);
        end;
      end;

      ctInt32:
      begin
        SrcI32 := Col<Int32>(ColNames[C]).RawData;
        for R := 0 to BatchCount - 1 do
        begin
          RealIdx := ViewIndices[BatchStart + R];
          PDst^ := SrcI32[RealIdx];
          Inc(PDst, NumCols);
        end;
      end;

    else
      // Non-numeric: fill with 0.0
      for R := 0 to BatchCount - 1 do
      begin
        PDst^ := 0.0;
        Inc(PDst, NumCols);
      end;
    end;
  end;

  ByteSize := SIZE_T(BatchCount) * SIZE_T(NumCols) * SizeOf(Single);
  Result.Width       := NumCols;
  Result.Height      := BatchCount;
  Result.ElementSize := SizeOf(Single);
  Result.d_Ptr := TCUDAContext.AllocateDeviceMemory(ByteSize);
  TCUDAContext.CopyHostToDevice(Result.d_Ptr, @FloatBuf[0], ByteSize);
end;

{ ============ TDataFrame.SaveToCSV ============ }

procedure TDataFrame.SaveToCSV(const FileName: string;
                               const ColNames: array of string;
                               Separator: Char;
                               WriteHeader: Boolean;
                               const NullValue: string);
var
  Writer: TStreamWriter;
  Names: TArray<string>;
  I, R, PhysRow: Integer;
  ColBase: IBaseColumn;
  CellStr: string;
  SepStr: string;
  Line: TStringBuilder;

  // Wrap a string value in double-quotes if it contains the separator or a double-quote.
  // Internal double-quotes are doubled per RFC 4180.
  function QuoteIfNeeded(const S: string): string;
  begin
    if (Pos(Separator, S) > 0) or (Pos('"', S) > 0) then
      Result := '"' + StringReplace(S, '"', '""', [rfReplaceAll]) + '"'
    else
      Result := S;
  end;

begin
  // Resolve column names: empty array means all columns in declaration order
  if Length(ColNames) = 0 then
    Names := FOrderedNames.ToArray
  else
  begin
    SetLength(Names, Length(ColNames));
    for I := 0 to High(ColNames) do
    begin
      if not HasColumn(ColNames[I]) then
        raise EArgumentException.CreateFmt('SaveToCSV: column "%s" not found.', [ColNames[I]]);
      Names[I] := ColNames[I];
    end;
  end;

  if Length(Names) = 0 then
    Exit;

  // UTF-8 without BOM (same convention used in ExportHFVocabMerges)
  var UTF8NoBOM := TUTF8Encoding.Create(False);
  Writer := TStreamWriter.Create(FileName, False, UTF8NoBOM);
  try
    SepStr := Separator;
    Line   := TStringBuilder.Create;
    try
      // --- Header ---
      if WriteHeader then
      begin
        Line.Clear;
        for I := 0 to High(Names) do
        begin
          if I > 0 then Line.Append(SepStr);
          Line.Append(QuoteIfNeeded(Names[I]));
        end;
        Writer.WriteLine(Line.ToString);
      end;

      // --- Data rows, in FIndices order ---
      for R := 0 to FRowCount - 1 do
      begin
        PhysRow := FIndices[R]; // physical row after Shuffle / Split
        Line.Clear;

        for I := 0 to High(Names) do
        begin
          if I > 0 then Line.Append(SepStr);

          // Read the column type once to dispatch, using the same Col<T> helper
          // used throughout the rest of the DataFrame (e.g. GetBatchAsDeviceMatrix)
          ColBase := FColumns[Names[I]];
          if ColBase.Count = 0 then
          begin
            Line.Append(NullValue);
            Continue;
          end;

          case ColBase.ColumnType of
            ctFloat32:
            begin
              if Col<Single>(Names[I]).IsNull(PhysRow) then
                CellStr := NullValue
              else
                CellStr := FormatFloat('0.########', Col<Single>(Names[I]).FData[PhysRow]);
            end;

            ctFloat64:
            begin
              if Col<Double>(Names[I]).IsNull(PhysRow) then
                CellStr := NullValue
              else
                CellStr := FormatFloat('0.########', Col<Double>(Names[I]).FData[PhysRow]);
            end;

            ctInt32:
            begin
              if Col<Int32>(Names[I]).IsNull(PhysRow) then
                CellStr := NullValue
              else
                CellStr := IntToStr(Col<Int32>(Names[I]).FData[PhysRow]);
            end;

            ctString:
            begin
              if Col<string>(Names[I]).IsNull(PhysRow) then
                CellStr := NullValue
              else
                CellStr := QuoteIfNeeded(Col<string>(Names[I]).FData[PhysRow]);
            end;

            ctBool:
            begin
              if Col<Boolean>(Names[I]).IsNull(PhysRow) then
                CellStr := NullValue
              else if Col<Boolean>(Names[I]).FData[PhysRow] then
                CellStr := 'True'
              else
                CellStr := 'False';
            end;

            ctFloat16:
            begin
              // FP16 is stored as Word (raw half-float bits); convert to Single for display
              if Col<Word>(Names[I]).IsNull(PhysRow) then
                CellStr := NullValue
              else
                CellStr := FormatFloat('0.####', Single(Col<Word>(Names[I]).FData[PhysRow]));
            end;

          else
            CellStr := NullValue;
          end;

          Line.Append(CellStr);
        end;

        Writer.WriteLine(Line.ToString);
      end;

    finally
      Line.Free;
    end;

  finally
    Writer.Free;
    UTF8NoBOM.Free;
  end;
end;

{ ============ TDataFrameProvider -- view constructor ============ }

// Private: builds a provider locked to a specific slice of row indices.
// Used exclusively by Split; caller passes a pre-computed copy of the slice.
constructor TDataFrameProvider.CreateView(ADataFrame: TDataFrame;
                                          const AViewIndices: TArray<Integer>);
begin
  inherited Create;
  FDataFrame   := ADataFrame;
  FViewIndices := AViewIndices; // ownership of the slice copy
end;

{ ============ TDataFrameProvider -- updated GetRowCount / GetBatchCount ============ }

function TDataFrameProvider.GetRowCount: Integer;
begin
  // View mode: report only the size of our index slice
  if Length(FViewIndices) > 0 then
    Result := Length(FViewIndices)
  else
    Result := FDataFrame.RowCount;
end;

function TDataFrameProvider.GetBatchCount(BatchSize: Integer): Integer;
begin
  if (BatchSize <= 0) or (GetRowCount = 0) then
    Result := 0
  else
    Result := (GetRowCount + BatchSize - 1) div BatchSize;
end;

{ ============ TDataFrameProvider -- updated GetBatch ============ }

// GetBatch dispatches to ExtractBatchByIndices when a view is active,
// and falls back to the original GetBatchAsDeviceMatrix for the full-dataset case.
function TDataFrameProvider.GetBatch(BatchIndex, BatchSize: Integer;
                                     const FeatureCols: array of string;
                                     const TargetCols:  array of string): TTensorBatch;
var
  BatchStart: Integer;
begin
  Result.IsEmpty   := True;
  Result.BatchSize := 0;

  if not TCUDAContext.IsCUDAAvailable then
    raise Exception.Create('TDataFrameProvider.GetBatch: CUDA not available.');

  if (Length(FeatureCols) = 0) or (GetRowCount = 0) then
    Exit;

  if Length(FViewIndices) > 0 then
  begin
    // View mode: use the external index slice
    BatchStart := BatchIndex * BatchSize;
    Result.Features := FDataFrame.ExtractBatchByIndices(
                         FViewIndices, BatchStart, BatchSize, FeatureCols);

    if Length(TargetCols) > 0 then
      Result.Targets := FDataFrame.ExtractBatchByIndices(
                          FViewIndices, BatchStart, BatchSize, TargetCols)
    else
      Result.Targets := TDeviceMatrix.Empty;
  end
  else
  begin
    // Full-dataset mode: use the DataFrame's own virtual FIndices
    Result.Features := FDataFrame.GetBatchAsDeviceMatrix(BatchSize, BatchIndex, FeatureCols);

    if Length(TargetCols) > 0 then
      Result.Targets := FDataFrame.GetBatchAsDeviceMatrix(BatchSize, BatchIndex, TargetCols)
    else
      Result.Targets := TDeviceMatrix.Empty;
  end;

  Result.BatchSize := Result.Features.Height;
  Result.IsEmpty   := (Result.BatchSize = 0);
end;

{ ============ TDataFrameProvider.Split ============ }

// Partitions the current view (or the full dataset) into train / val providers.
// No rows are copied -- each provider gets a slice of the physical index array.
// TrainRatio must be in (0, 1). Call Shuffle before Split for random partitioning.
procedure TDataFrameProvider.Split(TrainRatio: Single;
                                   out TrainProvider, ValProvider: IDataProvider);
var
  N, TrainCount: Integer;
  Source: TArray<Integer>;
  TrainIdx, ValIdx: TArray<Integer>;
  I: Integer;
begin
  if (TrainRatio <= 0.0) or (TrainRatio >= 1.0) then
    raise Exception.CreateFmt('TDataFrameProvider.Split: TrainRatio must be in (0,1), got %g.', [TrainRatio]);

  // Determine the source index array for this provider
  if Length(FViewIndices) > 0 then
    Source := FViewIndices           // already a view: split our slice
  else
  begin
    // Full dataset: snapshot the current shuffled index state into a local array.
    // FDataFrame.Indices is the virtual shuffle map -- copy it to lock the split
    // to whatever order was randomised by the last Shuffle call.
    Source := Copy(FDataFrame.Indices, 0, Length(FDataFrame.Indices));
  end;

  N := Length(Source);
  TrainCount := Round(N * TrainRatio);
  if TrainCount < 1 then TrainCount := 1;
  if TrainCount >= N then TrainCount := N - 1;

  // Slice: first TrainCount rows -> train, remainder -> val (no copy of data)
  SetLength(TrainIdx, TrainCount);
  SetLength(ValIdx,   N - TrainCount);

  for I := 0 to TrainCount - 1 do
    TrainIdx[I] := Source[I];
  for I := 0 to N - TrainCount - 1 do
    ValIdx[I] := Source[TrainCount + I];

  TrainProvider := TDataFrameProvider.CreateView(FDataFrame, TrainIdx);
  ValProvider   := TDataFrameProvider.CreateView(FDataFrame, ValIdx);
end;

end.
