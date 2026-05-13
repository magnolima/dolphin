{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	A compact matrix type storing elements as 16-bit floating point (FP16).
	Public API exposes values as Single; internal storage uses THalf (Word).

	# PascalGPT.FP16Matrix v0.11.0  API: 2025-12-02

	Shape convention matches MrMath:
	- Width  = number of columns
	- Height = number of rows
	Elements are addressed as [X, Y] with 0-based indices.

	Usage Strategy:

	1. Use TFP16Matrix for Storage (Weights)
	Change all large weight matrices in the model
	(embeddings, feed-forward weights, attention weights) to use TFP16Matrix.

	These are the biggest consumers of RAM. Using FP16 reduces their size by 75%
	compared to Double (8 bytes → 2 bytes).
	This allows you to load much larger models that would otherwise crash
	the application with "Out of Memory".

	2. Use TDoubleMatrix for Computation (Activations)
	When running the model (forward/backward passes), keep active data
	(inputs, outputs, intermediate activations) in TDoubleMatrix.

	TDoubleMatrix (MrMath) is likely optimized with assembly/AVX instructions.
	It will compute A * B much faster than the current software-based FP16
	implementation.

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(rows, cols). Source:	https://github.com/mikerabat/mrmath/wiki
	---------------------------------------------------------------------------


	High-performance numerical utilities for matrix and vector operations.
	Optimized for speed in release builds while maintaining correctness.

	Compiler directives:
		- Range and overflow checks disabled ($R-, $Q-) for maximum FP throughput.
		- Optimizations enabled ($O+).
		- Inlining allowed ($INLINE ON) for small, frequently called functions.
		- Contract/assert checks disabled in release ($C-).

	WARNING: These optimizations assume:
		- Array indices are always in bounds.
		- Integer arithmetic does not overflow in control logic.
		- Inputs to numerical routines are valid (NaN/Inf handling is explicit if needed).

	Always validate inputs at public API boundaries if exposing to external code.
}
{$IFDEF DEBUG}
  // Safety first during development
	{$R+}
	{$Q+}
	{$C+}
	{$O-} // or {$O+} if debugging optimized code
{$ELSE}
	// Maximum performance in release
	{$R-}           // Disable range checking
	{$Q-}           // Disable integer overflow checking
	{$C-}           // Disable contract/assert checks (Delphi 10.4+)
	{$O+}           // Enable compiler optimizations
	{$INLINE ON}    // Allow function inlining
{$ENDIF}
unit PascalGPT.FP16Matrix;

interface

uses
	SysUtils,
	System.Types,
	Math,
	Matrix,
	RandomEng,
  PascalGPT.Types,
	PascalGPT.Helpers;

type
	// 16-bit floating-point storage (IEEE 754 half precision encoded in a Word)
	THalf = Word;

	// TFP16Matrix = class;
	TFP16Matrix = class
	private
		FWidth: Integer;
		FHeight: Integer;
		FData: PWord; // contiguous block: Width * Height elements (each is a THalf)

		function GetItem(X, Y: Integer): Single;
		procedure SetItem(X, Y: Integer; const Value: Single);

		function GetLinearIndex(X, Y: Integer): Integer; inline;
	public
		// -----------------------------------------------------------------------
		// Construction / destruction
		// -----------------------------------------------------------------------
		constructor Create(AWidth, AHeight: Integer);
		destructor Destroy; override;
		class function isAvxSupported: Boolean;
		class function OSEnabledXmmYmm: Boolean;
		class function IsAVX2supported: Boolean;
		class function SupportsAVX512FP16: Boolean;

		// // Optional: helper functions for scalar conversion (no implementation here)
		// function SingleToHalf(const Value: Single): THalf;
		// function HalfToSingle(const H: THalf): Single;

		// Optional: factory from TDoubleMatrix (no implementation here)
		// class function FromDoubleMatrix(const Src: TDoubleMatrix): TFP16Matrix; static;

		// Creates a matrix filled with zeros.
		class function Zeros(AWidth, AHeight: Integer): TFP16Matrix; static;

		// Creates a matrix filled with ones.
		class function Ones(AWidth, AHeight: Integer): TFP16Matrix; static;

		// Creates a matrix filled with a given constant value.
		class function Full(AWidth, AHeight: Integer; const Value: Single): TFP16Matrix; static;

		// -----------------------------------------------------------------------
		// Initialization helpers (for weights, e.g. Xavier/He)
		// -----------------------------------------------------------------------
		// Fills the matrix with uniform random values in [MinValue, MaxValue].
		procedure InitWeights(FanIn, FanOut: Integer; Method: TWeightInitMethod; Seed: Integer = -1);

		// Random generator details can be implemented later.
		procedure InitUniform(const MinValue, MaxValue: Single);

		// Fills the matrix with Gaussian (normal) random values (mean/std).
		procedure InitNormal(const Mean, StdDev: Single);

		// Creates a matrix filled with random values using the specified algorithm.
		class function CreateRand(AWidth, AHeight: Integer; Alg: TRandomAlgorithm; Seed: Integer): TFP16Matrix; static;

		// -----------------------------------------------------------------------
		// Basic properties
		// -----------------------------------------------------------------------
		property Width: Integer read FWidth;
		property Height: Integer read FHeight;

		// 0-based indexing: Items[X, Y] with 0 <= X < Width, 0 <= Y < Height
		// Access is always in Single precision; values are converted to/from FP16.
		property Items[X, Y: Integer]: Single read GetItem write SetItem; default;

		// Returns a raw pointer to the underlying storage (FP16 values as THalf).
		// Use with care; mainly for interop with CUDA or low-level routines.
		function GetDataPtr: PWord;

		// -----------------------------------------------------------------------
		// Basic utilities
		// -----------------------------------------------------------------------
		// Sets all elements to the given Single value (internally converted to FP16).
		procedure Fill(const Value: Single);

		// Creates a deep copy of this matrix (same shape and data).
		function Clone: TFP16Matrix;

		// -----------------------------------------------------------------------
		// Basic statistics
		// -----------------------------------------------------------------------

		// Returns the global mean of all elements, in Single precision.
		// Implementation should accumulate in Double for numerical stability.
		function Mean: Single;

		// Returns the glogal standard deviation, in single precision.
		function StdDev: Single;

		// Mean over rows: returns a row vector [Width x 1] with the mean of each column.
		// (aligns with how LayerNorm/BatchNorm sometimes compute per-feature statistics)
		function MeanAcrossRows: TFP16Matrix;

		// Mean over columns: returns a column vector [1 x Height] with the mean of each row.
		function MeanAcrossCols: TFP16Matrix;
		// -----------------------------------------------------------------------
		// Element-wise operations
		// -----------------------------------------------------------------------

		// In-place addition: Self := Self + B
		procedure AddInPlace(const B: TFP16Matrix);

		// Returns a new matrix C = Self + B (same shape as Self)
		function Add(const B: TFP16Matrix): TFP16Matrix;

		// In-place subtraction: Self := Self - B
		procedure SubInPlace(const B: TFP16Matrix);

		// Returns a new matrix C = Self - B (same shape as Self)
		function Sub(const B: TFP16Matrix): TFP16Matrix;

		// Extracts specific columns to a new TDoubleMatrix (used for Embeddings)
		function SubColMtx(const Indices: TArray<Integer>): TDoubleMatrix;

		// Adds a scaled TDoubleMatrix to this matrix: Self := Self + M * Scale
		procedure AddScaled(const M: TDoubleMatrix; const Scale: Single);

		// Optional scalar versions (very handy for bias / shifting):
		// Self := Self + Value
		procedure AddScalarInPlace(const Value: Single);

		// Self := Self - Value
		procedure SubScalarInPlace(const Value: Single);

		// Returns Max
		function Max: Single;
		// -----------------------------------------------------------------------
		// Matrix multiplication
		//
		// Shape convention (Width x Height):
		// - Self: [W1 x H1]
		// - B:    [W2 x H2]
		//
		// For Mult (Self * B) to be valid:
		// - H1 must equal W2 (inner dimension)
		// - Result shape: [W2 x H1]
		//
		// For MultT1 (Self^T * B):
		// - Self^T: [H1 x W1]
		// - For (Self^T * B) to be valid:
		// W1 must equal W2 (inner dimension after transpose)
		// - Result shape: [W2 x H1].
		// (Align with MrMath's MultT1 behavior.)
		// -----------------------------------------------------------------------

		// Standard matrix product: C = Self * B
		// Returns a newly allocated matrix with the appropriate shape.

		function Mult(const B: TFP16Matrix): TFP16Matrix;

		// Matrix product with transpose of Self: C = Self^T * B
		// Very common in LLMs for linear layers / projections.
		function MultT1(const B: TFP16Matrix): TFP16Matrix;

		// -----------------------------------------------------------------------
		// Matrix multiplication into pre-allocated destination
		// (avoids repeated allocations inside tight loops)
		// -----------------------------------------------------------------------

		// Dest := Self * B   (Dest must have correct dimensions)
		procedure MultInto(const B: TFP16Matrix; Dest: TFP16Matrix);

		// Dest := Self^T * B (Dest must have correct dimensions)
		procedure MultT1Into(const B: TFP16Matrix; Dest: TFP16Matrix);

		// -----------------------------------------------------------------------
		// Interop helpers with TDoubleMatrix (MrMath backend)
		// -----------------------------------------------------------------------

		// Fills this FP16 matrix from a TDoubleMatrix, converting Double -> FP16.
		// Shapes must match (Width/Height).
		procedure FromDoubleMatrix(const Src: TDoubleMatrix);

		// Creates and returns a new TDoubleMatrix with the same shape,
		// converting FP16 -> Double for all elements.
		function ToDoubleMatrix: TDoubleMatrix; overload;
		
		// Copies FP16 data into an existing TDoubleMatrix (in-place conversion).
		// Shapes must match. Preserves Dest's memory address.
		// CRITICAL for Adam optimizer dictionary key consistency.
		procedure ToDoubleMatrixInPlace(var Dest: TDoubleMatrix);

		// -----------------------------------------------------------------------
		// Element-wise multiplication (Hadamard product)
		// -----------------------------------------------------------------------

		// In-place Hadamard product: Self := Self ⊙ B
		procedure MulElemInPlace(const B: TFP16Matrix);

		// Returns a new matrix C = Self ⊙ B
		function MulElem(const B: TFP16Matrix): TFP16Matrix;

		// -----------------------------------------------------------------------
		// Scalar multiplication
		// -----------------------------------------------------------------------

		// In-place scalar multiplication: Self := Self * Value
		procedure MulScalarInPlace(const Value: Single);

		// Returns a new matrix C = Self * Value
		function MulScalar(const Value: Single): TFP16Matrix;
	end;

implementation

uses
	System.Math.Vectors;

// ---------------------------------------------------------------------------
// Helper routines for Half-Precision (FP16) conversion
// ---------------------------------------------------------------------------
// Ref: https://stackoverflow.com/questions/1659440/32-bit-float-to-16-bit-float-conversion
// We use a simple implementation or rely on F16C instructions if available,
// but for pure Pascal compatibility we use bit manipulation.

function SingleToHalf(const Value: Single): THalf;
var
	X: LongWord absolute Value;
	S, E, M: LongWord;
	H_S, H_E, H_M: Word;
begin
	// Extract sign, exponent, mantissa
	S := (X shr 31) and $1;
	E := (X shr 23) and $FF;
	M := X and $7FFFFF;

	H_S := S;

	if E = 255 then // Inf or NaN
	begin
		H_E := 31;
		if M <> 0 then
			H_M := $200 // NaN (keep MSB of mantissa)
		else
			H_M := 0; // Inf
	end
	else if E = 0 then // Zero or Denormal
	begin
		H_E := 0;
		H_M := 0; // Flush denormals to zero for simplicity in this basic impl
	end
	else
	begin
		// Rebias exponent: 127 -> 15
		// NewExp = E - 127 + 15 = E - 112
		if Integer(E) - 112 >= 31 then // Overflow -> Inf
		begin
			H_E := 31;
			H_M := 0;
		end
		else if Integer(E) - 112 <= 0 then // Underflow -> Zero (or denormal)
		begin
			H_E := 0;
			H_M := 0;
		end
		else
		begin
			H_E := (E - 112);
			// Mantissa: 23 bits -> 10 bits
			H_M := M shr 13;
		end;
	end;

	Result := (H_S shl 15) or (H_E shl 10) or H_M;
end;

function HalfToSingle(const H: THalf): Single;
var
	S, E, M: LongWord;
	ResultInt: LongWord;
begin
	S := (H shr 15) and $1;
	E := (H shr 10) and $1F;
	M := H and $3FF;

	if E = 31 then // Inf or NaN
	begin
		ResultInt := (S shl 31) or ($FF shl 23);
		if M <> 0 then
			ResultInt := ResultInt or (M shl 13); // Preserve NaN payload roughly
	end
	else if E = 0 then // Zero or Denormal
	begin
		// Flush denormals to zero
		ResultInt := (S shl 31);
	end
	else
	begin
		// Rebias: 15 -> 127
		// NewExp = E - 15 + 127 = E + 112
		ResultInt := (S shl 31) or ((E + 112) shl 23) or (M shl 13);
	end;

	Move(ResultInt, Result, 4);
end;

{ TFP16Matrix }

constructor TFP16Matrix.Create(AWidth, AHeight: Integer);
begin
	inherited Create;
	FWidth := AWidth;
	FHeight := AHeight;
	GetMem(FData, FWidth * FHeight * SizeOf(THalf));
end;

destructor TFP16Matrix.Destroy;
begin
	if FData <> nil then
		FreeMem(FData);
	inherited;
end;

function TFP16Matrix.GetDataPtr: PWord;
begin
	Result := FData;
end;

function TFP16Matrix.GetLinearIndex(X, Y: Integer): Integer;
begin
	// Row-major or Column-major?
	// MrMath (TDoubleMatrix) usually treats [Col, Row].
	// Standard convention in many Pascal libs is Row-major for storage if [Row, Col],
	// but MrMath is often Column-major (Fortran style) OR Row-major depending on usage.
	//
	// Let's stick to the comment in interface: "Shape convention matches MrMath".
	// MrMath TDoubleMatrix usually stores as 1D array.
	// If we assume standard Row-Major (Y * Width + X):
	Result := Y * FWidth + X;
end;

function TFP16Matrix.GetItem(X, Y: Integer): Single;
var
	Idx: Integer;
	P: PWord;
begin
	if (X < 0) or (X >= FWidth) or (Y < 0) or (Y >= FHeight) then
		raise Exception.CreateFmt('Index out of bounds: %d,%d (Size: %dx%d)', [X, Y, FWidth, FHeight]);
	Idx := GetLinearIndex(X, Y);
	P := FData;
	Inc(P, Idx);
	Result := HalfToSingle(P^);
end;

procedure TFP16Matrix.SetItem(X, Y: Integer; const Value: Single);
var
	Idx: Integer;
	P: PWord;
begin
	if (X < 0) or (X >= FWidth) or (Y < 0) or (Y >= FHeight) then
		raise Exception.CreateFmt('Index out of bounds: %d,%d (Size: %dx%d)', [X, Y, FWidth, FHeight]);
	Idx := GetLinearIndex(X, Y);
	P := FData;
	Inc(P, Idx);
	P^ := SingleToHalf(Value);
end;

// -----------------------------------------------------------------------
// Initialization
// -----------------------------------------------------------------------

class function TFP16Matrix.Zeros(AWidth, AHeight: Integer): TFP16Matrix;
begin
	Result := TFP16Matrix.Create(AWidth, AHeight);
	Result.Fill(0.0);
end;

class function TFP16Matrix.Ones(AWidth, AHeight: Integer): TFP16Matrix;
begin
	Result := TFP16Matrix.Create(AWidth, AHeight);
	Result.Fill(1.0);
end;

class function TFP16Matrix.Full(AWidth, AHeight: Integer; const Value: Single): TFP16Matrix;
begin
	Result := TFP16Matrix.Create(AWidth, AHeight);
	Result.Fill(Value);
end;

procedure TFP16Matrix.Fill(const Value: Single);
var
	I, Count: Integer;
	H: THalf;
	P: PWord;
begin
	Count := FWidth * FHeight;
	H := SingleToHalf(Value);
	P := FData;
	for I := 0 to Count - 1 do
	begin
		P^ := H;
		Inc(P);
	end;
end;

procedure TFP16Matrix.InitWeights(FanIn, FanOut: Integer; Method: TWeightInitMethod; Seed: Integer = -1);
var
  Limit: Single;
  I, Count: Integer;
  P: PWord;
  OldRandSeed: Integer;
begin
  // 1. Calculate the limit based on the method
  case Method of
		wimXavier:
			// Xavier/Glorot Uniform: Good for Tanh/Sigmoid
			Limit := System.Sqrt(6.0 / (FanIn + FanOut));

		wimHe:
			// He/Kaiming Uniform: Good for ReLU, GELU, Swish
			// Depends only on FanIn
			Limit := System.Sqrt(6.0 / FanIn);

		wimTorchEmbedding:
			// Standard for Embeddings: 1 / sqrt(EmbedDim)
			// We treat FanOut as the Embedding Dimension here
			Limit := 1.0 / System.Sqrt(FanOut);
		else
			Limit := System.Sqrt(6.0 / (FanIn + FanOut)); // default Xavier

  end;

  // 2. Prepare Memory Access (Direct pointer for speed)
  Count := FWidth * FHeight;
  P := FData;

  // 3. Handle Seeding (Save/Restore global seed to avoid side effects)
  if Seed <> -1 then
  begin
    OldRandSeed := RandSeed;
    try
      RandSeed := Seed;

      // 4. Fill Matrix (Using SingleToHalf logic you provided)
      for I := 0 to Count - 1 do
      begin
        // Random returns [0, 1). Map to [-Limit, +Limit]
				// Value = -Limit + (Random * 2.0 * Limit)
        var d := SingleToHalf((-Limit) + (System.Random * 2.0 * Limit));
				P^ := d;
        Inc(P);
      end;
    finally
      RandSeed := OldRandSeed;
    end;
  end
  else
  begin
    // No seed specified, use current global state
    for I := 0 to Count - 1 do
    begin
      P^ := SingleToHalf((-Limit) + (System.Random * 2.0 * Limit));
      Inc(P);
    end;
  end;
end;


procedure TFP16Matrix.InitUniform(const MinValue, MaxValue: Single);
var
	I, Count: Integer;
	Range: Single;
	P: PWord;
begin
	Count := FWidth * FHeight;
	Range := MaxValue - MinValue;
	P := FData;
	for I := 0 to Count - 1 do
	begin
		P^ := SingleToHalf(MinValue + Random * Range);
		Inc(P);
	end;
end;

procedure TFP16Matrix.InitNormal(const Mean, StdDev: Single);
var
	I, Count: Integer;
	P: PWord;
	U1, U2, Z: Single;
begin
	Count := FWidth * FHeight;
	P := FData;
	for I := 0 to Count - 1 do
	begin
		// Box-Muller transform
		U1 := Random;
		U2 := Random;
		if U1 < 1E-20 then
			U1 := 1E-20; // Avoid log(0)
		Z := Sqrt(-2.0 * Ln(U1)) * Cos(2.0 * Pi * U2);
		P^ := SingleToHalf(Mean + Z * StdDev);
		Inc(P);
	end;
end;

class function TFP16Matrix.CreateRand(AWidth, AHeight: Integer; Alg: TRandomAlgorithm; Seed: Integer): TFP16Matrix;
var
	Gen: TRandomGenerator;
	I, Count: Integer;
	P: PWord;
begin
	Result := TFP16Matrix.Create(AWidth, AHeight);
	Gen := TRandomGenerator.Create;
	try
		Gen.RandMethod := Alg;
		Gen.Init(Seed);

		Count := AWidth * AHeight;
		P := Result.GetDataPtr;
		for I := 0 to Count - 1 do
		begin
			// Assuming Gen.Random returns a value in [0, 1) or similar.
			// If it returns integer, we might need scaling.
			// Based on Helpers.pas usage: (Gen.Random * 2.0 - 1.0) * Scale
			// It implies Gen.Random returns a float in [0, 1).
			P^ := SingleToHalf(Gen.Random);
			Inc(P);
		end;
	finally
		Gen.Free;
	end;
end;

procedure TFP16Matrix.FromDoubleMatrix(const Src: TDoubleMatrix);
var
  I, Count: Integer;
  PFP16: PWord;
  PSrc: PDouble;
begin
  if (FWidth <> Src.Width) or (FHeight <> Src.Height) then
    raise Exception.Create('Dimension mismatch...');

  Count := FWidth * FHeight;
  PFP16 := FData;
  PSrc := Src.StartElement;

  for I := 0 to Count - 1 do
  begin
    PFP16^ := SingleToHalf(Single(PSrc^)); // truncamento intencional
    Inc(PFP16);
    Inc(PSrc);
  end;
end;

function TFP16Matrix.ToDoubleMatrix: TDoubleMatrix;
var
  I, Count: Integer;
  PFP16: PWord;
  PDest: PDouble;
begin
  Result := TDoubleMatrix.Create(FWidth, FHeight);
  Count := FWidth * FHeight;
  PFP16 := FData;
  PDest := Result.StartElement;

  for I := 0 to Count - 1 do
  begin
    PDest^ := HalfToSingle(PFP16^);
    Inc(PDest);
    Inc(PFP16);
  end;
end;

procedure TFP16Matrix.ToDoubleMatrixInPlace(var Dest: TDoubleMatrix);
var
  I, Count: Integer;
  PFP16: PWord;
  PDest: PDouble;
begin
  // Validate dimensions match
  if (FWidth <> Dest.Width) or (FHeight <> Dest.Height) then
    raise Exception.CreateFmt('ToDoubleMatrixInPlace: Dimension mismatch. Source=%dx%d, Dest=%dx%d',
      [FWidth, FHeight, Dest.Width, Dest.Height]);

  // Copy data in-place (preserves Dest's memory address)
  Count := FWidth * FHeight;
  PFP16 := FData;
  PDest := Dest.StartElement;

  for I := 0 to Count - 1 do
  begin
    PDest^ := HalfToSingle(PFP16^);
    Inc(PDest);
    Inc(PFP16);
  end;
end;

function TFP16Matrix.Clone: TFP16Matrix;
begin
	Result := TFP16Matrix.Create(FWidth, FHeight);
	Move(FData^, Result.FData^, FWidth * FHeight * SizeOf(THalf));
end;

// -----------------------------------------------------------------------
// Statistics
// -----------------------------------------------------------------------

function TFP16Matrix.Max: Single;
var
  I, Count: Integer;
  MaxVal: Single;
  P: PWord;
begin
  Count := FWidth * FHeight;
  if Count = 0 then
    Exit(0.0);

  P := FData;
  // Initialize with the first element to correctly handle negative values
  MaxVal := HalfToSingle(P^);
  Inc(P);

  for I := 1 to Count - 1 do
  begin
    if HalfToSingle(P^) > MaxVal then
      MaxVal := HalfToSingle(P^);
    Inc(P);
  end;

  Result := MaxVal;
end;

function TFP16Matrix.StdDev: Single;
var
  I, Count: Integer;
  Mean, M2, X, Delta: Double;
  P: PWord;
begin
  Count := FWidth * FHeight;
  if Count <= 1 then
    Exit(0.0);

  Mean := 0.0;
  M2 := 0.0;

  P := FData;
  for I := 0 to Count - 1 do
  begin
    X := HalfToSingle(P^);

    // Welford's online algorithm (numerically stable)
    Delta := X - Mean;
    Mean := Mean + (Delta / (I + 1));
    M2 := M2 + Delta * (X - Mean);

    Inc(P);
  end;

  // Population stddev: sqrt(M2 / Count)
  // If you prefer sample stddev: sqrt(M2 / (Count - 1))
  Result := Sqrt(M2 / Count);
end;


function TFP16Matrix.Mean: Single;
var
	I, Count: Integer;
	Sum: Double;
	P: PWord;
begin
	Count := FWidth * FHeight;
	if Count = 0 then
		Exit(0.0);
	Sum := 0;
	P := FData;
	for I := 0 to Count - 1 do
	begin
		Sum := Sum + HalfToSingle(P^);
		Inc(P);
	end;
	Result := Sum / Count;
end;

function TFP16Matrix.MeanAcrossRows: TFP16Matrix;
var
	X, Y: Integer;
	Sum: Double;
begin
	// Result is [Width x 1] (Row vector)
	Result := TFP16Matrix.Create(FWidth, 1);
	for X := 0 to FWidth - 1 do
	begin
		Sum := 0;
		for Y := 0 to FHeight - 1 do
			Sum := Sum + GetItem(X, Y);
		Result.SetItem(X, 0, Sum / FHeight);
	end;
end;

function TFP16Matrix.MeanAcrossCols: TFP16Matrix;
var
	X, Y: Integer;
	Sum: Double;
begin
	// Result is [1 x Height] (Column vector)
	Result := TFP16Matrix.Create(1, FHeight);
	for Y := 0 to FHeight - 1 do
	begin
		Sum := 0;
		for X := 0 to FWidth - 1 do
			Sum := Sum + GetItem(X, Y);
		Result.SetItem(0, Y, Sum / FWidth);
	end;
end;

// -----------------------------------------------------------------------
// Arithmetic
// -----------------------------------------------------------------------

procedure TFP16Matrix.AddInPlace(const B: TFP16Matrix);
var
	I, Count: Integer;
	PA, PB: PWord;
begin
	if (FWidth <> B.Width) or (FHeight <> B.Height) then
		raise Exception.Create('Dimension mismatch in AddInPlace');
	Count := FWidth * FHeight;
	PA := FData;
	PB := B.FData;
	for I := 0 to Count - 1 do
	begin
		PA^ := SingleToHalf(HalfToSingle(PA^) + HalfToSingle(PB^));
		Inc(PA);
		Inc(PB);
	end;
end;

function TFP16Matrix.Add(const B: TFP16Matrix): TFP16Matrix;
begin
	Result := Self.Clone;
	Result.AddInPlace(B);
end;

procedure TFP16Matrix.SubInPlace(const B: TFP16Matrix);
var
	I, Count: Integer;
	PA, PB: PWord;
begin
	if (FWidth <> B.Width) or (FHeight <> B.Height) then
		raise Exception.Create('Dimension mismatch in SubInPlace');
	Count := FWidth * FHeight;
	PA := FData;
	PB := B.FData;
	for I := 0 to Count - 1 do
	begin
		PA^ := SingleToHalf(HalfToSingle(PA^) - HalfToSingle(PB^));
		Inc(PA);
		Inc(PB);
	end;
end;

function TFP16Matrix.Sub(const B: TFP16Matrix): TFP16Matrix;
begin
	Result := Self.Clone;
	Result.SubInPlace(B);
end;

function TFP16Matrix.SubColMtx(const Indices: TArray<Integer>): TDoubleMatrix;
var
  I, Row: Integer;
  ColIdx: Integer;
  Val: Single;
begin
  // Result dimensions: [Length(Indices) x Height]
  // We extract columns from Self (which is Width x Height)
  Result := TDoubleMatrix.Create(Length(Indices), FHeight);

  for I := 0 to High(Indices) do
  begin
    ColIdx := Indices[I];
    if (ColIdx < 0) or (ColIdx >= FWidth) then
      raise Exception.CreateFmt('SubColMtx: Index %d out of bounds (Width=%d)', [ColIdx, FWidth]);

    for Row := 0 to FHeight - 1 do
    begin
      Val := GetItem(ColIdx, Row); // FP16 -> Single
      Result[I, Row] := Val;       // Single -> Double
    end;
  end;
end;

procedure TFP16Matrix.AddScaled(const M: TDoubleMatrix; const Scale: Single);
var
  I, Count: Integer;
  P: PWord;
  PSrc: PDouble;
  Val: Single;
begin
  if (FWidth <> M.Width) or (FHeight <> M.Height) then
    raise Exception.CreateFmt('Dimension mismatch in AddScaled: FP16[%dx%d] vs Double[%dx%d]',
      [FWidth, FHeight, M.Width, M.Height]);

  Count := FWidth * FHeight;
  P := FData;
  PSrc := M.StartElement; // Assumes linear layout match!

  for I := 0 to Count - 1 do
  begin
    // Self = Self + Src * Scale
    Val := HalfToSingle(P^) + Single(PSrc^) * Scale;
    P^ := SingleToHalf(Val);
    Inc(P);
    Inc(PSrc);
  end;
end;

procedure TFP16Matrix.AddScalarInPlace(const Value: Single);
var
	I, Count: Integer;
	P: PWord;
begin
	Count := FWidth * FHeight;
	P := FData;
	for I := 0 to Count - 1 do
	begin
		P^ := SingleToHalf(HalfToSingle(P^) + Value);
		Inc(P);
	end;
end;

procedure TFP16Matrix.SubScalarInPlace(const Value: Single);
begin
	AddScalarInPlace(-Value);
end;

procedure TFP16Matrix.MulScalarInPlace(const Value: Single);
var
	I, Count: Integer;
	P: PWord;
begin
	Count := FWidth * FHeight;
	P := FData;
	for I := 0 to Count - 1 do
	begin
		P^ := SingleToHalf(HalfToSingle(P^) * Value);
		Inc(P);
	end;
end;

function TFP16Matrix.MulScalar(const Value: Single): TFP16Matrix;
begin
	Result := Self.Clone;
	Result.MulScalarInPlace(Value);
end;

procedure TFP16Matrix.MulElemInPlace(const B: TFP16Matrix);
var
	I, Count: Integer;
	PA, PB: PWord;
begin
	if (FWidth <> B.Width) or (FHeight <> B.Height) then
		raise Exception.Create('Dimension mismatch in MulElemInPlace');
	Count := FWidth * FHeight;
	PA := FData;
	PB := B.FData;
	for I := 0 to Count - 1 do
	begin
		PA^ := SingleToHalf(HalfToSingle(PA^) * HalfToSingle(PB^));
		Inc(PA);
		Inc(PB);
	end;
end;

function TFP16Matrix.MulElem(const B: TFP16Matrix): TFP16Matrix;
begin
	Result := Self.Clone;
	Result.MulElemInPlace(B);
end;

// -----------------------------------------------------------------------
// Matrix Multiplication
// -----------------------------------------------------------------------

procedure TFP16Matrix.MultInto(const B: TFP16Matrix; Dest: TFP16Matrix);
var
  A64, B64, C64: TDoubleMatrix;
begin
  A64 := Self.ToDoubleMatrix;
  try
    B64 := B.ToDoubleMatrix;
    try
      C64 := A64.Mult(B64);
      Dest.FromDoubleMatrix(C64);
    finally
			B64.Free;
    end;
  finally
    A64.Free;
  end;
end;

function TFP16Matrix.Mult(const B: TFP16Matrix): TFP16Matrix;
var
  A64, B64, C64: TDoubleMatrix;
begin
  A64 := Self.ToDoubleMatrix;
  try
    B64 := B.ToDoubleMatrix;
    try
      C64 := A64.Mult(B64);
      Result := TFP16Matrix.Create(C64.Width, C64.Height);
			Result.FromDoubleMatrix(C64);
		finally
      B64.Free;
    end;
  finally
    A64.Free;
  end;
end;

procedure TFP16Matrix.MultT1Into(const B: TFP16Matrix; Dest: TFP16Matrix);
var
  A64, B64, C64: TDoubleMatrix;
begin
  A64 := Self.ToDoubleMatrix;
  try
    B64 := B.ToDoubleMatrix;
    try
      C64 := A64.MultT1(B64);
      Dest.FromDoubleMatrix(C64);
    finally
      B64.Free;
    end;
  finally
    A64.Free;
  end;
end;

function TFP16Matrix.MultT1(const B: TFP16Matrix): TFP16Matrix;
var
  A64, B64, C64: TDoubleMatrix;
begin
  A64 := Self.ToDoubleMatrix;
  try
    B64 := B.ToDoubleMatrix;
    try
      C64 := A64.MultT1(B64);
      Result := TFP16Matrix.Create(C64.Width, C64.Height);
      Result.FromDoubleMatrix(C64);
    finally
      B64.Free;
    end;
  finally
    A64.Free;
  end;
end;

class function TFP16Matrix.isAvxSupported: Boolean;
asm
	{$IFDEF CPUX86}
	push ebx
	{$ENDIF}
	{$IFDEF CPUX64}
	mov r10, rbx
	{$ENDIF}
	xor eax, eax
	cpuid
	cmp eax, 1
	jb @not_supported
	mov eax, 1
	cpuid
	and ecx, 018000000h
	cmp ecx, 018000000h
	jne @not_supported
	xor ecx, ecx
	db 0Fh, 01h, 0D0h // XGETBV
	and eax, 110b
	cmp eax, 110b
	jne @not_supported
	mov eax, 1
	jmp @done
@not_supported:
	xor eax, eax
@done:
	{$IFDEF CPUX86}
	pop ebx
	{$ENDIF}
	{$IFDEF CPUX64}
	mov rbx, r10
	{$ENDIF}
end;

(*
	Source - https://stackoverflow.com/a
	Posted by PhiS
	Retrieved 2025-12-02, License - CC BY-SA 3.0
*)

{ before using AVX2:
	if the AVX2 instruction set is supported by checking CPUID.(EAX=07H, ECX=0H):EBX.AVX2[bit 5]=1
	if use of YMM registers is enabled by the OS
}

class function TFP16Matrix.IsAVX2supported: Boolean;
asm
	// Save EBX
	{$IFDEF CPUx86}
	push ebx
	{$ELSE CPUx64}
	mov r10, rbx
	{$ENDIF}
	// Check CPUID.0
	xor eax, eax
	cpuid // modifies EAX,EBX,ECX,EDX
	cmp al, 7 // do we have a CPUID leaf 7 ?
	jge @Leaf7
	xor eax, eax
	jmp @Exit
@Leaf7:
	// Check CPUID.7
	mov eax, 7h
	xor ecx, ecx
	cpuid
	bt ebx, 5 // AVX2: CPUID.(EAX=07H, ECX=0H):EBX.AVX2[bit 5]=1
	setc al
@Exit:
	// Restore EBX
	{$IFDEF CPUx86}
	pop ebx
	{$ELSE CPUx64}
	mov rbx, r10
	{$ENDIF}
end;

(*
	Source - https://stackoverflow.com/a
	Posted by PhiS
	Retrieved 2025-12-02, License - CC BY-SA 3.0
*)

class function TFP16Matrix.OSEnabledXmmYmm: Boolean;
// necessary to check before using AVX, FMA or AES instructions!
asm
	{$IFDEF CPUx86}
	push ebx
	{$ELSE CPUx64}
	mov r10, rbx
	{$ENDIF}
	mov eax,1
	cpuid
	bt ecx, 27  // CPUID.1:ECX.OSXSAVE[bit 27] = 1 (XGETBV enabled for application use; implies XGETBV is an available instruction also)
	jnc @not_supported
	xor ecx,ecx // Specify control register XCR0 = XFEATURE_ENABLED_MASK register
	db 0Fh, 01h, 0D0h // xgetbv //Reads XCR (extended control register) -> EDX:EAX
	{ lgdt eax = db 0Fh, 01h = privileged instruction, so don't go here unless xgetbv is allowed }
	// CHECK XFEATURE_ENABLED_MASK[2:1] = ‘11b’
	and eax, 06h // 06h= 00000000000000000000000000000110b
	cmp eax, 06h// ; check OS has enabled both XMM (bit 1) and YMM (bit 2) state management support
	jne @not_supported
	mov eax,1
	jmp @out
@not_supported:
	xor eax,eax
@out:
	{$IFDEF CPUx86}
	pop ebx
	{$ELSE CPUx64}
	mov rbx, r10
	{$ENDIF}
end;

class function TFP16Matrix.SupportsAVX512FP16: Boolean;
asm
	{$IFDEF CPUX64}
	push rbx
	{$ELSE}
	push ebx
	{$ENDIF}

	// 1. Verifica se CPUID suporta leaf >= 7
	xor   eax, eax
  cpuid
  cmp   eax, 7
  jl    @Unsupported

  // 2. Leaf 7, ECX = 0 → verifica AVX512F (EBX[16]) e AVX512_FP16 (EDX[23])
  mov   eax, 7
  xor   ecx, ecx
  cpuid
  test  ebx, (1 shl 16)   // AVX512F
  jz    @Unsupported
  test  edx, (1 shl 23)   // AVX512_FP16  ← bit correto (Intel SDM)
  jz    @Unsupported

  // 3. Verifica OSXSAVE (CPUID.1.ECX[27])
  mov   eax, 1
  cpuid
  test  ecx, (1 shl 27)
  jz    @Unsupported

  // 4. XGETBV → verifica bits 5,6,7 (ZMM state + opmask)
  xor   ecx, ecx
  db    $0F, $01, $D0   // xgetbv
  and   eax, $E0        // bits 5+6+7 = $E0
  cmp   eax, $E0
  jne   @Unsupported

  mov   eax, 1
  jmp   @Done

@Unsupported:
  xor   eax, eax

@Done:
  {$IFDEF CPUX64}
  pop   rbx
  {$ELSE}
  pop   ebx
  {$ENDIF}
end;

end.
