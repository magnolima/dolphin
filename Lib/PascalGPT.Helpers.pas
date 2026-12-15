{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	# PascalGPT.Helpers v0.12.5  API: 2025-11-14

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(rows, cols). Source:	https://github.com/mikerabat/mrmath/wiki
	=============================================================================== }
{$R-}
unit PascalGPT.Helpers;

interface

uses
{$IFDEF UseFastMM}
	FastMM4,
{$ENDIF}
	System.SysUtils,
	System.Classes,
	System.Types,
	Matrix,
	MatrixConst,
	MatrixASMStubSwitch,
	RandomEng,
	System.Threading,
	System.Generics.Collections,
	PascalGPT.Types,
	System.Math,
	PascalGPT.CUDA,
	PascalGPT.CUDA.Math,
	PascalGPT.CUDA.Kernels;

const
	BROADCAST_DIMENSION_ERROR = 'Broadcast dimension mismatch: matrix (%dx%d), vec (%dx%d)';

type
	TIntegerDynArray = TArray<Integer>;

	TMatrixStats = record
		Mean, StdDev, Min, Max: Double;
	end;

type
	TRandomGeneratorScaled = class(TRandomGenerator)
	public
		Scale: Double; // This is a comment: uniform range is [-Scale, +Scale]
	end;

	TDoubleMatrixHelper = class helper for TDoubleMatrix
	private
		class var fObj: TObject;
		procedure MtxRandScaled(var value: Double);
	public
		function BroadcastAdd(const Vec: TDoubleMatrix): TDoubleMatrix;
		function BroadcastSub(const Vec: TDoubleMatrix): TDoubleMatrix;
		function BroadcastDiv(const Vec: TDoubleMatrix): TDoubleMatrix;
		function BroadcastMulx(const Vec: TDoubleMatrix): TDoubleMatrix;
		procedure InitUniform(FanIn, FanOut: Integer; Seed: LongInt = -1; Mode: TUniformInit = uiXavier);
		function MatrixMul(const B: TDoubleMatrix): TDoubleMatrix;
		function ScanRow(Row: Integer): PDouble;
		function GetRow(Row: Integer): TDoubleMatrix;
		function GetRowCopy(Row: Integer): TDoubleMatrix;
		function GetMeanValue(ColumnWise: Boolean = False): Double;
		function GetStdValue(ColumnWise: Boolean = False): Double;
		function CalcStats: TMatrixStats;
		function ElementCount: Integer;
		function SumOfSquares: Double;
		procedure AddScaledInPlace(const OtherMatrix: TDoubleMatrix; const Scale: Double);
		procedure AddScaledInPlaceParallel(const OtherMatrix: TDoubleMatrix; const Scale: Double);
	end;

function FormatDuration(const Seconds: Double): string;
function MatrixMultiply(const AInput, AWeights: TDoubleMatrix): TDoubleMatrix;
procedure AddBroadcastInplace(Target, Bias: TDoubleMatrix; Axis: TBroadcastAxis; UseCUDA: Boolean = False);
function GetProcessMemoryUsage: Double;
procedure FillDataSize(var T: TTensorInfo);
function DTypeSizeInBytes(D: TDType): Integer;
function DTypeToToken(D: TDType): string;
function ApplySoftmax(const X: TDoubleMatrix; Temperature: Single = 1.0): TDoubleMatrix;
function SoftmaxAlongDim(const X: TDoubleMatrix; Dim: Integer): TDoubleMatrix;
function GlobalMean(const M: TDoubleMatrix): Double;
function GlobalStd(const M: TDoubleMatrix): Double;

// RoPE (Rotary Positional Embeddings) shared functions
procedure ApplyRoPEPairsInPlace(var M: TDoubleMatrix; const PositionOffset: Integer; const InvFreq: TArray<Double>);
procedure ApplyRoPEPairsInverseInPlace(var M: TDoubleMatrix; const PositionOffset: Integer;
	 const InvFreq: TArray<Double>);

// Softmax backward for training
function SoftmaxBackwardRowWise(const S, dS: TDoubleMatrix): TDoubleMatrix;

implementation

{ Safetensors }

function FormatDuration(const Seconds: Double): string;
var
	Total: Word;
	H, M, S: Word;
begin
	Total := Round(Seconds);
	H := Total div 3600;
	M := (Total mod 3600) div 60;
	S := Total mod 60;
	Result := Format('%d:%0.2d:%0.2d', [H, M, S]); // HH:MM:SS
end;

function DTypeSizeInBytes(D: TDType): Integer;
begin
	case D of
		dtF32:
			Result := 4;
		dtF16:
			Result := 2;
		dtBF16:
			Result := 2;
		dtF64:
			Result := 8;
		dtI64:
			Result := 8;
		dtI32:
			Result := 4;
		dtI16:
			Result := 2;
		dtI8:
			Result := 1;
		dtU8:
			Result := 1;
		dtBOOL:
			Result := 1; // convenção mais comum
		else
			Result := 1;
	end;
end;

function DTypeToToken(D: TDType): string;
begin
	case D of
		dtF32:
			Result := 'F32';
		dtF16:
			Result := 'F16';
		dtBF16:
			Result := 'BF16';
		dtF64:
			Result := 'F64';
		dtI64:
			Result := 'I64';
		dtI32:
			Result := 'I32';
		dtI16:
			Result := 'I16';
		dtI8:
			Result := 'I8';
		dtU8:
			Result := 'U8';
		dtBOOL:
			Result := 'BOOL';
	else
		Result := 'F32'; // hmmm
	end;
end;

function Numel(const Shape: TArray<Integer>): Int64;
var
	i: Integer;
	v: Int64;
begin
	v := 1;
	for i := 0 to High(Shape) do
		v := v * Shape[i];
	Result := v;
end;

procedure FillDataSize(var T: TTensorInfo);
begin
	T.DataSize := Numel(T.Shape) * DTypeSizeInBytes(T.DType);
end;

{ Memory }
function GetProcessMemoryUsage: Double;
{$IFDEF UseFastMM}
var
	Summary: FastMM4.TMemoryManagerUsageSummary;
{$ELSE}
var
	MemoryManagerState: TMemoryManagerState;
	TotalBytes: NativeUInt;
	SmallBlockState: TSmallBlockTypeState;
{$ENDIF}
begin
{$IFDEF UseFastMM}
	FastMM4.GetMemoryManagerUsageSummary(Summary);
	Result := Summary.AllocatedBytes / (1024 * 1024);
{$ELSE}
	GetMemoryManagerState(MemoryManagerState);
	TotalBytes := MemoryManagerState.TotalAllocatedMediumBlockSize + MemoryManagerState.TotalAllocatedLargeBlockSize;
	for SmallBlockState in MemoryManagerState.SmallBlockTypeStates do
	begin
		Inc(TotalBytes, SmallBlockState.AllocatedBlockCount * SmallBlockState.UseableBlockSize);
	end;
	Result := TotalBytes / (1024 * 1024);
{$ENDIF}
end;

function MatrixMultiply(const AInput, AWeights: TDoubleMatrix): TDoubleMatrix;
begin
	// Validate dimensions for matrix multiplication:
	// A: [AInput.Width x AInput.Height]
	// W: [AWeights.Width x AWeights.Height]
	// We require AInput.Width == AWeights.Height.
	if AInput.Width <> AWeights.Height then
		raise Exception.CreateFmt('MatrixMultiply: incompatible dimensions (%dx%d) * (%dx%d)',
			 [AInput.Width, AInput.Height, AWeights.Width, AWeights.Height]);

	// Delegate to MrMath multiplication.
	// Mult is a function that returns a new matrix:
	// Result shape: [AWeights.Width x AInput.Height]
	// Caller owns Result and must free it.
	Result := AInput.Mult(AWeights);
end;

function TDoubleMatrixHelper.SumOfSquares: Double;
var
	P: PDouble;
	X, Y: Integer;
	Val: Double;
begin
	Result := 0.0;
	if (Self.Width = 0) or (Self.Height = 0) then
		Exit;

	for Y := 0 to Self.Height - 1 do
	begin
		P := Self.ScanRow(Y);
		for X := 0 to Self.Width - 1 do
		begin
			Val := P^;
			Result := Result + (Val * Val);
			Inc(P);
		end;
	end;
end;

function TDoubleMatrixHelper.ElementCount: Integer;
begin
	Result := Self.Width * Self.Height;
end;

{ ==== MrMath's TDoublMatrix extension helpers ==== }
// TUniformInit.uiXavier -> U(-sqrt(6/(fan_in+fan_out)), +sqrt(6/(fan_in+fan_out)))
// TUniformInit.uiTorchEmbedding -> U(-1/sqrt(D), +1/sqrt(D)), expecting fan_in=fan_out=D
procedure TDoubleMatrixHelper.MtxRandScaled(var value: Double);
begin
	// branch-free uniform fill using the configured generator
	value := (TRandomGeneratorScaled(fObj).Random * 2.0 - 1.0) * TRandomGeneratorScaled(fObj).Scale;
end;

procedure TDoubleMatrixHelper.InitUniform(FanIn, FanOut: Integer; Seed: LongInt; Mode: TUniformInit);
var
	Gen: TRandomGeneratorScaled;
	a: Double;
begin
	if (FanIn <= 0) or (FanOut <= 0) then
		raise Exception.Create('InitUniform: invalid fan sizes.');

	case Mode of
		uiXavier:
			a := System.Sqrt(6.0 / (FanIn + FanOut));
		uiKaiming:
			// He Uniform: Best for ReLU, GELU, Swish
			// Preserves variance during forward pass considering ReLU/GELU sets negatives to 0
			a := System.Sqrt(6.0 / FanIn);
		uiTorchEmbedding:
			begin
				if FanIn = FanOut then
					a := 1.0 / System.Sqrt(FanIn)
				else
					a := 1.0 / System.Sqrt(FanOut);
			end;
		else
			a := System.Sqrt(6.0 / (FanIn + FanOut)); // default Xavier
	end;

	Gen := TRandomGeneratorScaled.Create;
	try
		Gen.RandMethod := raMersenneTwister;

		if Seed < 0 then
		begin
			// non-deterministic init if Seed < 0
			System.Randomize;
			Gen.Init(System.Random(MaxInt));
		end
		else
			Gen.Init(Seed);

		Gen.Scale := a;

		fObj := Gen;
		try
			MatrixFunc(StartElement, LineWidth, fSubWidth, fSubHeight, MtxRandScaled);
		finally
			fObj := nil;
		end;
	finally
		Gen.Free;
	end;
end;

// Broadcasts Bias over Target matrix, modifying Target in place.
procedure AddBroadcastInplaceCPU(Target, Bias: TDoubleMatrix; Axis: TBroadcastAxis);
var
	i, j: Integer;
	pTarget, pBias, pBiasStart: PDouble;
begin
	pTarget := Target.StartElement;
	pBiasStart := Bias.StartElement;

	case Axis of
		baRow: // Bias: 1 x Width
			begin
				// pBiasStart points to the beginning of the row vector
				for j := 0 to Target.Height - 1 do
				begin
					pBias := pBiasStart; // Reset bias pointer for each new row
					for i := 0 to Target.Width - 1 do
					begin
						pTarget^ := pTarget^ + pBias^;
						Inc(pTarget);
						Inc(pBias);
					end;
				end;
			end;
		baColumn: // Bias: Height x 1
			begin
				pBias := pBiasStart;
				for j := 0 to Target.Height - 1 do
				begin
					// Add the same bias element to the entire row
					for i := 0 to Target.Width - 1 do
					begin
						pTarget^ := pTarget^ + pBias^;
						Inc(pTarget);
					end;
					Inc(pBias); // Move to the next element in the column vector
				end;
			end;
		baNone: // Element-wise addition
			begin
				pBias := pBiasStart;
				for i := 0 to (Target.Width * Target.Height) - 1 do
				begin
					pTarget^ := pTarget^ + pBias^;
					Inc(pTarget);
					Inc(pBias);
				end;
			end;
	end;
end;

procedure AddBroadcastInplaceArrayIndexing(Target, Bias: TDoubleMatrix; Axis: TBroadcastAxis);
var
	i, j: Integer;
begin
	case Axis of
		baRow: // Bias: 1 x Width
			begin
				for j := 0 to Target.Height - 1 do
					for i := 0 to Target.Width - 1 do
						Target[i, j] := Target[i, j] + Bias[i, 0];
			end;
		baColumn: // Bias: Height x 1
			begin
				for j := 0 to Target.Height - 1 do
					for i := 0 to Target.Width - 1 do
						Target[i, j] := Target[i, j] + Bias[0, j];
			end;
		baNone:
			begin
				for j := 0 to Target.Height - 1 do
					for i := 0 to Target.Width - 1 do
						Target[i, j] := Target[i, j] + Bias[i, j];
			end;
	end;
end;

// GPU path (single-precision on device, in-place on Target)
procedure AddBroadcastInplaceGPU(Target, Bias: TDoubleMatrix; Axis: TBroadcastAxis);
var
	// Host single buffers
	hTarget, hBias: TArray<Single>;
	// Device pointers
	dTarget, dBias: TCUdeviceptr;
	// Dimensions (Width x Height, MrMath convention)
	W, H: Integer;
	// Launch config
	BlockDim: Cardinal;
	GridDimX: Cardinal;
	Params: array [0 .. 3] of Pointer;
	// Temp double buffers
	tDouble, bDouble: TArray<Double>;
	Kernel: TCUfunction;
	N: Integer;
begin
	// ---- Validate shapes (same rules as your CPU version) ----
	W := Target.Width;
	H := Target.Height;

	case Axis of
		baRow:
			begin
				if (Bias.Height <> 1) or (Bias.Width <> W) then
					raise ERangeError.CreateFmt('AddBroadcastInplace(baRow): expected Bias 1x%d, got %dx%d',
						 [W, Bias.Height, Bias.Width]);
			end;
		baColumn:
			begin
				if (Bias.Width <> 1) or (Bias.Height <> H) then
					raise ERangeError.CreateFmt('AddBroadcastInplace(baColumn): expected Bias %dx1, got %dx%d',
						 [H, Bias.Height, Bias.Width]);
			end;
		baNone:
			begin
				if (Bias.Width <> W) or (Bias.Height <> H) then
					raise ERangeError.Create('AddBroadcastInplace: shape mismatch (no broadcast)');
			end;
	end;

	// Prepare host buffers (Double -> Single) ----
	// NOTE: This mirrors your MatMul path and avoids slow element loops.
	tDouble := Target.SubMatrix;
	TCUDAMath.ConvertDoubleToFloatFast(tDouble, hTarget);

	if Axis = baRow then
	begin
		bDouble := Bias.SubMatrix; // size = W
		TCUDAMath.ConvertDoubleToFloatFast(bDouble, hBias);
	end
	else if Axis = baColumn then
	begin
		bDouble := Bias.SubMatrix; // size = H
		TCUDAMath.ConvertDoubleToFloatFast(bDouble, hBias);
	end
	else // baNone
	begin
		bDouble := Bias.SubMatrix; // size = W*H
		TCUDAMath.ConvertDoubleToFloatFast(bDouble, hBias);
	end;

	// ---- Upload to device ----
	dTarget := TCUDAContext.AllocateDeviceMemory(Length(hTarget) * SizeOf(Single));
	try
		TCUDAContext.CopyHostToDevice(dTarget, @hTarget[0], Length(hTarget) * SizeOf(Single));

		dBias := TCUDAContext.AllocateDeviceMemory(Length(hBias) * SizeOf(Single));
		try
			TCUDAContext.CopyHostToDevice(dBias, @hBias[0], Length(hBias) * SizeOf(Single));

			// ---- Launch the right kernel ----
			// Kernel signatures assumed as:
			// AddBiasRowKernel(float* target, const float* biasRow, int rows, int cols)
			// AddBiasColKernel(float* target, const float* biasCol, int rows, int cols)
			// ElemAddInplaceKernel(float* target, const float* other, int rows, int cols)
			//
			// If differ, adjust the Params[] order/types accordingly.
			// F12: launch geometry must match the PTX kernels.
			// AddBiasRowKernel / AddBiasColKernel are 2D: row = blockIdx.y*blockDim.y+threadIdx.y,
			// col = blockIdx.x*blockDim.x+threadIdx.x, params (target, bias, rows, cols).
			// The old 1D launch (grid = H, block = 128) left blockIdx.y = 0, so only row 0 got
			// its bias: every token after the first ran the FFN without b1/b2.
			// ElemAddInplaceKernel is 1D over n elements, params (target, other, n); it used to
			// receive (H, W) and so added only the first H elements.
			Params[0] := @dTarget;
			Params[1] := @dBias;

			case Axis of
				baRow, baColumn:
					begin
						Params[2] := @H;
						Params[3] := @W;
						if Axis = baRow then
							Kernel := TCUDAKernelManager.AddBiasRow_Kernel
						else
							Kernel := TCUDAKernelManager.AddBiasCol_Kernel;
						TCUDAContext.LaunchKernel2D(Kernel, (Cardinal(W) + 15) div 16, (Cardinal(H) + 15) div 16,
							16, 16, Params);
					end;
				baNone:
					begin
						N := W * H;
						Params[2] := @N;
						BlockDim := ELEMENTWISE_BLOCK_DIM;
						GridDimX := (Cardinal(N) + BlockDim - 1) div BlockDim;
						TCUDAContext.LaunchKernel1D(TCUDAKernelManager.ElemAddInplace_Kernel, GridDimX, BlockDim,
							Slice(Params, 3));
					end;
			end;

			// ---- Download result & convert back to double ----
			TCUDAContext.CopyDeviceToHost(@hTarget[0], dTarget, Length(hTarget) * SizeOf(Single));
			TCUDAMath.ConvertFloatToDoubleFast(hTarget, tDouble);
			Target.AssignDyn(tDouble, W, H); // keep MrMath Width x Height

		finally
			TCUDAContext.FreeDeviceMemory(dBias);
		end;
	finally
		TCUDAContext.FreeDeviceMemory(dTarget);
	end;
end;

// These are complexity O(H×W) so if CUDA is avaiable is the better choice.
// High-level wrapper that picks CPU or GPU
procedure AddBroadcastInplace(Target, Bias: TDoubleMatrix; Axis: TBroadcastAxis; UseCUDA: Boolean = False);
begin
	// Reuse your existing guard. If you prefer adaptive threshold like MatMul, call TCUDAMath.ShouldUseCUDA.
	if UseCUDA then
		// ** WARNING **
		// If using FastMM it will crash when using CUDA
		// I did not figured out why ¯\(o_o)/¯
		AddBroadcastInplaceGPU(Target, Bias, Axis)
	else
		AddBroadcastInplaceCPU(Target, Bias, Axis);
end;

function TDoubleMatrixHelper.BroadcastAdd(const Vec: TDoubleMatrix): TDoubleMatrix;
begin
	if (Vec.Width = Width) and (Vec.Height = 1) then
		Result := AddVec(Vec, True)
	else if (Vec.Height = Height) and (Vec.Width = 1) then
		Result := AddVec(Vec, False)
	else
		raise Exception.CreateFmt(BROADCAST_DIMENSION_ERROR, [Height, Width, Vec.Height, Vec.Width]);
end;

function TDoubleMatrixHelper.BroadcastSub(const Vec: TDoubleMatrix): TDoubleMatrix;
begin
	if (Vec.Height = Height) and (Vec.Width = 1) then
		// Broadcast column vector along columns (replicate horizontally)
		Result := Self.SubVec(Vec, False)
	else if (Vec.Width = Width) and (Vec.Height = 1) then
		// Broadcast row vector along rows (replicate vertically)
		Result := Self.SubVec(Vec, True)
	else
		raise Exception.CreateFmt(BROADCAST_DIMENSION_ERROR, [Height, Width, Vec.Height, Vec.Width]);
end;

// Compute global mean of a matrix using MrMath's Mean over columns then rows.
function GlobalMean(const M: TDoubleMatrix): Double;
var
	n: Int64;
begin
	n := Int64(M.Width) * Int64(M.Height);
	if n <= 0 then
		Exit(0.0); // Keep consistent with GlobalStd for logging/stats

	Result := M.Sum / n;
end;

// Compute global stddev (population) using raw row pointers.
// This avoids relying on M[x,y] indexing, which may be affected by offset/stride bugs.
function GlobalStd(const M: TDoubleMatrix): Double;
var
	mu, acc: Extended;
	X, Y: Integer;
	n: Int64;
	pRow, P: PDouble;
	v: Double;
begin
	n := Int64(M.Width) * Int64(M.Height);
	if n <= 0 then
		Exit(0.0);

	mu := M.Sum / n;

	acc := 0.0;
	for Y := 0 to M.Height - 1 do
	begin
		pRow := M.ScanRow(Y);
		P := pRow;

		// Walk the row by pointer increments (no POINTERMATH needed)
		for X := 0 to M.Width - 1 do
		begin
			v := P^;
			acc := acc + (v - mu) * (v - mu);
			Inc(P);
		end;
	end;

	Result := Sqrt(acc / n);
end;

function TDoubleMatrixHelper.CalcStats: TMatrixStats;
var
	Count: Int64;
begin
	Result.Min := Self.Min;
	Result.Max := Self.Max;

	Count := Int64(Self.Width) * Int64(Self.Height);
	if Count <= 0 then
	begin
		Result.Mean := 0.0;
		Result.StdDev := 0.0;
		Exit;
	end;

	Result.Mean := GlobalMean(Self);
	Result.StdDev := GlobalStd(Self);
end;

// function TDoubleMatrixHelper.CalcStats: TMatrixStats;
// var
// Stats: TDoubleMatrix;
// IsVector: Boolean;
// begin
// Result.Min := Self.Min;
// Result.Max := Self.Max;
//
// // Check if it's a vector (Width=1 or Height=1)
// IsVector := (Width = 1) or (Height = 1);
//
// if IsVector then
// begin
// // Manual calculation for vectors
// var
// Sum := 0.0;
// var
// SumSq := 0.0;
// var
// Count := Width * Height;
//
// for var i := 0 to Height - 1 do
// for var j := 0 to Width - 1 do
// begin
// var
// Val := Self[j, i];
// Sum := Sum + Val;
// SumSq := SumSq + Val * Val;
// end;
//
// Result.Mean := Sum / Count;
// var
// Variance := (SumSq / Count) - (Result.Mean * Result.Mean);
// Result.StdDev := System.Sqrt(System.Math.Max(Variance, 0.0));
// end
// else
// begin
// // Original logic for matrices
// Stats := Self.MeanVariance(False, False);
// try
// Result.Mean := Stats[0, 0];
// Result.StdDev := System.Sqrt(System.Math.Max(Stats[1, 0], 0.0));
// finally
// Stats.Free;
// end;
// end;
// end;

// Vec using ElementWiseDiv, avoids custom callbacks
function VecElementWiseInverse(const Vec: TDoubleMatrix): TDoubleMatrix;
var
	Ones, TempAdd: TDoubleMatrix;
begin
	Ones := TDoubleMatrix.Create(Vec.Width, Vec.Height, 1.0);
	try
		TempAdd := Vec.Add(1E-12); // Create intermediate
		try
			Result := Ones.ElementWiseDiv(TempAdd);
		finally
			TempAdd.Free;
		end;
	finally
		Ones.Free; // Free the numerator matrix
	end;
end;

function TDoubleMatrixHelper.BroadcastDiv(const Vec: TDoubleMatrix): TDoubleMatrix;
var
	InvVec: TDoubleMatrix;
begin
	// Division = broadcast-mul with element-wise reciprocal
	InvVec := VecElementWiseInverse(Vec);
	try
		Result := Self.BroadcastMulx(InvVec);
	finally
		InvVec.Free;
	end;
end;

function TDoubleMatrixHelper.BroadcastMulx(const Vec: TDoubleMatrix): TDoubleMatrix;
var
	i, j: Integer;
begin
	// Create the result matrix with the same dimensions as Self
	Result := TDoubleMatrix.Create(Width, Height, True); // Assuming NoLineWidthGap=True for efficiency

	// Case 1: Vec is a row vector [1 x Width]
	if (Vec.Height = 1) and (Vec.Width = Width) then
	begin
		for j := 0 to Height - 1 do
			for i := 0 to Width - 1 do
				// Multiply each element of Self by the corresponding element in the row vector
				Result[i, j] := Self[i, j] * Vec[i, 0];
	end
	// Case 2: Vec is a column vector [Height x 1]
	else if (Vec.Width = 1) and (Vec.Height = Height) then
	begin
		for j := 0 to Height - 1 do
			for i := 0 to Width - 1 do
				// Multiply each element of Self by the corresponding element in the column vector
				Result[i, j] := Self[i, j] * Vec[0, j];
	end
	else
	begin
		// Clean up the allocated result matrix before raising the exception
		Result.Free;
		raise Exception.CreateFmt(BROADCAST_DIMENSION_ERROR, [Height, Width, Vec.Height, Vec.Width]);
	end;
end;

function TDoubleMatrixHelper.MatrixMul(const B: TDoubleMatrix): TDoubleMatrix;
begin
	// Standard matrix multiplication: (M x N) * (N x P) -> (M x P)
	// Self is M x N, B must be N x P
	if Self.Width = B.Height then
	begin
		// Assuming you have a correct Mult implementation
		Result := Self.Mult(B);
	end
	else
	begin
		// Provide a clear, standard error message for dimension mismatch
		raise Exception.CreateFmt('Dimension mismatch for matrix multiplication: A=[%dx%d], B=[%dx%d]. ' +
			 'Inner dimensions must match (A.Width must equal B.Height).', [Self.Height, Self.Width, B.Height, B.Width]);
	end;
end;

// Retorna um ponteiro direto para o primeiro elemento da linha 'Row' (já ajustado para OffsetX)
function TDoubleMatrixHelper.ScanRow(Row: Integer): PDouble;
begin
	// Verificação de segurança apenas em Debug (para performance máxima em Release)
{$IFOPT C+}
	// CheckAndRaiseError((Row >= 0) and (Row < fSubHeight), 'ScanRow: Index out of bounds');
{$ENDIF}
	Result := PDouble(PByte(Self.StartElement) + (Row * Self.LineWidth));
end;

// View (1×Width) over the requested row. Caller must Free.
function TDoubleMatrixHelper.GetRow(Row: Integer): TDoubleMatrix;
var
	idx: TIntegerDynArray;
begin
	SetLength(idx, 1);
	idx[0] := Row;
	Result := Self.SubRowMtx(idx);
end;

// Copy (1×Width) of the requested row. Caller must Free.
function TDoubleMatrixHelper.GetRowCopy(Row: Integer): TDoubleMatrix;
begin
	CheckAndRaiseError((Row >= 0) and (Row < fSubHeight), 'Error index out of bounds');

	Result := TDoubleMatrix.Create(fSubWidth, 1);
	MatrixCopy(GenPtr(Result.StartElement, 0, 0, Result.LineWidth), Result.LineWidth,
		 GenPtr(StartElement, 0, Row, LineWidth), LineWidth, fSubWidth, 1);
end;

function TDoubleMatrixHelper.GetMeanValue(ColumnWise: Boolean = False): Double;
var
	Temp: TDoubleMatrix;
begin
	Temp := Self.Mean(ColumnWise);
	try
		Result := Temp.Vec[0];
	finally
		Temp.Free;
	end;
end;

function TDoubleMatrixHelper.GetStdValue(ColumnWise: Boolean = False): Double;
var
	Temp: TDoubleMatrix;
begin
	Temp := Self.Std(ColumnWise);
	try
		Result := Temp.Vec[0];
	finally
		Temp.Free;
	end;
end;

function ApplySoftmax(const X: TDoubleMatrix; Temperature: Single = 1.0): TDoubleMatrix;
begin
	// Simple wrapper around TCUDAMath, which decides CPU vs GPU
	Result := TCUDAMath.SoftmaxRow(X, Temperature);
end;

function SoftmaxAlongDim(const X: TDoubleMatrix; Dim: Integer): TDoubleMatrix;
var
	i, j: Integer;
	MaxVal, Sum, ExpVal: Double;
begin
	if Dim = 0 then
	begin
		// Row-wise softmax; reuse CUDA-aware implementation
		Result := TCUDAMath.SoftmaxRow(X, 1.0);
		Exit;
	end;

	// Dim = 1: column-wise CPU implementation
	Result := TDoubleMatrix.Create(X.Width, X.Height);

	for j := 0 to X.Width - 1 do
	begin
		MaxVal := X[j, 0];
		for i := 1 to X.Height - 1 do
			if X[j, i] > MaxVal then
				MaxVal := X[j, i];

		Sum := 0;
		for i := 0 to X.Height - 1 do
		begin
			ExpVal := Exp(X[j, i] - MaxVal);
			Result[j, i] := ExpVal;
			Sum := Sum + ExpVal;
		end;

		for i := 0 to X.Height - 1 do
			Result[j, i] := Result[j, i] / Sum;
	end;
end;

{ ===============================================================================
	RoPE (Rotary Positional Embeddings) - Shared Implementation
	=============================================================================== }

procedure ApplyRoPEPairsInPlace(var M: TDoubleMatrix; const PositionOffset: Integer; const InvFreq: TArray<Double>);
var
	T, i, Pos: Integer;
	Theta, S, c: Double;
	d0, d1: Integer;
	x0, x1: Double;
begin
	// M expected as [HeadDim x SeqLen] => Width=HeadDim, Height=SeqLen
	if not Assigned(M) then
		Exit;
	if (M.Width and 1) <> 0 then
		raise EArgumentException.CreateFmt('RoPE: HeadDim=%d must be even', [M.Width]);

	for T := 0 to M.Height - 1 do
	begin
		Pos := PositionOffset + T;
		for i := 0 to High(InvFreq) do
		begin
			Theta := Pos * InvFreq[i];
			SinCos(Theta, S, c);

			d0 := 2 * i;
			d1 := d0 + 1;

			x0 := M[d0, T];
			x1 := M[d1, T];
			M[d0, T] := x0 * c - x1 * S;
			M[d1, T] := x0 * S + x1 * c;
		end;
	end;
end;

procedure ApplyRoPEPairsInverseInPlace(var M: TDoubleMatrix; const PositionOffset: Integer;
	 const InvFreq: TArray<Double>);
var
	T, i, Pos: Integer;
	Theta, S, c: Double;
	d0, d1: Integer;
	x0, x1: Double;
begin
	// Inverse rotation: R(-theta)
	for T := 0 to M.Height - 1 do
	begin
		Pos := PositionOffset + T;
		for i := 0 to High(InvFreq) do
		begin
			Theta := Pos * InvFreq[i];
			SinCos(Theta, S, c);

			d0 := 2 * i;
			d1 := d0 + 1;

			x0 := M[d0, T];
			x1 := M[d1, T];

			// R(-theta)
			M[d0, T] := x0 * c + x1 * S;
			M[d1, T] := -x0 * S + x1 * c;
		end;
	end;
end;

{ ===============================================================================
	Softmax Backward - Shared Implementation for Training
	=============================================================================== }

function SoftmaxBackwardRowWise(const S, dS: TDoubleMatrix): TDoubleMatrix;
var
	dot: TDoubleMatrix;
	tmp: TDoubleMatrix;
	ElemMult: TDoubleMatrix;
begin
	ElemMult := dS.ElementWiseMult(S);
	try
		dot := ElemMult.Sum(True);
	finally
		ElemMult.Free;
	end;

	try
		tmp := dS.Clone;
		try
			tmp.SubVecInPlace(dot, False);
			Result := S.ElementWiseMult(tmp);
		finally
			tmp.Free;
		end;
	finally
		dot.Free;
	end;
end;

// Add this method to your TDoubleMatrix or Helper class
procedure TDoubleMatrixHelper.AddScaledInPlaceParallel(const OtherMatrix: TDoubleMatrix; const Scale: Double);
begin
  // 1. Basic Validations
  if (Width <> OtherMatrix.Width) or (Height <> OtherMatrix.Height) then
    raise Exception.Create('Dimension Mismatch in AddScaledInPlaceParallel');

  // 2. PERFORMANCE DECISION
  // Heuristic: If total elements < 10k, overhead of threads > gain.
  // Note: Also ineffective for Row Vectors (Height=1), but safe.
  if (Self.Width * Self.Height) < 10000 then
  begin
    AddScaledInPlace(OtherMatrix, Scale); // Fallback to serial
    Exit;
  end;

  // 3. Multithreaded Execution
  // We parallelize across ROWS. Each thread takes a chunk of rows.
	TParallel.For(0, fSubHeight - 1,
    procedure(Y: Integer)
    var
      X: Integer;
      pRowSelf, pRowOther: PDouble;
      BaseSelf, BaseOther: PByte; // Local pointers for thread safety
    begin
      // A. Calculate the starting address for THIS specific Row (Y) independent of others
      // Mathematical Pointer Logic: StartAddr + (RowIndex * BytesPerLine)

      BaseSelf  := PByte(Self.StartElement) + (Y * Self.LineWidth);
      BaseOther := PByte(OtherMatrix.StartElement) + (Y * OtherMatrix.LineWidth);

      pRowSelf  := PDouble(BaseSelf);
      pRowOther := PDouble(BaseOther);

      // B. Fast Linear Loop (AVX/SSE)
      for X := 0 to fSubWidth - 1 do
      begin
        pRowSelf^ := pRowSelf^ + (pRowOther^ * Scale);

        Inc(pRowSelf);
        Inc(pRowOther);
      end;

      // Note: No need to manually jump LineWidth here because
      // the TParallel loop calculates the fresh pointer for every Y.
    end
  );
end;

procedure TDoubleMatrixHelper.AddScaledInPlace(const OtherMatrix: TDoubleMatrix; const Scale: Double);
var
  Y, X: Integer;
  pSelf, pOther: PByte;     // PByte permite aritmética de memória em Bytes (para o LineWidth)
  pRowSelf, pRowOther: PDouble; // PDouble para acesso rápido aos valores
begin
  // 1. Security Validations
  if (Width <> OtherMatrix.Width) or (Height <> OtherMatrix.Height) then
    raise Exception.Create('Matrix dimensions are different in AddScaledInPlace');

  // 2. Initial Setup
  pSelf  := PByte(Self.StartElement);
  pOther := PByte(OtherMatrix.StartElement);

  // 3. Iterate over ROWS (Y)
  for Y := 0 to fSubHeight - 1 do
  begin
    // Cast to Double Pointer to process the row data
    pRowSelf  := PDouble(pSelf);
    pRowOther := PDouble(pOther);

    // 4. Inner Loop (X) - CPU Vectorization Friendly
    // This loop is tight and linear, perfect for SSE/AVX auto-vectorization
    for X := 0 to fSubWidth - 1 do
    begin
      pRowSelf^ := pRowSelf^ + (pRowOther^ * Scale);

      Inc(pRowSelf);
      Inc(pRowOther);
    end;

    // 5. Stride Jump
    // Jump exactly 'LineWidth' bytes to reach the start of the next row.
    // This handles padding (32-byte alignment) and sub-matrix gaps correctly.
    Inc(pSelf, Self.LineWidth);
    Inc(pOther, OtherMatrix.LineWidth);
  end;
end;

end.
