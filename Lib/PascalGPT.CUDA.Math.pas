{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	Nvidia High-level mathematical operations for PascalGPT

	# PascalGPT.CUDA.Math v0.15.2 API: 2026-02-15
	
	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(rows, cols). Source:	https://github.com/mikerabat/mrmath/wiki
	=============================================================================== }
// More comments these directives can be found in PascalGPT.FP16Matrix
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
unit PascalGPT.CUDA.Math;

interface

uses
	System.SysUtils,
	System.Classes,
	System.Generics.Collections,
	System.Math,
	System.Diagnostics,
	Matrix,
	PascalGPT.CUDA,
	PascalGPT.CUDA.Kernels,
	PascalGPT.Types;

const
	WARMUP_ITERS = 3;
	MEASURE_ITERS = 20;
	// Optimal block sizes for different operations
	MATMUL_BLOCK_DIM = 16;
	ACTIVATION_BLOCK_DIM = 256;
	ELEMENTWISE_BLOCK_DIM = 128;
	//
	POOL_ALIGNMENT = 4096; // 4KB alignment
	// VRAM safety: minimum free VRAM before disabling cache (256 MB)
	VRAM_CACHE_THRESHOLD = 256 * 1024 * 1024;

type
	TSingleDynArray = TArray<Single>;
	TDoubleDynArray = TArray<Double>;

	// Transfer tags for identifying transfer sources
	TTransferTag = (ttMatMulA, // MatMul input matrix A
		 ttMatMulB, // MatMul input matrix B (weights)
		 ttMatMulC, // MatMul output matrix C
		 ttSoftmaxIn, // Softmax input
		 ttSoftmaxOut, // Softmax output
		 ttOptimizerGrad, // Optimizer gradient upload
		 ttOptimizerWeight, // Optimizer weight transfer
		 ttActivation, // Intermediate activations
		 ttOther // Uncategorized
		 );

	// Per-tag transfer statistics
	TTaggedTransferStats = record
		H2DCount: Int64;
		D2HCount: Int64;
		H2DBytes: Int64;
		D2HBytes: Int64;
		procedure Reset;
		procedure AddH2D(Bytes: Int64);
		procedure AddD2H(Bytes: Int64);
		function TotalBytes: Int64;
	end;

	// ---------------------------------------------------------------------------
	// Lightweight wrapper for a GPU-resident matrix used for device-only ops
	// This is the canonical type for all GPU tensor operations
	TDeviceMatrix = record
		d_Ptr: TCUdeviceptr; // device pointer
		Width, Height: Cardinal;
		ElementSize: Integer; // size of a single element (bytes)
		class function Empty: TDeviceMatrix; static;
		function IsValid: Boolean;
		function IsEmpty: Boolean;
		function ByteSize: SIZE_T;
		procedure Clear;
	end;

	// Deprecated: use TDeviceMatrix instead
	// Kept as alias for backward compatibility
	TGPUTensor = TDeviceMatrix;

	TCUDAMathConfig = record
		MinMatrixSize: Integer; // Legacy: kept for backward compatibility
		MinFLOPs: Int64; // FLOPs threshold (2*M*N*K) for GPU dispatch
		OverheadMs: Double;
		AutoDetect: Boolean;
		UseMemoryPool: Boolean;
		MatMulBlockDim: Integer; // Configurable block size
		DispatchLog: Boolean; // Log CPU/GPU dispatch decisions for debugging
		ProfileKernels: Boolean; // Enable kernel profiling with sync and timing
		ForceCUDA: Boolean; // When True, bypasses FLOPs threshold and always uses GPU
		class function Default: TCUDAMathConfig; static;
	end;

	// Transfer statistics for diagnostics
	TCUDATransferStats = record
		HostToDeviceCount: Int64;
		DeviceToHostCount: Int64;
		HostToDeviceBytes: Int64;
		DeviceToHostBytes: Int64;
		TransferTimeMs: Double;
		ComputeTimeMs: Double;
		procedure Reset;
		function GetTransferOverhead: Double; // Returns % time spent on transfers
		function GetTotalBytes: Int64;
	end;

	// Memory pool para evitar alocações repetidas
	// Simplified: Two clear purposes - track all allocations, cache available buffers
	// Extended: Protected buffers survive aggressive cleanup (used for optimizer moments)
	TCUDAMemoryPool = class
	private
		// Size → Queue of available buffers (ready for reuse)
		FAvailable: TDictionary<SIZE_T, TQueue<TCUdeviceptr>>;
		// Ptr → Size (for ALL allocated buffers, in-use or cached)
		FAllocated: TDictionary<TCUdeviceptr, SIZE_T>;
		// Protected buffers - survive ReleaseAllUnprotected (optimizer moments, persistent weights)
		FProtected: TDictionary<TCUdeviceptr, Boolean>;
		FFullLogLevel: Boolean;

		// Helper: count total cached buffers
		function CountCachedBuffers: Integer;

	public
		constructor Create;
		destructor Destroy; override;

		// Allocate or reuse a buffer
		function GetBuffer(Size: SIZE_T): TCUdeviceptr;
		// Return buffer to pool (keeps it allocated for reuse)
		procedure ReleaseBuffer(Ptr: TCUdeviceptr);
		// Free ALL buffers (including protected) - call only at end of training
		procedure ReleaseAll;
		// Free all NON-protected buffers - safe during training (preserves optimizer moments)
		procedure ReleaseAllUnprotected;
		// Free only UNUSED buffers (those in FAvailable) - safest, minimal cleanup
		procedure Trim;

		// Protected buffer management - for persistent allocations that must survive cleanup
		procedure ProtectBuffer(Ptr: TCUdeviceptr);
		procedure UnprotectBuffer(Ptr: TCUdeviceptr);
		function IsProtected(Ptr: TCUdeviceptr): Boolean;
		function GetProtectedCount: Integer;

		function GetStatus: string;
		property FullLog: Boolean read FFullLogLevel write FFullLogLevel;
	end;

	// Classe principal de operações matemáticas
	TCUDAMath = class
	private
		class var FConfig: TCUDAMathConfig;
		class var FMemoryPool: TCUDAMemoryPool;
		class var FInitialized: Boolean;
		class var FPerformanceStats: TDictionary<string, Double>;
		class var FTransferStats: TCUDATransferStats;
		// Tagged transfer tracking for diagnostics
		class var FTaggedStats: array [TTransferTag] of TTaggedTransferStats;
		// GPU matrix cache: maps CPU matrix pointer -> GPU device pointer
		class var FGPUMatrixCache: TDictionary<Pointer, TCUdeviceptr>;
		class var FGPUCacheHits: Int64;
		class var FGPUCacheMisses: Int64;
//		class var FSilenceCacheLogs: Boolean; // Added to reduce noise

		class function ShouldUseCUDA_FLOPs(M, N, K: Integer): Boolean;
		class procedure LogDispatch(M, N, K: Integer; UseGPU: Boolean; const Reason: string);
		class function TimeGPU(const A, B: TDoubleMatrix): Double; static;
		class function TimeCPU(const A, B: TDoubleMatrix): Double; static;
	public
		class constructor Create;
		class destructor Destroy;

		class procedure Initialize(const AConfig: TCUDAMathConfig); overload;
		class procedure Initialize; overload; // usa Config.Default
		class procedure Finalize;
		class procedure CalibrateThresholds;
		class procedure ClearMemoryPool;
		class function GetPoolStatus: string;

		// GPU Matrix Cache (for batch-level persistence)
		class procedure ClearGPUCache;

		// Explicitly register a persistent weight matrix to the cache
		class procedure RegisterWeight(Mat: TDoubleMatrix; d_Ptr: TCUdeviceptr);
		class procedure UnregisterWeight(Mat: TDoubleMatrix);
		// Check if a weight matrix is registered in the GPU cache
		class function IsWeightRegistered(Mat: TDoubleMatrix): Boolean;

		// ===== Operações Matemáticas de Alto Nível =====
		class procedure ConvertFloatToDoubleFast(const Input: TSingleDynArray; out Output: TDoubleDynArray);
		class procedure ConvertDoubleToFloatFast(const Input: TDoubleDynArray; out Output: TSingleDynArray);

		// Matrix Multiplication (com decisão automática CPU/GPU)
		class function MatMul(const A, B: TDoubleMatrix; TransposeA: Boolean): TDoubleMatrix;
		class function MatMulCUDA(const A, B: TDoubleMatrix; TransposeA: Boolean): TDoubleMatrix;
		class function MatMulCPU(const A, B: TDoubleMatrix; TransposeA: Boolean): TDoubleMatrix;

		// Allocation-free versions
		class procedure MatMulInto(const A, B, Result: TDoubleMatrix; TransposeA: Boolean);
		class procedure MatMulCUDAInto(const A, B, Result: TDoubleMatrix; TransposeA: Boolean);
		class procedure MatMulCPUInto(const A, B, Result: TDoubleMatrix; TransposeA: Boolean);
		class procedure CalibrateBlockSizes;
		// Softmax
		class function SoftmaxRow(const X: TDoubleMatrix; Temperature: Single = 1.0): TDoubleMatrix;
		class function SoftmaxRowCPU(const X: TDoubleMatrix; Temperature: Single): TDoubleMatrix;
		class function SoftmaxRowCUDA(const X: TDoubleMatrix; Temperature: Single): TDoubleMatrix;

		// GPU-Direct operations (work with GPU pointers, no CPU transfers)
		class function MatMulGPUDirect(d_A, d_B, d_C: TCUdeviceptr; M, N, K: Cardinal; TransposeA: Boolean): Boolean;
		class function SoftmaxRowGPUDirect(d_In, d_Out: TCUdeviceptr; Rows, Cols: Integer;
			 Temperature: Single = 1.0): Boolean;
		class function SoftmaxBackwardRowGPU(const d_Softmax, d_GradOutput: TDeviceMatrix;
			 out d_GradInput: TDeviceMatrix): Boolean;
		class function CrossEntropyLossGradGPU(const d_Logits: TDeviceMatrix; const Targets: TArray<Integer>;
			 out d_Grad: TDeviceMatrix; out Loss: Double): Boolean; static;

		// GPU-Resident Tensor operations (Phase 2: keep activations on GPU)
		class function MatMulCUDA_ToDevice(const A, B: TDoubleMatrix; TransposeA: Boolean;
			 out ResultGPU: TGPUTensor): Boolean;
		class function MatMulDevice_ToDevice(const A, B: TGPUTensor; TransposeA: Boolean;
			 out ResultGPU: TGPUTensor): Boolean;
		class function GPUTensorToMatrix(const GPUTensor: TGPUTensor): TDoubleMatrix;
		class procedure FreeGPUTensor(var GPUTensor: TGPUTensor);

		// GELU activation on GPU (inplace on TGPUTensor)
		class function GELUInplace(var GPUTensor: TGPUTensor): Boolean;
		class function GELUBackwardGPU(const d_Grad, d_PreActivation: TGPUTensor; out d_GradInput: TGPUTensor): Boolean;

		// Bias and scale operations on GPU
		class function AddBiasRowGPU(var GPUTensor: TGPUTensor; const d_Bias: TCUdeviceptr): Boolean;
		class procedure ScaleInplaceGPU(const d_X: TCUdeviceptr; const N: Integer; const Scale: Single);
		class procedure ScaleInplaceGPU64(const d_X: TCUdeviceptr; const N: Int64; const Scale: Single);
		class function MulInplaceDeviceGPU(const d_A, d_B: TDeviceMatrix): Boolean; static;

		// Upload TDoubleMatrix to GPU and return as TGPUTensor
		class function MatrixToGPUTensor(const Mat: TDoubleMatrix; out GPUTensor: TGPUTensor): Boolean;

		// Convert a TDoubleMatrix to a device matrix (TDeviceMatrix) – uploads if needed
		class function MatrixToDeviceMatrix(const Mat: TDoubleMatrix; out DevMat: TDeviceMatrix): Boolean; static;

		class function MatMulGPUWithCachedB(const d_A: TGPUTensor; const B: TDoubleMatrix; TransposeA: Boolean;
			 out ResultGPU: TGPUTensor): Boolean;

		// Pure device-to-device matmul (using TDeviceMatrix)
		class function MatMulDeviceToDevice(const d_A, d_B: TDeviceMatrix; TransposeA, TransposeB: Boolean;
			 out d_C: TDeviceMatrix): Boolean; static;

		// Release a TDeviceMatrix back to the pool (use for non-cached matrices only)
		class procedure FreeDeviceMatrix(var DevMat: TDeviceMatrix); static;

		// GPU-to-GPU element-wise addition: d_A := d_A + d_B (in-place)
		class function AddInplaceDeviceGPU(const d_A, d_B: TDeviceMatrix): Boolean; static;

		// LayerNorm GPU forward pass
		class function LayerNormForwardGPU(const d_Input: TDeviceMatrix; const d_Gamma, d_Beta: TDeviceMatrix;
			Epsilon: Single; out d_Output: TDeviceMatrix; out d_MeanCache, d_RstdCache: TDeviceMatrix): Boolean; static;
		// LayerNorm GPU backward pass
		class function LayerNormBackwardGPU(const d_GradOutput, d_Input, d_Gamma, d_MeanCache,
			d_RstdCache: TDeviceMatrix; out d_GradInput, d_GammaGrad, d_BetaGrad: TDeviceMatrix): Boolean; static;

		// Statistics
		class function GetCUDAInfo: string;
		class function GetPerformanceStats: string;
		class procedure UpdatePerformanceStat(const Operation: string; TimeMs: Double);

		// Transfer diagnostics
		class function GetTransferStats: TCUDATransferStats;
		class procedure ResetTransferStats;
		class function GetDiagnosticReport: string;

		// Tagged transfer diagnostics
		class procedure RecordH2D(Tag: TTransferTag; Bytes: Int64);
		class procedure RecordD2H(Tag: TTransferTag; Bytes: Int64);
		class function GetTopTransferTags(N: Integer = 5): string;
		class procedure ResetTaggedStats;

		class property Config: TCUDAMathConfig read FConfig write FConfig;
		class property MemoryPool: TCUDAMemoryPool read FMemoryPool; // Expose memory pool
		//
	end;

implementation

function RoundUp(const Value, Align: SIZE_T): SIZE_T; inline;
begin
	Result := ((Value + Align - 1) div Align) * Align;
end;

{ TCUDAMathConfig }

class function TCUDAMathConfig.Default: TCUDAMathConfig;
begin
	Result.MinMatrixSize := 128; // Legacy field
	// ~100M FLOPs using 2*M*N*K formula, equivalent crossover point ~370^3
	Result.MinFLOPs := 100 * 1024 * 1024;
	Result.OverheadMs := 2.0;
	Result.AutoDetect := True;
	Result.UseMemoryPool := True; // ALWAYS use pool for buffer reuse
	Result.MatMulBlockDim := MATMUL_BLOCK_DIM;
	Result.DispatchLog := False; // Set True to debug dispatch decisions
	Result.ProfileKernels := False; // Set True to profile kernel execution
	Result.ForceCUDA := False; // Default off: use threshold-based dispatch
end;

{ TCUDAMemoryPool }

constructor TCUDAMemoryPool.Create;
begin
	inherited Create;
	FAvailable := TDictionary < SIZE_T, TQueue < TCUdeviceptr >>.Create;
	FAllocated := TDictionary<TCUdeviceptr, SIZE_T>.Create;
	FProtected := TDictionary<TCUdeviceptr, Boolean>.Create;
end;

destructor TCUDAMemoryPool.Destroy;
begin
	ReleaseAll;
	FAvailable.Free;
	FAllocated.Free;
	FProtected.Free;
	inherited Destroy;
end;

function TCUDAMemoryPool.GetBuffer(Size: SIZE_T): TCUdeviceptr;
var
	Queue: TQueue<TCUdeviceptr>;
	AlignedSize: SIZE_T;
begin
	if Size = 0 then
		Size := 1;

	// Align to 4KB (no buckets - simpler, less fragmentation)
	AlignedSize := ((Size + 4095) div 4096) * 4096;

	// Try to reuse cached buffer
	if FAvailable.TryGetValue(AlignedSize, Queue) and (Queue.Count > 0) then
	begin
		Result := Queue.Dequeue;
		// CRITICAL: Re-add to FAllocated so ReleaseBuffer can find it later
		FAllocated.Add(Result, AlignedSize);
		Exit;
	end;

	// Allocate new buffer
	Result := TCUDAContext.AllocateDeviceMemory(AlignedSize);
	FAllocated.Add(Result, AlignedSize);
end;

procedure TCUDAMemoryPool.ReleaseBuffer(Ptr: TCUdeviceptr);
var
	Size: SIZE_T;
	Queue: TQueue<TCUdeviceptr>;
begin
	if Ptr = 0 then
		Exit; // Ignore nil pointers safely

	// Find the size for this buffer
	if not FAllocated.TryGetValue(Ptr, Size) then
	begin
		// This can happen when:
		// 1. Buffer was reused from pool after Trim freed it
		// 2. Caller is trying to free a non-pool buffer
		// 3. Double free of already-released buffer
		if FFullLogLevel then
			WriteLn(Format('[Pool] WARNING: Releasing unknown ptr: 0x%s (pooling bug or double free)', [IntToHex(Ptr, 16)]));
		Exit;
	end;

	// CRITICAL: Remove from FAllocated when returning to pool
	// This prevents the buffer from being "lost" when it's reused later
	FAllocated.Remove(Ptr);

	// Get or create queue for this size
	if not FAvailable.TryGetValue(Size, Queue) then
	begin
		Queue := TQueue<TCUdeviceptr>.Create;
		FAvailable.Add(Size, Queue);
	end;

	// Return to pool (NOT freed, just cached for reuse)
	Queue.Enqueue(Ptr);

end;

procedure TCUDAMemoryPool.ReleaseAll;
var
	Pair: TPair<TCUdeviceptr, SIZE_T>;
	Queue: TQueue<TCUdeviceptr>;
begin
	// Free ALL allocated buffers (both in-use and cached)
	for Pair in FAllocated do
		TCUDAContext.FreeDeviceMemory(Pair.Key);
	FAllocated.Clear;

	// Clear all queues
	for Queue in FAvailable.Values do
		Queue.Free;
	FAvailable.Clear;
end;

procedure TCUDAMemoryPool.Trim;
var
	Pair: TPair<SIZE_T, TQueue<TCUdeviceptr>>;
	Queue: TQueue<TCUdeviceptr>;
	Ptr: TCUdeviceptr;
begin

	// Free all cached (unused) buffers
	for Pair in FAvailable do
	begin
		Queue := Pair.Value;
		while Queue.Count > 0 do
		begin
			Ptr := Queue.Dequeue;
			TCUDAContext.FreeDeviceMemory(Ptr);
			FAllocated.Remove(Ptr);
		end;
	end;

	// Clear all queues (they're empty now)
	for Queue in FAvailable.Values do
		Queue.Free;
	FAvailable.Clear;

end;

procedure TCUDAMemoryPool.ReleaseAllUnprotected;
var
	AllocPair: TPair<TCUdeviceptr, SIZE_T>;
	AvailPair: TPair<SIZE_T, TQueue<TCUdeviceptr>>;
	Queue: TQueue<TCUdeviceptr>;
	ToFree: TList<TCUdeviceptr>;
	Ptr: TCUdeviceptr;
	FreedBytes: SIZE_T;
begin
	FreedBytes := 0;

	// First, clear all cached (unused) buffers that are not protected
	for AvailPair in FAvailable do
	begin
		Queue := AvailPair.Value;
		while Queue.Count > 0 do
		begin
			Ptr := Queue.Dequeue;
			if not FProtected.ContainsKey(Ptr) then
			begin
				TCUDAContext.FreeDeviceMemory(Ptr);
				FAllocated.Remove(Ptr);
				FreedBytes := FreedBytes + AvailPair.Key;
			end;
		end;
	end;

	// Clear all queues
	for Queue in FAvailable.Values do
		Queue.Free;
	FAvailable.Clear;

	// Now free all in-use (not cached) buffers that are not protected
	// We need a separate list to avoid modifying FAllocated during iteration
	ToFree := TList<TCUdeviceptr>.Create;
	try
		for AllocPair in FAllocated do
		begin
			if not FProtected.ContainsKey(AllocPair.Key) then
				ToFree.Add(AllocPair.Key);
		end;

		for Ptr in ToFree do
		begin
			FreedBytes := FreedBytes + FAllocated[Ptr];
			TCUDAContext.FreeDeviceMemory(Ptr);
			FAllocated.Remove(Ptr);
		end;
	finally
		ToFree.Free;
	end;

end;

procedure TCUDAMemoryPool.ProtectBuffer(Ptr: TCUdeviceptr);
begin
	if Ptr = 0 then
		Exit;
	if not FProtected.ContainsKey(Ptr) then
	begin
		FProtected.Add(Ptr, True);
	end;
end;

procedure TCUDAMemoryPool.UnprotectBuffer(Ptr: TCUdeviceptr);
begin
	if Ptr = 0 then
		Exit;
	if FProtected.ContainsKey(Ptr) then
	begin
		FProtected.Remove(Ptr);
	end;
end;

function TCUDAMemoryPool.IsProtected(Ptr: TCUdeviceptr): Boolean;
begin
	Result := FProtected.ContainsKey(Ptr);
end;

function TCUDAMemoryPool.GetProtectedCount: Integer;
begin
	Result := FProtected.Count;
end;

function TCUDAMemoryPool.CountCachedBuffers: Integer;
var
	Queue: TQueue<TCUdeviceptr>;
begin
	Result := 0;
	for Queue in FAvailable.Values do
		Result := Result + Queue.Count;
end;

function TCUDAMemoryPool.GetStatus: string;
var
	TotalAllocated, TotalCached: SIZE_T;
	Pair: TPair<SIZE_T, TQueue<TCUdeviceptr>>;
begin
	TotalAllocated := 0;
	for var Size in FAllocated.Values do
		TotalAllocated := TotalAllocated + Size;

	TotalCached := 0;
	for Pair in FAvailable do
		TotalCached := TotalCached + (Pair.Key * Pair.Value.Count);

	Result := Format('Pool: in-use=%d (%.2f MB), cached=%d (%.2f MB), protected=%d',
		 [FAllocated.Count, TotalAllocated / (1024 * 1024), CountCachedBuffers, TotalCached / (1024 * 1024),
			FProtected.Count]);
end;

{ TDeviceMatrix }

class function TDeviceMatrix.Empty: TDeviceMatrix;
begin
	Result.d_Ptr := 0;
	Result.Width := 0;
	Result.Height := 0;
	Result.ElementSize := SizeOf(Single); // Default to FP32
end;

function TDeviceMatrix.IsValid: Boolean;
begin
  Result := (d_Ptr <> 0) and (Width > 0) and (Height > 0) and (ElementSize > 0);
end;

function TDeviceMatrix.IsEmpty: Boolean;
begin
  Result := not IsValid; // Guaranteed consistency
end;

{ TCUDAMath }

class procedure TCUDAMath.ConvertDoubleToFloatFast(const Input: TDoubleDynArray; out Output: TSingleDynArray);
var
	PIn: PDouble;
	POut: PSingle;
	Count: Integer;
begin
	Count := Length(Input);
	if Count = 0 then
	begin
		SetLength(Output, 0);
		Exit;
	end;

	SetLength(Output, Count);
	PIn := @Input[0];
	POut := @Output[0];

	while Count > 0 do
	begin
		POut^ := PIn^;
		Inc(PIn);
		Inc(POut);
		Dec(Count);
	end;
end;

class procedure TCUDAMath.ConvertFloatToDoubleFast(const Input: TSingleDynArray; out Output: TDoubleDynArray);
var
	PIn: PSingle;
	POut: PDouble;
	Count: Integer;
begin
	Count := Length(Input);
	if Count = 0 then
	begin
		SetLength(Output, 0);
		Exit;
	end;

	SetLength(Output, Count);
	PIn := @Input[0];
	POut := @Output[0];

	while Count > 0 do
	begin
		POut^ := PIn^;
		Inc(PIn);
		Inc(POut);
		Dec(Count);
	end;
end;

{ TCUDATransferStats }

procedure TCUDATransferStats.Reset;
begin
	HostToDeviceCount := 0;
	DeviceToHostCount := 0;
	HostToDeviceBytes := 0;
	DeviceToHostBytes := 0;
	TransferTimeMs := 0;
	ComputeTimeMs := 0;
end;

function TCUDATransferStats.GetTransferOverhead: Double;
var
	TotalTime: Double;
begin
	TotalTime := TransferTimeMs + ComputeTimeMs;
	if TotalTime > 0 then
		Result := (TransferTimeMs / TotalTime) * 100.0
	else
		Result := 0.0;
end;

function TCUDATransferStats.GetTotalBytes: Int64;
begin
	Result := HostToDeviceBytes + DeviceToHostBytes;
end;

{ TTaggedTransferStats }

procedure TTaggedTransferStats.Reset;
begin
	H2DCount := 0;
	D2HCount := 0;
	H2DBytes := 0;
	D2HBytes := 0;
end;

procedure TTaggedTransferStats.AddH2D(Bytes: Int64);
begin
	Inc(H2DCount);
	Inc(H2DBytes, Bytes);
end;

procedure TTaggedTransferStats.AddD2H(Bytes: Int64);
begin
	Inc(D2HCount);
	Inc(D2HBytes, Bytes);
end;

function TTaggedTransferStats.TotalBytes: Int64;
begin
	Result := H2DBytes + D2HBytes;
end;

{ TDeviceMatrix }

function TDeviceMatrix.ByteSize: SIZE_T;
begin
	Result := SIZE_T(Width) * SIZE_T(Height) * SIZE_T(ElementSize);
end;

procedure TDeviceMatrix.Clear;
begin
	d_Ptr := 0;
	Width := 0;
	Height := 0;
	ElementSize := 0;
end;

class constructor TCUDAMath.Create;
begin
	FInitialized := False;
	FPerformanceStats := TDictionary<string, Double>.Create;
	FGPUMatrixCache := TDictionary<Pointer, TCUdeviceptr>.Create;
	FGPUCacheHits := 0;
	FGPUCacheMisses := 0;
end;

class destructor TCUDAMath.Destroy;
begin
	Finalize;
	FPerformanceStats.Free;
	ClearGPUCache;
	FGPUMatrixCache.Free;
end;

class procedure TCUDAMath.Initialize(const AConfig: TCUDAMathConfig);
begin
	if FInitialized then
		Exit;

	FConfig := AConfig;
	// It can be done here but correct to only initialize if test passed before
	// if not TCUDAContext.IsCudaAvailable then
	// begin
	// WriteLn('CUDA not available - using CPU fallback');
	// Exit;
	// end;

	if not TCUDAContext.Initialized then
		 TCUDAContext.Initialize;
  TCUDAKernelManager.Init(PASCALGPT_MATH_PTX);
	TCUDAKernelManager.LoadKernels;

	// CRITICAL: Always create memory pool to prevent VRAM leaks
	// Without this, every CUDA allocation leaks memory
	FMemoryPool := TCUDAMemoryPool.Create;
	FInitialized := True;
end;

class procedure TCUDAMath.Initialize;
begin
	Initialize(TCUDAMathConfig.Default);
end;

class procedure TCUDAMath.Finalize;
begin
	if not FInitialized then
		Exit;

	if Assigned(FMemoryPool) then
	begin
		FMemoryPool.Free;
		FMemoryPool := nil;
	end;

	TCUDAContext.Finalize;
	FInitialized := False;
end;

class procedure TCUDAMath.ClearMemoryPool;
begin
	// Free unused buffers to prevent pool fragmentation from variable batch sizes
	// This is safe to call during training as it only frees cached (FAvailable) buffers,
	// not in-use buffers like model weights
	if Assigned(FMemoryPool) then
		FMemoryPool.Trim;
end;

class function TCUDAMath.GetPoolStatus: string;
begin
	if not Assigned(FMemoryPool) then
		Exit('Pool not active');

	Result := FMemoryPool.GetStatus;
end;

class procedure TCUDAMath.LogDispatch(M, N, K: Integer; UseGPU: Boolean; const Reason: string);
const
	PATH_NAMES: array [Boolean] of string = ('CPU', 'GPU');
begin
	if FConfig.DispatchLog then
		WriteLn(Format('[Dispatch] %dx%dx%d FLOPs=%d -> %s (%s)', [M, N, K, Int64(M) * N * K, PATH_NAMES[UseGPU], Reason]));
end;

class function TCUDAMath.ShouldUseCUDA_FLOPs(M, N, K: Integer): Boolean;
var
	FLOPs: Int64;
begin
	if not TCUDAContext.IsCudaAvailable then
		Exit(False);

	// ForceCUDA: skip all threshold checks and always route to GPU.
	// Recommended for Transformer training where pipeline continuity matters
	// more than per-op CPU/GPU comparison.
	if FConfig.ForceCUDA then
		Exit(True);

	// Minimum dimension guard: GPU warps need enough parallelism on all axes.
	// Below 32 in any dimension, kernel launch overhead dominates over compute.
	if (M < 32) or (N < 32) or (K < 32) then
	begin
		LogDispatch(M, N, K, False, 'dim < 32 (warp underutilization)');
		Exit(False);
	end;

	// Real matmul FLOPs: 2*M*N*K (one multiply + one accumulate per element)
	FLOPs := 2 * Int64(M) * Int64(N) * Int64(K);
	Result := FLOPs >= FConfig.MinFLOPs;

	LogDispatch(M, N, K, Result, Format('FLOPs=%.1fM vs threshold=%.1fM', [FLOPs / 1E6, FConfig.MinFLOPs / 1E6]));
end;

class function TCUDAMath.SoftmaxRow(const X: TDoubleMatrix; Temperature: Single): TDoubleMatrix;
var
	sw: TStopwatch;
	Rows, Cols: Integer;
begin
	if Temperature <= 0 then
		raise EInvalidArgument.Create('Temperature must be greater than 0');

	sw := TStopwatch.StartNew;
	Rows := X.Height;
	Cols := X.Width;

	// Use FLOPs-based check: Softmax is O(Rows * Cols) per pass, ~3 passes
	// Approximate as Rows * Cols * Cols for comparison with matmul threshold
	if ShouldUseCUDA_FLOPs(Rows, Cols, Cols) then
		Result := SoftmaxRowCUDA(X, Temperature)
	else
		Result := SoftmaxRowCPU(X, Temperature);

	sw.Stop;
	UpdatePerformanceStat('SoftmaxRow', sw.Elapsed.TotalMilliseconds);
end;

class function TCUDAMath.SoftmaxRowCPU(const X: TDoubleMatrix; Temperature: Single): TDoubleMatrix;
var
	i, j: Integer;
	MaxVal, Sum, ExpVal: Double;
begin
	Result := TDoubleMatrix.Create(X.Width, X.Height);

	for i := 0 to X.Height - 1 do // row-wise
	begin
		MaxVal := X[0, i];
		for j := 1 to X.Width - 1 do
			if X[j, i] > MaxVal then
				MaxVal := X[j, i];

		Sum := 0;
		for j := 0 to X.Width - 1 do
		begin
			ExpVal := Exp((X[j, i] - MaxVal) / Temperature);
			Result[j, i] := ExpVal;
			Sum := Sum + ExpVal;
		end;

		for j := 0 to X.Width - 1 do
			Result[j, i] := Result[j, i] / Sum;
	end;
end;

//
// TCUDAMemoryPool, pode trocar AllocateDeviceMemory / FreeDeviceMemory por
// FMemoryPool.GetBuffer / ReleaseBuffer para ficar mais performático.
//
class function TCUDAMath.SoftmaxRowCUDA(const X: TDoubleMatrix; Temperature: Single): TDoubleMatrix;
var
	Rows, Cols: Integer;
	XDataDouble: TDoubleDynArray;
	hLogits, hOutput: TSingleDynArray;
	OutDouble: TDoubleDynArray;
	dIn, dOut: TCUdeviceptr;
	Params: array [0 .. 4] of Pointer;
	BlockDim, GridDimX: Cardinal;
	SharedMemBytes: Cardinal;
	swTransfer, swKernel: TStopwatch;
	TransferTimeMs, KernelTimeMs: Double;
	TransferBytes: Int64;
begin
	dIn := 0;
	dOut := 0;
	TransferTimeMs := 0;
	KernelTimeMs := 0;

	if not TCUDAContext.IsCudaAvailable then
		Exit(SoftmaxRowCPU(X, Temperature));

	Rows := X.Height;
	Cols := X.Width;

	if (Rows = 0) or (Cols = 0) then
	begin
		Result := TDoubleMatrix.Create(Cols, Rows);
		Exit;
	end;

	// 1) Extract data and convert Double -> Single
	XDataDouble := X.SubMatrix;
	ConvertDoubleToFloatFast(XDataDouble, hLogits);
	SetLength(hOutput, Length(hLogits));

	// 2) Allocate device buffers using memory pool
	if Assigned(FMemoryPool) then
	begin
		dIn := FMemoryPool.GetBuffer(Length(hLogits) * SizeOf(Single));
		dOut := FMemoryPool.GetBuffer(Length(hOutput) * SizeOf(Single));
	end
	else
	begin
		// Fallback to direct allocation if pool failed
		dIn := TCUDAContext.AllocateDeviceMemory(Length(hLogits) * SizeOf(Single));
		dOut := TCUDAContext.AllocateDeviceMemory(Length(hOutput) * SizeOf(Single));
	end;

	try
		// Copy host -> device
		swTransfer := TStopwatch.StartNew;
		TCUDAContext.CopyHostToDevice(dIn, @hLogits[0], Length(hLogits) * SizeOf(Single));
		swTransfer.Stop;
		TransferTimeMs := TransferTimeMs + swTransfer.Elapsed.TotalMilliseconds;
		TransferBytes := Length(hLogits) * SizeOf(Single);

		// Track H2D transfer with tag
		RecordH2D(ttSoftmaxIn, TransferBytes);

		// 3) Prepare kernel launch
		BlockDim := 128;
		GridDimX := Rows;
		SharedMemBytes := BlockDim * SizeOf(Single); // sdata[threadIdx.x]

		Params[0] := @dIn;
		Params[1] := @dOut;
		Params[2] := @Rows;
		Params[3] := @Cols;
		Params[4] := @Temperature;

		// Launch: 1D grid, each block = one row
		swKernel := TStopwatch.StartNew;
		TCUDAContext.LaunchKernel1D(TCUDAKernelManager.SoftmaxRow_Temp_Kernel, GridDimX, BlockDim, Params, SharedMemBytes);
		swKernel.Stop;
		KernelTimeMs := swKernel.Elapsed.TotalMilliseconds;

		// 4) Copy result back and convert Single -> Double
		swTransfer := TStopwatch.StartNew;
		TCUDAContext.CopyDeviceToHost(@hOutput[0], dOut, Length(hOutput) * SizeOf(Single));
		swTransfer.Stop;
		TransferTimeMs := TransferTimeMs + swTransfer.Elapsed.TotalMilliseconds;

		// Track D2H transfer with tag
		RecordD2H(ttSoftmaxOut, Length(hOutput) * SizeOf(Single));

		ConvertFloatToDoubleFast(hOutput, OutDouble);

		Result := TDoubleMatrix.Create;
		// AssignDyn uses (Width, Height)
		Result.AssignDyn(OutDouble, Cols, Rows);
	finally
		if Assigned(FMemoryPool) then
		begin
			FMemoryPool.ReleaseBuffer(dIn);
			FMemoryPool.ReleaseBuffer(dOut);
		end
		else
		begin
			if dIn <> 0 then
				TCUDAContext.FreeDeviceMemory(dIn);
			if dOut <> 0 then
				TCUDAContext.FreeDeviceMemory(dOut);
		end;
	end;

	// Update statistics
	FTransferStats.TransferTimeMs := FTransferStats.TransferTimeMs + TransferTimeMs;
	FTransferStats.ComputeTimeMs := FTransferStats.ComputeTimeMs + KernelTimeMs;
end;

class function TCUDAMath.MatMul(const A, B: TDoubleMatrix; TransposeA: Boolean): TDoubleMatrix;
var
	sw: TStopwatch;
	M, N, K: Integer;
begin
	sw := TStopwatch.StartNew;

	// Extract actual dimensions for FLOPs calculation
	// C[M,N] = A[M,K] * B[K,N]  (or A^T if TransposeA)
	if TransposeA then
	begin
		// A is [K x M] in storage, transposed to [M x K]
		M := A.Width;
		K := A.Height;
	end
	else
	begin
		// A is [M x K]
		M := A.Height;
		K := A.Width;
	end;
	N := B.Width;

	if ShouldUseCUDA_FLOPs(M, N, K) then
		Result := MatMulCUDA(A, B, TransposeA)
	else
		Result := MatMulCPU(A, B, TransposeA);

	sw.Stop;
	UpdatePerformanceStat('MatMul', sw.Elapsed.TotalMilliseconds);
end;

class function TCUDAMath.MatMulCUDA(const A, B: TDoubleMatrix; TransposeA: Boolean): TDoubleMatrix;
var
	// Host (CPU) arrays. We use Single precision for GPU transfer.
	h_A, h_B, h_C: TSingleDynArray;

	// Device (GPU) memory pointers
	d_A, d_B, d_C: TCUdeviceptr;

	// Matrix dimensions for the C = A * B operation
	M, K, N: Cardinal;

	// CUDA kernel launch configuration
	GridDimX, GridDimY, BlockDim: Cardinal;
	Params: array [0 .. 5] of Pointer;

	// Temporary buffers to hold the raw Double data from the input matrices
	A_Data, B_Data, C_Data_Double: TDoubleDynArray;

	//swTotal, swTransfer, swKernel: TStopwatch;
	//TransferTimeMs, KernelTimeMs: Double;

	// Cache tracking
	A_WasCached, B_WasCached: Boolean;
	A_Key, B_Key, C_Key: Pointer;
	CanCache: Boolean;
	FreeVRAM, TotalVRAM: SIZE_T;
begin

	//swTotal := TStopwatch.StartNew;
	//TransferTimeMs := 0;
	//KernelTimeMs := 0;
	A_WasCached := False;
	B_WasCached := False;
	d_A := 0;
	d_B := 0;
	d_C := 0;

	// Check if we have enough VRAM to safely cache
	// CanCache := Assigned(FGPUMatrixCache);
	if CanCache then
	begin
		TCUDAContext.GetDeviceMemoryInfo(FreeVRAM, TotalVRAM);
		CanCache := FreeVRAM > VRAM_CACHE_THRESHOLD; // Only cache if >256MB free
	end;

	// Get matrix identity pointers for cache lookup
	// Use Pointer(Mat) instead of StartElement for robust object identity
	// StartElement points to data which can change on reallocation, causing stale cache entries
	A_Key := Pointer(A);
	B_Key := Pointer(B);

	// --- Stage 1: Initialization and Dimension Validation ---
	if TransposeA then
	begin
		// Operação C = A^T * B
		// A original é [K x M], mas transposta vira [M x K]
		M := A.Width; // Linhas do resultado vêm da largura de A
		K := A.Height; // Dimensão interna vêm da altura de A
	end
	else
	begin
		// Operação C = A * B
		M := A.Height;
		K := A.Width;
	end;
	N := B.Width; // Colunas de B sempre definem colunas de C
	// Get matrix dimensions: C (MxN) = A (MxK) * B (KxN)

	if (M = 0) or (K = 0) or (N = 0) then
		raise Exception.Create('Invalid matrix dimensions for multiplication');

	// --- Stage 2: Allocate result buffer ---
	// Allocate space for the result matrix on the host (CPU)
	SetLength(h_C, M * N);

	// --- Stage 3: GPU Memory Allocation and Data Transfer ---
	// OPTIMIZATION: Only convert Double→Single if matrix is NOT already in GPU cache.
	// This avoids wasted CPU cycles when weights are already resident on GPU.
	try
		// EXPLICIT CACHING STRATEGY:
		// We only check cache for registered weights (safe).
		// We do NOT automatically cache inputs or results (unsafe due to aliasing).

		// Check cache for matrix A
		// Note: We ignore CanCache for reads because registered weights are always safe in VRAM
		if Assigned(FGPUMatrixCache) and FGPUMatrixCache.TryGetValue(A_Key, d_A) then
		begin
			A_WasCached := True;
			Inc(FGPUCacheHits);
//			if not FSilenceCacheLogs then
//			begin
//				if IsWeightRegistered(A) then
//					WriteLn(Format('[GPU Cache] HIT (Weight) ptr=%p dim=%dx%d', [A_Key, A.Width, A.Height]))
//				else
//					WriteLn(Format('[GPU Cache] HIT (Activ)  ptr=%p dim=%dx%d', [A_Key, A.Width, A.Height]));
//			end;
		end
		else
		begin
			// CACHE MISS: Convert and upload A
			Inc(FGPUCacheMisses);
//			if not FSilenceCacheLogs then
//			begin
//				if IsWeightRegistered(A) then
//					WriteLn(Format('[GPU Cache] WARNING: Weight MISS! ptr=%p dim=%dx%d (re-uploading!)',
//						 [A_Key, A.Width, A.Height]))
//				else
//					WriteLn(Format('[GPU Cache] MISS (Activ)  ptr=%p dim=%dx%d', [A_Key, A.Width, A.Height]));
//			end;

			// Extract and convert Double → Single (only on cache miss!)
			A_Data := A.SubMatrix;
			ConvertDoubleToFloatFast(A_Data, h_A);

			if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
				d_A := FMemoryPool.GetBuffer(Length(h_A) * SizeOf(Single))
			else
				d_A := TCUDAContext.AllocateDeviceMemory(Length(h_A) * SizeOf(Single));

			//swTransfer := TStopwatch.StartNew;
			TCUDAContext.CopyHostToDevice(d_A, @h_A[0], Length(h_A) * SizeOf(Single));
			//swTransfer.Stop;
			//TransferTimeMs := TransferTimeMs + swTransfer.Elapsed.TotalMilliseconds;
			RecordH2D(ttMatMulA, Length(h_A) * SizeOf(Single));

			// NOTE: We do NOT auto-cache activations here because they are released to the pool
			// in the finally block. Persistent weights must be registered via RegisterWeight.
		end;

		// Check cache for matrix B (typically weights - benefits most from caching)
		if Assigned(FGPUMatrixCache) and FGPUMatrixCache.TryGetValue(B_Key, d_B) then
		begin
			B_WasCached := True;
			Inc(FGPUCacheHits);
//			if not FSilenceCacheLogs then
//			begin
//				if IsWeightRegistered(B) then
//					WriteLn(Format('[GPU Cache] HIT (Weight) ptr=%p dim=%dx%d', [B_Key, B.Width, B.Height]))
//				else
//					WriteLn(Format('[GPU Cache] HIT (Activ)  ptr=%p dim=%dx%d', [B_Key, B.Width, B.Height]));
//			end;
		end
		else
		begin
			// CACHE MISS: Convert and upload B
			Inc(FGPUCacheMisses);
//			if not FSilenceCacheLogs then
//			begin
//				if IsWeightRegistered(B) then
//					WriteLn(Format('[GPU Cache] WARNING: Weight MISS! ptr=%p dim=%dx%d (re-uploading!)',
//						 [B_Key, B.Width, B.Height]))
//				else
//					// Silenced activation MISS to reduce noise
//						 ; // WriteLn(Format('[GPU Cache] MISS (Activ)  ptr=%p dim=%dx%d', [B_Key, B.Width, B.Height]));
//			end;

			// Extract and convert Double → Single (only on cache miss!)
			B_Data := B.SubMatrix;
			ConvertDoubleToFloatFast(B_Data, h_B);

			if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
				d_B := FMemoryPool.GetBuffer(Length(h_B) * SizeOf(Single))
			else
				d_B := TCUDAContext.AllocateDeviceMemory(Length(h_B) * SizeOf(Single));

			//swTransfer := TStopwatch.StartNew;
			TCUDAContext.CopyHostToDevice(d_B, @h_B[0], Length(h_B) * SizeOf(Single));
			//swTransfer.Stop;
			//TransferTimeMs := TransferTimeMs + swTransfer.Elapsed.TotalMilliseconds;
			RecordH2D(ttMatMulB, Length(h_B) * SizeOf(Single));

			// NOTE: We do NOT auto-cache activations here because they are released to the pool
			// in the finally block. Persistent weights must be registered via RegisterWeight.
		end;

		// Allocate output buffer (always new, not cached)
		if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
			d_C := FMemoryPool.GetBuffer(Length(h_C) * SizeOf(Single))
		else
			d_C := TCUDAContext.AllocateDeviceMemory(Length(h_C) * SizeOf(Single));

		// --- Stage 4: Launch the CUDA Kernel ---

		// 2D grid configuration - perfect for matrix operations!
		BlockDim := FConfig.MatMulBlockDim; // e.g., 16x16 threads per block
		GridDimX := (N + BlockDim - 1) div BlockDim; // Cover all columns of C
		GridDimY := (M + BlockDim - 1) div BlockDim; // Cover all rows of C

		// Prepare parameters for the kernel function
		Params[0] := @d_A;
		Params[1] := @d_B;
		Params[2] := @d_C;
		Params[3] := @M; // Rows of A / Rows of C
		Params[4] := @N; // Columns of B / Columns of C
		Params[5] := @K; // Columns of A / Rows of B

		//swKernel := TStopwatch.StartNew;
		if TransposeA then
			TCUDAContext.LaunchKernel2D(TCUDAKernelManager.MatMul_TranspA_Kernel, GridDimX, GridDimY, BlockDim,
				 BlockDim, Params)
		else
			// Launch the kernel with a 2D grid to perform the matrix multiplication
			TCUDAContext.LaunchKernel2D(TCUDAKernelManager.MatMul_Kernel, GridDimX, GridDimY, BlockDim, BlockDim, Params);
		//swKernel.Stop;
		//KernelTimeMs := swKernel.Elapsed.TotalMilliseconds;

		// --- Stage 5: Copy Result Back from GPU and Convert to Double ---

		// Copy the computed Single-precision result from Device (GPU) back to Host (CPU)
		//swTransfer := TStopwatch.StartNew;
		TCUDAContext.CopyDeviceToHost(@h_C[0], d_C, Length(h_C) * SizeOf(Single));
		//swTransfer.Stop;
		//TransferTimeMs := TransferTimeMs + swTransfer.Elapsed.TotalMilliseconds;

		// Track D2H transfer with tag
		RecordD2H(ttMatMulC, Length(h_C) * SizeOf(Single));

		// Convert the Single-precision result back to Double precision using the fast procedure.
		// The procedure only needs the input and output arrays, not the dimensions.
		ConvertFloatToDoubleFast(h_C, C_Data_Double);

		// Create the final TDoubleMatrix object and populate it with the converted data
		// The most efficient and correct way is to create an empty matrix and then
		// assign the data using the library's own optimized method.
		Result := TDoubleMatrix.Create; // Create an un-initialized matrix
		Result.AssignDyn(C_Data_Double, N, M); // Assign data and set dimensions (Width, Height)

		// Cache the result for potential reuse (DISABLED - unsafe for results)
		// C_Key := Pointer(Result);
		// if CanCache then
		// FGPUMatrixCache.AddOrSetValue(C_Key, d_C);

	finally
		// --- Stage 6: GPU Memory Cleanup ---

		// 1. Release A if it wasn't a cached weight
		if (d_A <> 0) and (not A_WasCached) then
		begin
			if Assigned(FMemoryPool) then
				FMemoryPool.ReleaseBuffer(d_A)
			else
				TCUDAContext.FreeDeviceMemory(d_A);
		end;

		// 2. Release B if it wasn't a cached weight
		if (d_B <> 0) and (not B_WasCached) then
		begin
			if Assigned(FMemoryPool) then
				FMemoryPool.ReleaseBuffer(d_B)
			else
				TCUDAContext.FreeDeviceMemory(d_B);
		end;

		// 3. Always release C (result) as we are not caching it
		// We explicitly disabled result caching to avoid aliasing issues.
		if (d_C <> 0) then
		begin
			if Assigned(FMemoryPool) then
				FMemoryPool.ReleaseBuffer(d_C)
			else
				TCUDAContext.FreeDeviceMemory(d_C);
		end;
	end;

	// Update statistics
	//FTransferStats.TransferTimeMs := FTransferStats.TransferTimeMs + TransferTimeMs;
	//FTransferStats.ComputeTimeMs := FTransferStats.ComputeTimeMs + KernelTimeMs;

	//swTotal.Stop;
	//UpdatePerformanceStat('MatMul_GPU', swTotal.Elapsed.TotalMilliseconds);
end;

class procedure TCUDAMath.CalibrateBlockSizes;
const
	TEST_BLOCK_SIZES: array [0 .. 3] of Integer = (8, 16, 32, 64);
var
	BlockSize: Integer;
	TestMatrix: TDoubleMatrix;
	BestTime, CurrentTime: Double;
	sw: TStopwatch;
	BestBlockSize: Integer;
begin
	WriteLn('=== Calibrating Block Sizes ===');

	TestMatrix := TDoubleMatrix.CreateRand(1024, 1024);
	try
		BestTime := MaxDouble;
		BestBlockSize := MATMUL_BLOCK_DIM;

		for BlockSize in TEST_BLOCK_SIZES do
		begin
			FConfig.MatMulBlockDim := BlockSize;

			// Warm-up
			MatMulCUDA(TestMatrix, TestMatrix, False).Free;

			// Benchmark
			sw := TStopwatch.StartNew;
			MatMulCUDA(TestMatrix, TestMatrix, False).Free;
			sw.Stop;
			CurrentTime := sw.Elapsed.TotalMilliseconds;

			WriteLn(Format('BlockSize %d: %.1f ms', [BlockSize, CurrentTime]));

			if CurrentTime < BestTime then
			begin
				BestTime := CurrentTime;
				BestBlockSize := BlockSize;
			end;
		end;

		FConfig.MatMulBlockDim := BestBlockSize;
		WriteLn(Format('Optimal block size: %d', [BestBlockSize]));

	finally
		TestMatrix.Free;
	end;
end;

class function TCUDAMath.MatMulCPU(const A, B: TDoubleMatrix; TransposeA: Boolean): TDoubleMatrix;
var
	sw: TStopwatch;
	A_T: TDoubleMatrix;
begin
	sw := TStopwatch.StartNew;
	// Use native MrMath
	if TransposeA then
	begin
		A_T := A.Transpose;
		try
			Result := A_T.Mult(B);
		finally
			A_T.Free;
		end;
	end
	else
		Result := A.Mult(B);
	sw.Stop;
	UpdatePerformanceStat('MatMul_CPU', sw.Elapsed.TotalMilliseconds);
end;

// Performs matrix multiplication A * B (or A^T * B) and stores result in pre-allocated Result matrix.
// This avoids allocating a new TDoubleMatrix for the result, which is critical for inner loops.
// Automatically chooses CPU or GPU backend based on FLOPs.
class procedure TCUDAMath.MatMulInto(const A, B, Result: TDoubleMatrix; TransposeA: Boolean);
var
	sw: TStopwatch;
	Rows, Cols, Inner: Integer;
begin
	if (A.Width = 0) or (A.Height = 0) or (B.Width = 0) or (B.Height = 0) then
		Exit;

	if TransposeA then
	begin
		Rows := A.Width;
		Inner := A.Height;
	end
	else
	begin
		Rows := A.Height;
		Inner := A.Width;
	end;
	Cols := B.Width;

	// Validate Result dimensions
	if (Result.Width <> Cols) or (Result.Height <> Rows) then
		raise Exception.Create(Format('MatMulInto: Result dimensions mismatch. Expected %dx%d, got %dx%d',
			 [Cols, Rows, Result.Width, Result.Height]));

	sw := TStopwatch.StartNew;

	// Decision Logic
	if ShouldUseCUDA_FLOPs(Rows, Cols, Inner) then
		MatMulCUDAInto(A, B, Result, TransposeA)
	else
		MatMulCPUInto(A, B, Result, TransposeA);

	sw.Stop;
	UpdatePerformanceStat('MatMulInto_Total', sw.Elapsed.TotalMilliseconds);
end;

class procedure TCUDAMath.MatMulCPUInto(const A, B, Result: TDoubleMatrix; TransposeA: Boolean);
var
	sw: TStopwatch;
begin
	sw := TStopwatch.StartNew;
	// Use native MrMath with our new overload
	if TransposeA then
		A.MultT1(B, Result)
	else
		A.Mult(B, Result);
	sw.Stop;
	UpdatePerformanceStat('MatMul_CPU', sw.Elapsed.TotalMilliseconds);
end;

class procedure TCUDAMath.MatMulCUDAInto(const A, B, Result: TDoubleMatrix; TransposeA: Boolean);
var
	h_A, h_B, h_C: TSingleDynArray;
	d_A, d_B, d_C: TCUdeviceptr;
	M, K, N: Cardinal;
	GridDimX, GridDimY, BlockDim: Cardinal;
	Params: array [0 .. 5] of Pointer;
	A_Data, B_Data: TDoubleDynArray;
	swTotal, swTransfer, swKernel: TStopwatch;
	TransferTimeMs, KernelTimeMs: Double;
	A_WasCached, B_WasCached: Boolean;
	A_Key, B_Key: Pointer;
	PIn: PSingle;
	POut: PDouble;
	i, Count: Integer;
begin
	swTotal := TStopwatch.StartNew;
	TransferTimeMs := 0;
	KernelTimeMs := 0;
	A_WasCached := False;
	B_WasCached := False;
	d_A := 0;
	d_B := 0;
	d_C := 0;

	// Cache disabled for now as per MatMulCUDA
	// CanCache := False;

	// Use Pointer(Mat) instead of StartElement for robust object identity
	A_Key := Pointer(A);
	B_Key := Pointer(B);

	if TransposeA then
	begin
		M := A.Width;
		K := A.Height;
	end
	else
	begin
		M := A.Height;
		K := A.Width;
	end;
	N := B.Width;

	// Allocate space for the result matrix on the host (CPU) - Single precision
	SetLength(h_C, M * N);

	try
		// --- Stage 1: Upload A ---
		if Assigned(FGPUMatrixCache) and FGPUMatrixCache.TryGetValue(A_Key, d_A) then
		begin
			A_WasCached := True;
			Inc(FGPUCacheHits);
		end
		else
		begin
			Inc(FGPUCacheMisses);
			A_Data := A.SubMatrix;
			ConvertDoubleToFloatFast(A_Data, h_A);

			if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
				d_A := FMemoryPool.GetBuffer(Length(h_A) * SizeOf(Single))
			else
				d_A := TCUDAContext.AllocateDeviceMemory(Length(h_A) * SizeOf(Single));

			swTransfer := TStopwatch.StartNew;
			TCUDAContext.CopyHostToDevice(d_A, @h_A[0], Length(h_A) * SizeOf(Single));
			swTransfer.Stop;
			TransferTimeMs := TransferTimeMs + swTransfer.Elapsed.TotalMilliseconds;
			RecordH2D(ttMatMulA, Length(h_A) * SizeOf(Single));
		end;

		// --- Stage 2: Upload B ---
		if Assigned(FGPUMatrixCache) and FGPUMatrixCache.TryGetValue(B_Key, d_B) then
		begin
			B_WasCached := True;
			Inc(FGPUCacheHits);
		end
		else
		begin
			Inc(FGPUCacheMisses);
			B_Data := B.SubMatrix;
			ConvertDoubleToFloatFast(B_Data, h_B);

			if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
				d_B := FMemoryPool.GetBuffer(Length(h_B) * SizeOf(Single))
			else
				d_B := TCUDAContext.AllocateDeviceMemory(Length(h_B) * SizeOf(Single));

			swTransfer := TStopwatch.StartNew;
			TCUDAContext.CopyHostToDevice(d_B, @h_B[0], Length(h_B) * SizeOf(Single));
			swTransfer.Stop;
			TransferTimeMs := TransferTimeMs + swTransfer.Elapsed.TotalMilliseconds;
			RecordH2D(ttMatMulB, Length(h_B) * SizeOf(Single));
		end;

		// --- Stage 3: Allocate Output (d_C) ---
		if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
			d_C := FMemoryPool.GetBuffer(Length(h_C) * SizeOf(Single))
		else
			d_C := TCUDAContext.AllocateDeviceMemory(Length(h_C) * SizeOf(Single));

		// --- Stage 4: Launch Kernel ---
		BlockDim := FConfig.MatMulBlockDim;
		GridDimX := (N + BlockDim - 1) div BlockDim;
		GridDimY := (M + BlockDim - 1) div BlockDim;

		Params[0] := @d_A;
		Params[1] := @d_B;
		Params[2] := @d_C;
		Params[3] := @M;
		Params[4] := @N;
		Params[5] := @K;

		swKernel := TStopwatch.StartNew;
		if TransposeA then
			TCUDAContext.LaunchKernel2D(TCUDAKernelManager.MatMul_TranspA_Kernel, GridDimX, GridDimY, BlockDim,
				 BlockDim, Params)
		else
			TCUDAContext.LaunchKernel2D(TCUDAKernelManager.MatMul_Kernel, GridDimX, GridDimY, BlockDim, BlockDim, Params);
		swKernel.Stop;
		KernelTimeMs := swKernel.Elapsed.TotalMilliseconds;

		// --- Stage 5: Copy Back and Convert ---
		swTransfer := TStopwatch.StartNew;
		TCUDAContext.CopyDeviceToHost(@h_C[0], d_C, Length(h_C) * SizeOf(Single));
		swTransfer.Stop;
		TransferTimeMs := TransferTimeMs + swTransfer.Elapsed.TotalMilliseconds;
		RecordD2H(ttMatMulC, Length(h_C) * SizeOf(Single));

		// Direct conversion to Result buffer (No intermediate Double alloc)
		PIn := @h_C[0];
		POut := Result.StartElement;
		Count := Length(h_C);
		for i := 0 to Count - 1 do
		begin
			POut^ := PIn^;
			Inc(PIn);
			Inc(POut);
		end;

	finally
		// --- Stage 6: Cleanup ---
		if (d_A <> 0) and (not A_WasCached) then
		begin
			if Assigned(FMemoryPool) then
				FMemoryPool.ReleaseBuffer(d_A)
			else
				TCUDAContext.FreeDeviceMemory(d_A);
		end;

		if (d_B <> 0) and (not B_WasCached) then
		begin
			if Assigned(FMemoryPool) then
				FMemoryPool.ReleaseBuffer(d_B)
			else
				TCUDAContext.FreeDeviceMemory(d_B);
		end;

		if (d_C <> 0) then
		begin
			if Assigned(FMemoryPool) then
				FMemoryPool.ReleaseBuffer(d_C)
			else
				TCUDAContext.FreeDeviceMemory(d_C);
		end;
	end;

	FTransferStats.TransferTimeMs := FTransferStats.TransferTimeMs + TransferTimeMs;
	FTransferStats.ComputeTimeMs := FTransferStats.ComputeTimeMs + KernelTimeMs;
	swTotal.Stop;
	UpdatePerformanceStat('MatMul_GPU', swTotal.Elapsed.TotalMilliseconds);
end;

class procedure TCUDAMath.CalibrateThresholds;
type
	TTestShape = record
		M, N, K: Integer;
		Desc: string;
	end;
const
	// Realistic transformer shapes: (M, N, K) for C[M,N] = A[M,K] * B[K,N]
	TEST_SHAPES: array [0 .. 6] of TTestShape = ((M: 128; N: 128; K: 128; Desc: 'Small square'), (M: 256; N: 256; K: 256;
		 Desc: 'Medium square'), (M: 384; N: 384; K: 96; Desc: 'Attn scores (Seq=384, HeadDim=96)'), (M: 384; N: 384;
		 K: 384; Desc: 'Attn weights (Seq=384)'), (M: 384; N: 3072; K: 768; Desc: 'FFN expand (Seq=384, 768->3072)'),
		 (M: 384; N: 768; K: 3072; Desc: 'FFN shrink (Seq=384, 3072->768)'), (M: 512; N: 512; K: 512;
		 Desc: 'Large square'));
var
	Shape: TTestShape;
	A, B: TDoubleMatrix;
	CPUTime, GPUTime: Double;
	StartTime: TDateTime;
	Speedup: Double;
	TestFLOPs, MinWinningFLOPs: Int64;
	i: Integer;
begin
	WriteLn('=== Calibrating CUDA Thresholds (FLOPs-based) ===');
//	FSilenceCacheLogs := True; // Silence "expected" misses during calibration
	try
		MinWinningFLOPs := High(Int64);

		for i := Low(TEST_SHAPES) to High(TEST_SHAPES) do
		begin
			Shape := TEST_SHAPES[i];
			// Real matmul FLOPs: 2*M*N*K, consistent with ShouldUseCUDA_FLOPs
			TestFLOPs := 2 * Int64(Shape.M) * Int64(Shape.N) * Int64(Shape.K);

			A := TDoubleMatrix.CreateRand(Shape.K, Shape.M);
			B := TDoubleMatrix.CreateRand(Shape.N, Shape.K);
			try
				CPUTime := TimeCPU(A, B);
				GPUTime := TimeGPU(A, B);

				if GPUTime > 0 then
					Speedup := CPUTime / GPUTime
				else if CPUTime > 0 then
					Speedup := 999.9
				else
					Speedup := 1.0;

				WriteLn(Format(' >> %s: %dx%dx%d (FLOPs=%.1fM) CPU=%.3fms GPU=%.3fms x%.2f', [Shape.Desc, Shape.M, Shape.N,
					 Shape.K, TestFLOPs / 1E6, CPUTime, GPUTime, Speedup]));

				// Track smallest FLOPs where GPU wins (add a small margin to reduce noise)
				if (GPUTime <= CPUTime * 0.95) then
					if TestFLOPs < MinWinningFLOPs then
						MinWinningFLOPs := TestFLOPs;

			finally
				A.Free;
				B.Free;
			end;
		end;

		// Set FLOPs threshold with 10% safety margin below smallest winning size
		if MinWinningFLOPs < High(Int64) then
			FConfig.MinFLOPs := Round(MinWinningFLOPs * 0.9)
		else
			FConfig.MinFLOPs := 100 * 1024 * 1024; // Safe default ~100M FLOPs (2*M*N*K)

		WriteLn(Format('Optimal FLOPs threshold: %.1fM (GPU used for ops >= this)', [FConfig.MinFLOPs / 1E6]));
		WriteLn('');
	except
		raise;
	end;
end;

class function TCUDAMath.GetCUDAInfo: string;
var
	Info: TCUDADeviceInfo;
begin
	if not TCUDAContext.IsCudaAvailable then
		Exit('CUDA Available: No');

	Info := TCUDAContext.GetDeviceInfo;

	Result := Format('CUDA Available: Yes' + sLineBreak + 'Device: %s' + sLineBreak + 'Compute Capability: %d.%d' +
		 sLineBreak + 'Driver Version: %d' + sLineBreak + 'Memory: %.2f/%.2f GB free' + sLineBreak + 'Multiprocessors: %d' +
		 sLineBreak + 'Max Threads/Block: %d' + sLineBreak + 'Warp Size: %d', [Info.DeviceName, Info.ComputeCapabilityMajor,
		 Info.ComputeCapabilityMinor, Info.DriverVersion, Info.FreeMemory / (1024 * 1024 * 1024),
		 Info.TotalMemory / (1024 * 1024 * 1024), Info.MultiProcessorCount, Info.MaxThreadsPerBlock, Info.WarpSize]);
end;

class function TCUDAMath.GetPerformanceStats: string;
var
	Stat: TPair<string, Double>;
	TotalTime: Double;
begin
	Result := 'Performance Statistics:' + sLineBreak;
	TotalTime := 0;

	for Stat in FPerformanceStats do
	begin
		Result := Result + Format('  %s: %.2f ms' + sLineBreak, [Stat.Key, Stat.Value]);
		TotalTime := TotalTime + Stat.Value;
	end;

	Result := Result + Format('Total Time: %.2f ms', [TotalTime]);
end;

class procedure TCUDAMath.UpdatePerformanceStat(const Operation: string; TimeMs: Double);
begin
	if FPerformanceStats.ContainsKey(Operation) then
		FPerformanceStats[Operation] := FPerformanceStats[Operation] + TimeMs
	else
		FPerformanceStats.Add(Operation, TimeMs);
end;

class function TCUDAMath.GetTransferStats: TCUDATransferStats;
begin
	Result := FTransferStats;
end;

class procedure TCUDAMath.ResetTransferStats;
begin
	FTransferStats.Reset;
	ResetTaggedStats;
end;

class function TCUDAMath.GetDiagnosticReport: string;
var
	FreeBytes, TotalBytes: SIZE_T;
	UsedGB, TotalGB: Double;
begin
	if TCUDAContext.IsCudaAvailable then
	begin
		TCUDAContext.GetDeviceMemoryInfo(FreeBytes, TotalBytes);
		UsedGB := (TotalBytes - FreeBytes) / 1E9;
		TotalGB := TotalBytes / 1E9;

		Result := Format('[GPU Diagnostics]'#13#10 + '  VRAM: %.2f / %.2f GB (%.1f%% used)'#13#10 +
			 '  Transfers: %d H2D, %d D2H'#13#10 + '  Data: %.2f MB H2D, %.2f MB D2H (%.2f MB total)'#13#10 +
			 '  Time: %.1f ms transfer, %.1f ms compute'#13#10 + '  Overhead: %.1f%% transfer overhead',
			 [UsedGB, TotalGB, (UsedGB / TotalGB) * 100, FTransferStats.HostToDeviceCount, FTransferStats.DeviceToHostCount,
			 FTransferStats.HostToDeviceBytes / 1E6, FTransferStats.DeviceToHostBytes / 1E6,
			 FTransferStats.GetTotalBytes / 1E6, FTransferStats.TransferTimeMs, FTransferStats.ComputeTimeMs,
			 FTransferStats.GetTransferOverhead]);
	end
	else
		Result := '[GPU Diagnostics] CUDA not available';
end;

class procedure TCUDAMath.RecordH2D(Tag: TTransferTag; Bytes: Int64);
begin
	FTaggedStats[Tag].AddH2D(Bytes);
	Inc(FTransferStats.HostToDeviceCount);
	Inc(FTransferStats.HostToDeviceBytes, Bytes);
end;

class procedure TCUDAMath.RecordD2H(Tag: TTransferTag; Bytes: Int64);
begin
	FTaggedStats[Tag].AddD2H(Bytes);
	Inc(FTransferStats.DeviceToHostCount);
	Inc(FTransferStats.DeviceToHostBytes, Bytes);
end;

class function TCUDAMath.GetTopTransferTags(N: Integer): string;
const
	TAG_NAMES: array [TTransferTag] of string = ('MatMulA', 'MatMulB', 'MatMulC', 'SoftmaxIn', 'SoftmaxOut',
		 'OptimizerGrad', 'OptimizerWeight', 'Activation', 'Other');
type
	TTagEntry = record
		Tag: TTransferTag;
		Bytes: Int64;
	end;
var
	Entries: array [TTransferTag] of TTagEntry;
	Tag: TTransferTag;
	i, j: Integer;
	Temp: TTagEntry;
	Line: string;
	TotalBytes: Int64;
	SharePct: Double;
begin
	TotalBytes := 0;

	// Collect all tags with their totals
	for Tag := Low(TTransferTag) to High(TTransferTag) do
	begin
		Entries[Tag].Tag := Tag;
		Entries[Tag].Bytes := FTaggedStats[Tag].TotalBytes;
		Inc(TotalBytes, Entries[Tag].Bytes);
	end;

	// Simple bubble sort by bytes descending (small array)
	for i := Ord(Low(TTransferTag)) to Ord(High(TTransferTag)) - 1 do
		for j := i + 1 to Ord(High(TTransferTag)) do
			if Entries[TTransferTag(j)].Bytes > Entries[TTransferTag(i)].Bytes then
			begin
				Temp := Entries[TTransferTag(i)];
				Entries[TTransferTag(i)] := Entries[TTransferTag(j)];
				Entries[TTransferTag(j)] := Temp;
			end;

	// Build result string
	Result := Format('[Top Transfer Tags by Bytes] (cumulative since last reset: %.2f MB)'#13#10,
		[TotalBytes / 1E6]);
	for i := Ord(Low(TTransferTag)) to Min(N - 1, Ord(High(TTransferTag))) do
	begin
		Tag := Entries[TTransferTag(i)].Tag;
		if FTaggedStats[Tag].TotalBytes > 0 then
		begin
			if TotalBytes > 0 then
				SharePct := (FTaggedStats[Tag].TotalBytes * 100.0) / TotalBytes
			else
				SharePct := 0.0;
			Line := Format('  %d. %s: %.2f MB (H2D: %d/%.2f MB, D2H: %d/%.2f MB)',
				 [i + 1, TAG_NAMES[Tag], FTaggedStats[Tag].TotalBytes / 1E6, FTaggedStats[Tag].H2DCount,
				 FTaggedStats[Tag].H2DBytes / 1E6, FTaggedStats[Tag].D2HCount, FTaggedStats[Tag].D2HBytes / 1E6]);
			Line := Line + Format(' | share=%.1f%%', [SharePct]);
			Result := Result + Line + #13#10;
		end;
	end;
end;

class procedure TCUDAMath.ResetTaggedStats;
var
	Tag: TTransferTag;
begin
	for Tag := Low(TTransferTag) to High(TTransferTag) do
		FTaggedStats[Tag].Reset;
end;

class function TCUDAMath.MatMulGPUDirect(d_A, d_B, d_C: TCUdeviceptr; M, N, K: Cardinal; TransposeA: Boolean): Boolean;
var
	GridDimX, GridDimY, BlockDim: Cardinal;
	Params: array [0 .. 5] of Pointer;
	swKernel: TStopwatch;
	KernelTimeMs: Double;
begin
	Result := False;

	if not TCUDAContext.IsCudaAvailable then
		Exit;

	if (M = 0) or (N = 0) or (K = 0) then
		Exit;

	try
		// 2D grid configuration
		BlockDim := FConfig.MatMulBlockDim;
		GridDimX := (N + BlockDim - 1) div BlockDim;
		GridDimY := (M + BlockDim - 1) div BlockDim;

		// Prepare kernel parameters
		Params[0] := @d_A;
		Params[1] := @d_B;
		Params[2] := @d_C;
		Params[3] := @M;
		Params[4] := @N;
		Params[5] := @K;

		// Launch kernel
		swKernel := TStopwatch.StartNew;
		if TransposeA then
			TCUDAContext.LaunchKernel2D(TCUDAKernelManager.MatMul_TranspA_Kernel, GridDimX, GridDimY, BlockDim,
				 BlockDim, Params)
		else
			TCUDAContext.LaunchKernel2D(TCUDAKernelManager.MatMul_Kernel, GridDimX, GridDimY, BlockDim, BlockDim, Params);
		swKernel.Stop;
		KernelTimeMs := swKernel.Elapsed.TotalMilliseconds;

		// Update compute time (no transfers in GPU-direct mode)
		FTransferStats.ComputeTimeMs := FTransferStats.ComputeTimeMs + KernelTimeMs;

		Result := True;
	except
		on E: Exception do
		begin
			WriteLn(Format('[MatMulGPUDirect] Error: %s', [E.Message]));
			Result := False;
		end;
	end;
end;

class function TCUDAMath.SoftmaxRowGPUDirect(d_In, d_Out: TCUdeviceptr; Rows, Cols: Integer;
	 Temperature: Single): Boolean;
var
	Params: array [0 .. 4] of Pointer;
	BlockDim, GridDimX: Cardinal;
	SharedMemBytes: Cardinal;
	swKernel: TStopwatch;
	KernelTimeMs: Double;
	TotalElems: Int64;
begin
	Result := False;

	if not TCUDAContext.IsCudaAvailable then
		Exit;

	if (Rows = 0) or (Cols = 0) then
		Exit;

	// Kernel indexing uses 32-bit signed int: logits[row * cols + j]
	TotalElems := Int64(Rows) * Int64(Cols);
	if (TotalElems <= 0) or (TotalElems > High(Integer)) then
	begin
		if FConfig.DispatchLog then
			WriteLn(Format('[SoftmaxRowGPUDirect] Size too large: rows=%d cols=%d', [Rows, Cols]));
		Exit;
	end;

	try
		// Prepare kernel launch
		BlockDim := 128;
		GridDimX := Rows;
		SharedMemBytes := BlockDim * SizeOf(Single);

		Params[0] := @d_In;
		Params[1] := @d_Out;
		Params[2] := @Rows;
		Params[3] := @Cols;
		Params[4] := @Temperature;

		// Launch kernel
		swKernel := TStopwatch.StartNew;
		TCUDAContext.LaunchKernel1D(TCUDAKernelManager.SoftmaxRow_Temp_Kernel, GridDimX, BlockDim, Params, SharedMemBytes);
		swKernel.Stop;
		KernelTimeMs := swKernel.Elapsed.TotalMilliseconds;

		// Update compute time
		FTransferStats.ComputeTimeMs := FTransferStats.ComputeTimeMs + KernelTimeMs;

		Result := True;
	except
		on E: Exception do
		begin
			if FConfig.DispatchLog then
				WriteLn(Format('[SoftmaxRowGPUDirect] Error: %s', [E.Message]));
			Result := False;
		end;
	end;
end;

class function TCUDAMath.SoftmaxBackwardRowGPU(const d_Softmax, d_GradOutput: TDeviceMatrix;
	out d_GradInput: TDeviceMatrix): Boolean;
var
	Params: array [0 .. 4] of Pointer;
	BlockDim, GridDimX: Cardinal;
	SharedMemBytes: Cardinal;
	Rows, Cols: Integer;
	swKernel: TStopwatch;
	KernelTimeMs: Double;
begin
	Result := False;
	d_GradInput := TDeviceMatrix.Empty;

	if not TCUDAContext.IsCudaAvailable then
		Exit;
	if (not d_Softmax.IsValid) or (not d_GradOutput.IsValid) then
		Exit;
	if (d_Softmax.Width <> d_GradOutput.Width) or (d_Softmax.Height <> d_GradOutput.Height) then
		Exit;

	Rows := d_Softmax.Height;
	Cols := d_Softmax.Width;
	if (Rows = 0) or (Cols = 0) then
		Exit;

	d_GradInput.Width := d_Softmax.Width;
	d_GradInput.Height := d_Softmax.Height;
	d_GradInput.ElementSize := SizeOf(Single);
	if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
		d_GradInput.d_Ptr := FMemoryPool.GetBuffer(d_GradInput.ByteSize)
	else
		d_GradInput.d_Ptr := TCUDAContext.AllocateDeviceMemory(d_GradInput.ByteSize);

	try
		BlockDim := 256;
		GridDimX := Rows;
		SharedMemBytes := BlockDim * SizeOf(Single);

		Params[0] := @d_Softmax.d_Ptr;
		Params[1] := @d_GradOutput.d_Ptr;
		Params[2] := @d_GradInput.d_Ptr;
		Params[3] := @Rows;
		Params[4] := @Cols;

		swKernel := TStopwatch.StartNew;
		TCUDAContext.LaunchKernel1D(TCUDAKernelManager.SoftmaxBackward_Kernel, GridDimX, BlockDim, Params, SharedMemBytes);
		swKernel.Stop;
		KernelTimeMs := swKernel.Elapsed.TotalMilliseconds;

		FTransferStats.ComputeTimeMs := FTransferStats.ComputeTimeMs + KernelTimeMs;
		Result := True;
	except
		on E: Exception do
		begin
			WriteLn(Format('[SoftmaxBackwardRowGPU] Error: %s', [E.Message]));
			if d_GradInput.d_Ptr <> 0 then
			begin
				if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
					FMemoryPool.ReleaseBuffer(d_GradInput.d_Ptr)
				else
					TCUDAContext.FreeDeviceMemory(d_GradInput.d_Ptr);
			end;
			d_GradInput := TDeviceMatrix.Empty;
		end;
	end;
end;

class function TCUDAMath.CrossEntropyLossGradGPU(const d_Logits: TDeviceMatrix; const Targets: TArray<Integer>;
	out d_Grad: TDeviceMatrix; out Loss: Double): Boolean;
var
	d_Targets: TCUdeviceptr;
	d_Loss: TCUdeviceptr;
	h_Loss: TArray<Single>;
	Params: array [0 .. 4] of Pointer;
	BlockDim, GridDim: Cardinal;
	Rows, Cols, FullRows: Integer;
	ActiveElems, FullElems: Integer;
	ActiveElems64, FullElems64: Int64;
	TargetBytes, LossBytes, GradBytes: SIZE_T;
	SumLoss: Double;
begin
	Result := False;
	Loss := 0.0;
	d_Grad := TDeviceMatrix.Empty;
	d_Targets := 0;
	d_Loss := 0;

	if not TCUDAContext.IsCudaAvailable then
		Exit;
	if not d_Logits.IsValid then
		Exit;

	Rows := Length(Targets);
	if Rows <= 0 then
		Exit;
	if d_Logits.Width > Cardinal(MaxInt) then
	begin
		WriteLn(Format('[CrossEntropyLossGradGPU] Error: logits width too large: %d', [d_Logits.Width]));
		Exit;
	end;
	Cols := Integer(d_Logits.Width);
	if Cols <= 0 then
		Exit;
	if d_Logits.Height > Cardinal(MaxInt) then
	begin
		WriteLn(Format('[CrossEntropyLossGradGPU] Error: logits height too large: %d', [d_Logits.Height]));
		Exit;
	end;
	FullRows := Integer(d_Logits.Height);
	if Rows > FullRows then
		Exit;

	TargetBytes := SIZE_T(Rows) * SizeOf(Integer);
	LossBytes := SIZE_T(Rows) * SizeOf(Single);
	ActiveElems64 := Int64(Rows) * Int64(Cols);
	FullElems64 := Int64(FullRows) * Int64(Cols);
	if (ActiveElems64 <= 0) or (FullElems64 <= 0) then
		Exit;
	if (ActiveElems64 > MaxInt) or (FullElems64 > MaxInt) then
	begin
		WriteLn(Format('[CrossEntropyLossGradGPU] Error: Rows*Cols too large: rows=%d cols=%d (active=%d full=%d)',
			[Rows, Cols, ActiveElems64, FullElems64]));
		Exit;
	end;
	ActiveElems := Integer(ActiveElems64);
	FullElems := Integer(FullElems64);
	GradBytes := SIZE_T(FullElems64) * SizeOf(Single);

	try
		// Allocate targets on GPU
		if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
			d_Targets := FMemoryPool.GetBuffer(TargetBytes)
		else
			d_Targets := TCUDAContext.AllocateDeviceMemory(TargetBytes);
		TCUDAContext.CopyHostToDevice(d_Targets, @Targets[0], TargetBytes);
		RecordH2D(ttOther, TargetBytes);

		// Allocate loss buffer on GPU
		if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
			d_Loss := FMemoryPool.GetBuffer(LossBytes)
		else
			d_Loss := TCUDAContext.AllocateDeviceMemory(LossBytes);

		// Allocate grad buffer on GPU
		d_Grad.Width := Cols;
		d_Grad.Height := FullRows;
		d_Grad.ElementSize := SizeOf(Single);
		if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
			d_Grad.d_Ptr := FMemoryPool.GetBuffer(GradBytes)
		else
			d_Grad.d_Ptr := TCUDAContext.AllocateDeviceMemory(GradBytes);
		// Zero entire grad buffer (padding rows must be 0)
		if FullElems > 0 then
			TCUDAContext.MemSetD32(d_Grad.d_Ptr, 0, FullElems);

		// Forward loss kernel (per-row loss)
		BlockDim := 256;
		GridDim := (Rows + BlockDim - 1) div BlockDim;
		Params[0] := @d_Logits.d_Ptr;
		Params[1] := @d_Targets;
		Params[2] := @d_Loss;
		Params[3] := @Rows;
		Params[4] := @Cols;
		TCUDAContext.LaunchKernel1D(TCUDAKernelManager.CrossEntropyForward_Kernel, GridDim, BlockDim, Params, 0);

		// Backward kernel (dLogits)
		BlockDim := 256;
		GridDim := (Cardinal(ActiveElems) + BlockDim - 1) div BlockDim;
		Params[0] := @d_Logits.d_Ptr;
		Params[1] := @d_Targets;
		Params[2] := @d_Grad.d_Ptr;
		Params[3] := @Rows;
		Params[4] := @Cols;
		TCUDAContext.LaunchKernel1D(TCUDAKernelManager.CrossEntropyBackward_Kernel, GridDim, BlockDim, Params, 0);

		// Normalize gradients by number of tokens to match CPU behavior
		if Rows > 0 then
			ScaleInplaceGPU(d_Grad.d_Ptr, ActiveElems, 1.0 / Rows);

		// Download loss vector
		SetLength(h_Loss, Rows);
		TCUDAContext.CopyDeviceToHost(@h_Loss[0], d_Loss, LossBytes);
		RecordD2H(ttOther, LossBytes);
		SumLoss := 0.0;
		for var i := 0 to Rows - 1 do
			SumLoss := SumLoss + h_Loss[i];
		Loss := SumLoss / Max(1, Rows);

		Result := True;
	except
		on E: Exception do
		begin
			WriteLn(Format('[CrossEntropyLossGradGPU] Error: %s', [E.Message]));
			Result := False;
		end;
	end;

	// Cleanup (keep d_Grad if successful)
	if d_Targets <> 0 then
	begin
		if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
			FMemoryPool.ReleaseBuffer(d_Targets)
		else
			TCUDAContext.FreeDeviceMemory(d_Targets);
	end;
	if d_Loss <> 0 then
	begin
		if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
			FMemoryPool.ReleaseBuffer(d_Loss)
		else
			TCUDAContext.FreeDeviceMemory(d_Loss);
	end;

	if not Result then
	begin
		if d_Grad.IsValid then
			FreeDeviceMatrix(d_Grad);
		d_Grad := TDeviceMatrix.Empty;
	end;
end;

{ ============================================================================
	Phase 2: GPU-Resident Tensor Operations
	============================================================================ }

class function TCUDAMath.MatMulCUDA_ToDevice(const A, B: TDoubleMatrix; TransposeA: Boolean;
	 out ResultGPU: TGPUTensor): Boolean;
var
	h_A, h_B: TSingleDynArray;
	d_A, d_B, d_C: TCUdeviceptr;
	M, K, N: Cardinal;
	GridDimX, GridDimY, BlockDim: Cardinal;
	Params: array [0 .. 5] of Pointer;
	A_Data, B_Data: TDoubleDynArray;
	A_Key, B_Key: Pointer;
	A_WasCached, B_WasCached: Boolean;
	CanCache: Boolean;
	swTransfer: TStopwatch;
	TransferTimeMs: Double;
	SizeBytes: SIZE_T;
	Bytes64: UInt64;
begin
	Result := False;
	ResultGPU := TGPUTensor.Empty;
	d_A := 0;
	d_B := 0;
	d_C := 0;
	A_WasCached := False;
	B_WasCached := False;
	TransferTimeMs := 0;
	CanCache := True; // ENABLED for testing as requested by user

	if not TCUDAContext.IsCudaAvailable then
		Exit;

	// Get dimensions
	if TransposeA then
	begin
		M := A.Width;
		K := A.Height;
	end
	else
	begin
		M := A.Height;
		K := A.Width;
	end;
	N := B.Width;

	if (M = 0) or (K = 0) or (N = 0) then
		Exit;
	// Kernels use signed int indexing for M/N/K
	if (M > Cardinal(High(Integer))) or (N > Cardinal(High(Integer))) or (K > Cardinal(High(Integer))) then
		Exit;

	// Use Pointer(Mat) instead of StartElement for robust object identity
	A_Key := Pointer(A);
	B_Key := Pointer(B);

	try
		// Check cache for A
		if Assigned(FGPUMatrixCache) and FGPUMatrixCache.TryGetValue(A_Key, d_A) then
		begin
			A_WasCached := True;
			Inc(FGPUCacheHits);
			if not IsWeightRegistered(A) then
				WriteLn(Format('[GPU Cache] HIT  ptr=%p dim=%dx%d', [A_Key, A.Width, A.Height]));
		end
		else
		begin
			Inc(FGPUCacheMisses);
			if not IsWeightRegistered(A) then
				WriteLn(Format('[GPU Cache] MISS ptr=%p dim=%dx%d (re-uploading!)', [A_Key, A.Width, A.Height]));

			A_Data := A.SubMatrix;
			ConvertDoubleToFloatFast(A_Data, h_A);

			if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
				d_A := FMemoryPool.GetBuffer(Length(h_A) * SizeOf(Single))
			else
				d_A := TCUDAContext.AllocateDeviceMemory(Length(h_A) * SizeOf(Single));

			swTransfer := TStopwatch.StartNew;
			TCUDAContext.CopyHostToDevice(d_A, @h_A[0], Length(h_A) * SizeOf(Single));
			swTransfer.Stop;
			TransferTimeMs := TransferTimeMs + swTransfer.Elapsed.TotalMilliseconds;
			RecordH2D(ttMatMulA, Length(h_A) * SizeOf(Single));
		end;

		// Check cache for B
		if Assigned(FGPUMatrixCache) and FGPUMatrixCache.TryGetValue(B_Key, d_B) then
		begin
			B_WasCached := True;
			Inc(FGPUCacheHits);
			if not IsWeightRegistered(B) then
				WriteLn(Format('[GPU Cache] HIT  ptr=%p dim=%dx%d', [B_Key, B.Width, B.Height]));
		end
		else
		begin
			Inc(FGPUCacheMisses);
			if not IsWeightRegistered(B) then
				WriteLn(Format('[GPU Cache] MISS ptr=%p dim=%dx%d (re-uploading!)', [B_Key, B.Width, B.Height]));

			B_Data := B.SubMatrix;
			ConvertDoubleToFloatFast(B_Data, h_B);

			if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
				d_B := FMemoryPool.GetBuffer(Length(h_B) * SizeOf(Single))
			else
				d_B := TCUDAContext.AllocateDeviceMemory(Length(h_B) * SizeOf(Single));

			swTransfer := TStopwatch.StartNew;
			TCUDAContext.CopyHostToDevice(d_B, @h_B[0], Length(h_B) * SizeOf(Single));
			swTransfer.Stop;
			TransferTimeMs := TransferTimeMs + swTransfer.Elapsed.TotalMilliseconds;
			RecordH2D(ttMatMulB, Length(h_B) * SizeOf(Single));
		end;

		// Allocate output on GPU (stays there!)
		if (UInt64(M) <> 0) and (UInt64(N) > (High(UInt64) div UInt64(M))) then
			Exit;
		Bytes64 := UInt64(M) * UInt64(N) * UInt64(SizeOf(Single));
		if (Bytes64 = 0) or (Bytes64 > UInt64(High(SIZE_T))) then
			Exit;
		SizeBytes := SIZE_T(Bytes64);
		if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
			d_C := FMemoryPool.GetBuffer(SizeBytes)
		else
			d_C := TCUDAContext.AllocateDeviceMemory(SizeBytes);

		// Launch kernel
		BlockDim := FConfig.MatMulBlockDim;
		GridDimX := (N + BlockDim - 1) div BlockDim;
		GridDimY := (M + BlockDim - 1) div BlockDim;

		Params[0] := @d_A;
		Params[1] := @d_B;
		Params[2] := @d_C;
		Params[3] := @M;
		Params[4] := @N;
		Params[5] := @K;

		if TransposeA then
			TCUDAContext.LaunchKernel2D(TCUDAKernelManager.MatMul_TranspA_Kernel, GridDimX, GridDimY, BlockDim,
				 BlockDim, Params)
		else
			TCUDAContext.LaunchKernel2D(TCUDAKernelManager.MatMul_Kernel, GridDimX, GridDimY, BlockDim, BlockDim, Params);

		// Set output tensor (NO D2H copy!)
		ResultGPU.d_Ptr := d_C;
		ResultGPU.Width := N;
		ResultGPU.Height := M;
		ResultGPU.ElementSize := SizeOf(Single);

		Result := True;

		// Update stats
		FTransferStats.TransferTimeMs := FTransferStats.TransferTimeMs + TransferTimeMs;

	finally
		// Cleanup non-cached inputs
		if (d_A <> 0) and (not A_WasCached) then
		begin
			if Assigned(FMemoryPool) then
				FMemoryPool.ReleaseBuffer(d_A)
			else
				TCUDAContext.FreeDeviceMemory(d_A);
		end;

		if (d_B <> 0) and (not B_WasCached) then
		begin
			if Assigned(FMemoryPool) then
				FMemoryPool.ReleaseBuffer(d_B)
			else
				TCUDAContext.FreeDeviceMemory(d_B);
		end;
		// NOTE: d_C is NOT freed - caller owns it via ResultGPU
	end;
end;

class function TCUDAMath.MatMulDevice_ToDevice(const A, B: TGPUTensor; TransposeA: Boolean;
	 out ResultGPU: TGPUTensor): Boolean;
var
	M, K, N: Cardinal;
	d_C: TCUdeviceptr;
	GridDimX, GridDimY, BlockDim: Cardinal;
	Params: array [0 .. 5] of Pointer;
	SizeBytes: SIZE_T;
	Bytes64: UInt64;
begin
	Result := False;
	ResultGPU := TGPUTensor.Empty;

	if not TCUDAContext.IsCudaAvailable then
		Exit;

	if (not A.IsValid) or (not B.IsValid) then
		Exit;

	// Get dimensions: C[M,N] = A[M,K] * B[K,N]
	if TransposeA then
	begin
		// A is [K x M], transposed to [M x K]
		M := A.Width;
		K := A.Height;
	end
	else
	begin
		M := A.Height;
		K := A.Width;
	end;
	N := B.Width;

	if (M = 0) or (K = 0) or (N = 0) then
		Exit;
	// Kernels use signed int indexing for M/N/K
	if (M > Cardinal(High(Integer))) or (N > Cardinal(High(Integer))) or (K > Cardinal(High(Integer))) then
		Exit;

	// Allocate output
	if (UInt64(M) <> 0) and (UInt64(N) > (High(UInt64) div UInt64(M))) then
		Exit;
	Bytes64 := UInt64(M) * UInt64(N) * UInt64(SizeOf(Single));
	if (Bytes64 = 0) or (Bytes64 > UInt64(High(SIZE_T))) then
		Exit;
	SizeBytes := SIZE_T(Bytes64);
	if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
		d_C := FMemoryPool.GetBuffer(SizeBytes)
	else
		d_C := TCUDAContext.AllocateDeviceMemory(SizeBytes);

	try
		// Launch kernel
		BlockDim := FConfig.MatMulBlockDim;
		GridDimX := (N + BlockDim - 1) div BlockDim;
		GridDimY := (M + BlockDim - 1) div BlockDim;

		Params[0] := @A.d_Ptr;
		Params[1] := @B.d_Ptr;
		Params[2] := @d_C;
		Params[3] := @M;
		Params[4] := @N;
		Params[5] := @K;

		if TransposeA then
			TCUDAContext.LaunchKernel2D(TCUDAKernelManager.MatMul_TranspA_Kernel, GridDimX, GridDimY, BlockDim,
				 BlockDim, Params)
		else
			TCUDAContext.LaunchKernel2D(TCUDAKernelManager.MatMul_Kernel, GridDimX, GridDimY, BlockDim, BlockDim, Params);

		ResultGPU.d_Ptr := d_C;
		ResultGPU.Width := N;
		ResultGPU.Height := M;
		ResultGPU.ElementSize := SizeOf(Single);

		Result := True;
	except
		on E: Exception do
		begin
			if d_C <> 0 then
			begin
				if Assigned(FMemoryPool) then
					FMemoryPool.ReleaseBuffer(d_C)
				else
					TCUDAContext.FreeDeviceMemory(d_C);
			end;
			WriteLn(Format('[MatMulDevice_ToDevice] Error: %s', [E.Message]));
		end;
	end;
end;

class function TCUDAMath.GPUTensorToMatrix(const GPUTensor: TGPUTensor): TDoubleMatrix;
var
	h_Single: TSingleDynArray;
	h_Double: TDoubleDynArray;
	swTransfer: TStopwatch;
begin
	Result := nil;

	if not GPUTensor.IsValid then
		Exit;

	// Download from GPU
	SetLength(h_Single, GPUTensor.Width * GPUTensor.Height);
	swTransfer := TStopwatch.StartNew;
	TCUDAContext.CopyDeviceToHost(@h_Single[0], GPUTensor.d_Ptr, GPUTensor.ByteSize);
	swTransfer.Stop;
	FTransferStats.TransferTimeMs := FTransferStats.TransferTimeMs + swTransfer.Elapsed.TotalMilliseconds;

	// Track D2H
	// Generic device->host tensor download (not necessarily a MatMul result)
	RecordD2H(ttOther, GPUTensor.ByteSize);

	// Convert Single -> Double
	ConvertFloatToDoubleFast(h_Single, h_Double);

	// Create matrix
	Result := TDoubleMatrix.Create;
	Result.AssignDyn(h_Double, GPUTensor.Width, GPUTensor.Height);
end;

class procedure TCUDAMath.FreeGPUTensor(var GPUTensor: TGPUTensor);
begin
	// TGPUTensor is now an alias for TDeviceMatrix
	FreeDeviceMatrix(GPUTensor);
end;

class function TCUDAMath.GELUInplace(var GPUTensor: TGPUTensor): Boolean;
var
	Size: Integer;
	BlockDim, GridDim: Cardinal;
	Params: array [0 .. 1] of Pointer;
begin
	Result := False;

	if not TCUDAContext.IsCudaAvailable then
		Exit;

	if not GPUTensor.IsValid then
		Exit;

	Size := GPUTensor.Width * GPUTensor.Height;
	BlockDim := 256;
	GridDim := (Size + BlockDim - 1) div BlockDim;

	Params[0] := @GPUTensor.d_Ptr;
	Params[1] := @Size;

	try
		TCUDAContext.LaunchKernel1D(TCUDAKernelManager.GELU_Kernel, GridDim, BlockDim, Params);
		Result := True;
	except
		on E: Exception do
			WriteLn(Format('[GELUInplace] Error: %s', [E.Message]));
	end;
end;

class function TCUDAMath.GELUBackwardGPU(const d_Grad, d_PreActivation: TGPUTensor;
	 out d_GradInput: TGPUTensor): Boolean;
var
	Size: Integer;
	BlockDim, GridDim: Cardinal;
	Params: array [0 .. 3] of Pointer;
	d_Out: TCUdeviceptr;
begin
	Result := False;
	d_GradInput := TGPUTensor.Empty;

	if not TCUDAContext.IsCudaAvailable then
		Exit;

	if (not d_Grad.IsValid) or (not d_PreActivation.IsValid) then
		Exit;

	if (d_Grad.Width <> d_PreActivation.Width) or (d_Grad.Height <> d_PreActivation.Height) then
		Exit;

	Size := d_Grad.Width * d_Grad.Height;

	// Allocate output
	if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
		d_Out := FMemoryPool.GetBuffer(Size * SizeOf(Single))
	else
		d_Out := TCUDAContext.AllocateDeviceMemory(Size * SizeOf(Single));

	BlockDim := 256;
	GridDim := (Size + BlockDim - 1) div BlockDim;

	Params[0] := @d_Grad.d_Ptr;
	Params[1] := @d_PreActivation.d_Ptr;
	Params[2] := @d_Out;
	Params[3] := @Size;

	try
		TCUDAContext.LaunchKernel1D(TCUDAKernelManager.GELUBackward_Kernel, GridDim, BlockDim, Params);

		d_GradInput.d_Ptr := d_Out;
		d_GradInput.Width := d_Grad.Width;
		d_GradInput.Height := d_Grad.Height;
		d_GradInput.ElementSize := SizeOf(Single);

		Result := True;
	except
		on E: Exception do
		begin
			if d_Out <> 0 then
			begin
				if Assigned(FMemoryPool) then
					FMemoryPool.ReleaseBuffer(d_Out)
				else
					TCUDAContext.FreeDeviceMemory(d_Out);
			end;
			WriteLn(Format('[GELUBackwardGPU] Error: %s', [E.Message]));
		end;
	end;
end;

class function TCUDAMath.AddBiasRowGPU(var GPUTensor: TGPUTensor; const d_Bias: TCUdeviceptr): Boolean;
var
	Rows, Cols: Integer;
	BlockDimX, BlockDimY, GridDimX, GridDimY: Cardinal;
	Params: array [0 .. 3] of Pointer;
begin
	Result := False;

	if not TCUDAContext.IsCudaAvailable then
		Exit;

	if (not GPUTensor.IsValid) or (d_Bias = 0) then
		Exit;

	Rows := GPUTensor.Height;
	Cols := GPUTensor.Width;

	BlockDimX := 16;
	BlockDimY := 16;
	GridDimX := (Cols + BlockDimX - 1) div BlockDimX;
	GridDimY := (Rows + BlockDimY - 1) div BlockDimY;

	Params[0] := @GPUTensor.d_Ptr;
	Params[1] := @d_Bias;
	Params[2] := @Rows;
	Params[3] := @Cols;

	try
		TCUDAContext.LaunchKernel2D(TCUDAKernelManager.AddBiasRow_Kernel, GridDimX, GridDimY, BlockDimX, BlockDimY, Params);
		Result := True;
	except
		on E: Exception do
			WriteLn(Format('[AddBiasRowGPU] Error: %s', [E.Message]));
	end;
end;

class function TCUDAMath.MatrixToGPUTensor(const Mat: TDoubleMatrix; out GPUTensor: TGPUTensor): Boolean;
var
	h_Data: TSingleDynArray;
	MatData: TDoubleDynArray;
	ByteSize: SIZE_T;
begin
	Result := False;
	GPUTensor := TGPUTensor.Empty;

	if not TCUDAContext.IsCudaAvailable then
		Exit;

	if (Mat = nil) or (Mat.Width = 0) or (Mat.Height = 0) then
		Exit;

	// Convert Double -> Single
	MatData := Mat.SubMatrix;
	ConvertDoubleToFloatFast(MatData, h_Data);

	ByteSize := Length(h_Data) * SizeOf(Single);

	// Allocate GPU memory
	if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
		GPUTensor.d_Ptr := FMemoryPool.GetBuffer(ByteSize)
	else
		GPUTensor.d_Ptr := TCUDAContext.AllocateDeviceMemory(ByteSize);

	// Upload
	TCUDAContext.CopyHostToDevice(GPUTensor.d_Ptr, @h_Data[0], ByteSize);

	GPUTensor.Width := Mat.Width;
	GPUTensor.Height := Mat.Height;
	GPUTensor.ElementSize := SizeOf(Single);

	RecordH2D(ttActivation, ByteSize);

	Result := True;
end;

class function TCUDAMath.MatrixToDeviceMatrix(const Mat: TDoubleMatrix; out DevMat: TDeviceMatrix): Boolean;
var
	h_Mat: TSingleDynArray;
	d_Ptr: TCUdeviceptr;
	MatData: TDoubleDynArray;
	MatKey: Pointer;
	WasCached: Boolean;
	ByteSize: SIZE_T;
begin
	Result := False;
	DevMat := TDeviceMatrix.Empty;
	d_Ptr := 0;
	WasCached := False;

	if not TCUDAContext.IsCudaAvailable then
		Exit;

	if (Mat.Width = 0) or (Mat.Height = 0) then
		Exit;

	// Use Pointer(Mat) instead of StartElement for robust object identity
	MatKey := Pointer(Mat);

	try
		// Check cache first (only weights should be pre-registered via RegisterWeight)
		// This function does NOT add to cache - use RegisterWeight for persistent weights
		if Assigned(FGPUMatrixCache) and FGPUMatrixCache.TryGetValue(MatKey, d_Ptr) then
		begin
			WasCached := True;
			Inc(FGPUCacheHits);
		end
		else
		begin
			Inc(FGPUCacheMisses);
			// Convert Double -> Single
			MatData := Mat.SubMatrix;
			ConvertDoubleToFloatFast(MatData, h_Mat);
			ByteSize := Length(h_Mat) * SizeOf(Single);

			// Allocate
			if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
				d_Ptr := FMemoryPool.GetBuffer(ByteSize)
			else
				d_Ptr := TCUDAContext.AllocateDeviceMemory(ByteSize);

			// Upload
			TCUDAContext.CopyHostToDevice(d_Ptr, @h_Mat[0], ByteSize);
			RecordH2D(ttActivation, ByteSize);

			// NOTE: We do NOT cache here. Only RegisterWeight should add to cache.
			// This prevents accidental caching of activations.
		end;

		DevMat.d_Ptr := d_Ptr;
		DevMat.Width := Mat.Width;
		DevMat.Height := Mat.Height;
		DevMat.ElementSize := SizeOf(Single);

		Result := True;
	except
		on E: Exception do
		begin
			if (d_Ptr <> 0) and (not WasCached) then
			begin
				if Assigned(FMemoryPool) then
					FMemoryPool.ReleaseBuffer(d_Ptr)
				else
					TCUDAContext.FreeDeviceMemory(d_Ptr);
			end;
			WriteLn(Format('[MatrixToDeviceMatrix] Error: %s', [E.Message]));
		end;
	end;
end;

class function TCUDAMath.MatMulGPUWithCachedB(const d_A: TGPUTensor; const B: TDoubleMatrix; TransposeA: Boolean;
	 out ResultGPU: TGPUTensor): Boolean;
var
	h_B: TSingleDynArray;
	d_B, d_C: TCUdeviceptr;
	M, K, N: Cardinal;
	GridDimX, GridDimY, BlockDim: Cardinal;
	Params: array [0 .. 5] of Pointer;
	B_Data: TDoubleDynArray;
	B_Key: Pointer;
	B_WasCached: Boolean;
	SizeBytes: SIZE_T;
	Bytes64: UInt64;
begin
	Result := False;
	ResultGPU := TGPUTensor.Empty;
	d_B := 0;
	d_C := 0;
	B_WasCached := False;

	if not TCUDAContext.IsCudaAvailable then
		Exit;

	if not d_A.IsValid then
		Exit;

	// Get dimensions from A (on GPU) and B
	if TransposeA then
	begin
		M := d_A.Width;
		K := d_A.Height;
	end
	else
	begin
		M := d_A.Height;
		K := d_A.Width;
	end;
	N := B.Width;

	if (M = 0) or (K = 0) or (N = 0) then
		Exit;
	// Kernels use signed int indexing for M/N/K
	if (M > Cardinal(High(Integer))) or (N > Cardinal(High(Integer))) or (K > Cardinal(High(Integer))) then
		Exit;

	// Use Pointer(Mat) instead of StartElement for robust object identity
	B_Key := Pointer(B);

	try
		// Check cache for B (weights)
		if Assigned(FGPUMatrixCache) and FGPUMatrixCache.TryGetValue(B_Key, d_B) then
		begin
			B_WasCached := True;
			Inc(FGPUCacheHits);
		end
		else
		begin
			Inc(FGPUCacheMisses);
			B_Data := B.SubMatrix;
			ConvertDoubleToFloatFast(B_Data, h_B);

			if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
				d_B := FMemoryPool.GetBuffer(Length(h_B) * SizeOf(Single))
			else
				d_B := TCUDAContext.AllocateDeviceMemory(Length(h_B) * SizeOf(Single));

			TCUDAContext.CopyHostToDevice(d_B, @h_B[0], Length(h_B) * SizeOf(Single));
			RecordH2D(ttMatMulB, Length(h_B) * SizeOf(Single));
		end;

		// Allocate output on GPU
		if (UInt64(M) <> 0) and (UInt64(N) > (High(UInt64) div UInt64(M))) then
			Exit;
		Bytes64 := UInt64(M) * UInt64(N) * UInt64(SizeOf(Single));
		if (Bytes64 = 0) or (Bytes64 > UInt64(High(SIZE_T))) then
			Exit;
		SizeBytes := SIZE_T(Bytes64);
		if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
			d_C := FMemoryPool.GetBuffer(SizeBytes)
		else
			d_C := TCUDAContext.AllocateDeviceMemory(SizeBytes);

		// Launch kernel
		BlockDim := FConfig.MatMulBlockDim;
		GridDimX := (N + BlockDim - 1) div BlockDim;
		GridDimY := (M + BlockDim - 1) div BlockDim;

		Params[0] := @d_A.d_Ptr;
		Params[1] := @d_B;
		Params[2] := @d_C;
		Params[3] := @M;
		Params[4] := @N;
		Params[5] := @K;

		if TransposeA then
			TCUDAContext.LaunchKernel2D(TCUDAKernelManager.MatMul_TranspA_Kernel, GridDimX, GridDimY, BlockDim,
				 BlockDim, Params)
		else
			TCUDAContext.LaunchKernel2D(TCUDAKernelManager.MatMul_Kernel, GridDimX, GridDimY, BlockDim, BlockDim, Params);

		ResultGPU.d_Ptr := d_C;
		ResultGPU.Width := N;
		ResultGPU.Height := M;
		ResultGPU.ElementSize := SizeOf(Single);

		Result := True;

	finally
		// Cleanup B if not cached
		if (d_B <> 0) and (not B_WasCached) then
		begin
			if Assigned(FMemoryPool) then
				FMemoryPool.ReleaseBuffer(d_B)
			else
				TCUDAContext.FreeDeviceMemory(d_B);
		end;
		// NOTE: d_C is NOT freed - caller owns it via ResultGPU
		// NOTE: d_A is NOT freed - caller owns it
	end;
end;

class function TCUDAMath.MatMulDeviceToDevice(const d_A, d_B: TDeviceMatrix; TransposeA, TransposeB: Boolean;
	 out d_C: TDeviceMatrix): Boolean;
var
	M, K, N: Cardinal;
	BK: Cardinal;
	GridDimX, GridDimY, BlockDim: Cardinal;
	Params: array [0 .. 5] of Pointer;
	d_C_ptr: TCUdeviceptr;
	TA, TB: string;
	SizeBytes: SIZE_T;
	Bytes64: UInt64;
begin
	Result := False;
	d_C := TDeviceMatrix.Empty;
	d_C_ptr := 0;

	if not TCUDAContext.IsCudaAvailable then
		Exit;
	if (not d_A.IsValid) or (not d_B.IsValid) then
		Exit;

	// TransposeB supported via MatMul_TranspB_Kernel
	// if TransposeB then ... handled below

	// Determine dimensions based on transpose flags
	if TransposeA then
	begin
		M := d_A.Width;
		K := d_A.Height;
	end
	else
	begin
		M := d_A.Height;
		K := d_A.Width;
	end;

	if TransposeB then
		N := d_B.Height // B is [Width=K, Height=N] -> B^T [Width=N, Height=K]
	else
		N := d_B.Width; // B is [Width=N, Height=K]

	if (M = 0) or (K = 0) or (N = 0) then
		Exit;
	// Kernels use signed int indexing for M/N/K; reject sizes that would overflow.
	if (M > Cardinal(High(Integer))) or (N > Cardinal(High(Integer))) or (K > Cardinal(High(Integer))) then
	begin
		if TCUDAMath.FConfig.DispatchLog then
			WriteLn(Format('[MatMulDeviceToDevice] Dim too large for kernel: M=%d N=%d K=%d', [M, N, K]));
		Exit;
	end;
	// Validate inner dimension compatibility (prevent illegal memory access)
	if TransposeB then
		BK := d_B.Width
	else
		BK := d_B.Height;
	if BK <> K then
	begin
		if TransposeA then
			TA := '^T'
		else
			TA := '';
		if TransposeB then
			TB := '^T'
		else
			TB := '';
		if TCUDAMath.FConfig.DispatchLog then
			WriteLn(Format('[MatMulDeviceToDevice] Dim mismatch: A=%dx%d%s B=%dx%d%s (K=%d, BK=%d)',
				[d_A.Width, d_A.Height, TA, d_B.Width, d_B.Height, TB, K, BK]));
		Exit;
	end;

	// Allocate output buffer
	// IMPORTANT: Avoid 32-bit overflow (e.g. 32768*32768*4 wraps to 0)
	if (UInt64(M) <> 0) and (UInt64(N) > (High(UInt64) div UInt64(M))) then
	begin
		if TCUDAMath.FConfig.DispatchLog then
			WriteLn(Format('[MatMulDeviceToDevice] Size overflow: M=%d N=%d', [M, N]));
		Exit;
	end;
	Bytes64 := UInt64(M) * UInt64(N) * UInt64(SizeOf(Single));
	if Bytes64 = 0 then
		Exit;
	if Bytes64 > UInt64(High(SIZE_T)) then
	begin
		if TCUDAMath.FConfig.DispatchLog then
			WriteLn(Format('[MatMulDeviceToDevice] Size too large: %d bytes (M=%d N=%d)', [Bytes64, M, N]));
		Exit;
	end;
	SizeBytes := SIZE_T(Bytes64);

	if TCUDAMath.FConfig.UseMemoryPool and Assigned(TCUDAMath.FMemoryPool) then
		d_C_ptr := TCUDAMath.FMemoryPool.GetBuffer(SizeBytes)
	else
		d_C_ptr := TCUDAContext.AllocateDeviceMemory(SizeBytes);

	try
		// Kernel launch parameters
		BlockDim := TCUDAMath.FConfig.MatMulBlockDim;
		GridDimX := (N + BlockDim - 1) div BlockDim;
		GridDimY := (M + BlockDim - 1) div BlockDim;

		Params[0] := @d_A.d_Ptr;
		Params[1] := @d_B.d_Ptr;
		Params[2] := @d_C_ptr;
		Params[3] := @M;
		Params[4] := @N;
		Params[5] := @K;

		if TransposeA then
			TCUDAContext.LaunchKernel2D(TCUDAKernelManager.MatMul_TranspA_Kernel, GridDimX, GridDimY, BlockDim,
				 BlockDim, Params)
		else if TransposeB then
			TCUDAContext.LaunchKernel2D(TCUDAKernelManager.MatMul_TranspB_Kernel, GridDimX, GridDimY, BlockDim,
				 BlockDim, Params)
		else
			TCUDAContext.LaunchKernel2D(TCUDAKernelManager.MatMul_Kernel, GridDimX, GridDimY, BlockDim, BlockDim, Params);

		d_C.d_Ptr := d_C_ptr;
		d_C.Width := N;
		d_C.Height := M;
		d_C.ElementSize := SizeOf(Single);

		Result := True;
	except
		on E: Exception do
		begin
			if d_C_ptr <> 0 then
			begin
				if Assigned(FMemoryPool) then
					FMemoryPool.ReleaseBuffer(d_C_ptr)
				else
					TCUDAContext.FreeDeviceMemory(d_C_ptr);
			end;
			if TCUDAMath.FConfig.DispatchLog then
				WriteLn(Format('[MatMulDeviceToDevice] Error: %s', [E.Message]));
		end;
	end;
end;

class procedure TCUDAMath.FreeDeviceMatrix(var DevMat: TDeviceMatrix);
begin
	if DevMat.d_Ptr <> 0 then
	begin
		// CRITICAL: Don't release cached weights to the pool
		// Cached weights are registered via RegisterWeight and must persist across training
		// They are owned by the Model layers, not the memory pool
		if Assigned(FGPUMatrixCache) and (FGPUMatrixCache.ContainsValue(DevMat.d_Ptr)) then
		begin
			// Just clear the wrapper struct, don't touch the GPU memory
			DevMat.Clear;
			Exit;
		end;

		// Regular buffers: release to pool or free directly
		if Assigned(FMemoryPool) then
			FMemoryPool.ReleaseBuffer(DevMat.d_Ptr)
		else
			TCUDAContext.FreeDeviceMemory(DevMat.d_Ptr);
	end;
	DevMat.Clear;
end;

class function TCUDAMath.AddInplaceDeviceGPU(const d_A, d_B: TDeviceMatrix): Boolean;
var
	N: Integer;
	N64: Int64;
	H, W: Cardinal;
	GridDimX, BlockDim: Integer;
	Params: array [0 .. 3] of Pointer;
begin
	Result := False;

	if not TCUDAContext.IsCudaAvailable then
		Exit;

	if (d_A.d_Ptr = 0) or (d_B.d_Ptr = 0) then
		Exit;

	// Dimensions should match
	if (d_A.Width <> d_B.Width) or (d_A.Height <> d_B.Height) then
		Exit;

	N64 := Int64(d_A.Width) * Int64(d_A.Height);
	if (N64 <= 0) or (N64 > MaxInt) then
	begin
		WriteLn(Format('[AddInplaceDeviceGPU] Error: tensor too large: %dx%d (N=%d)',
			[d_A.Width, d_A.Height, N64]));
		Exit;
	end;
	N := Integer(N64);
	H := d_A.Height;
	W := d_A.Width;

	// Launch ElemAddInplace kernel: A := A + B
	BlockDim := 256;
	GridDimX := (N + BlockDim - 1) div BlockDim;

	// F12: ElemAddInplaceKernel is (target, other, n) over n elements; passing (H, W) made it add
	// only the first H elements.
	Params[0] := @d_A.d_Ptr;
	Params[1] := @d_B.d_Ptr;
	Params[2] := @N;

	TCUDAContext.LaunchKernel1D(TCUDAKernelManager.ElemAddInplace_Kernel, GridDimX, BlockDim, Slice(Params, 3));
	Result := True;
end;

class function TCUDAMath.LayerNormForwardGPU(const d_Input: TDeviceMatrix; const d_Gamma, d_Beta: TDeviceMatrix;
	 Epsilon: Single; out d_Output: TDeviceMatrix; out d_MeanCache, d_RstdCache: TDeviceMatrix): Boolean;
var
	BatchSeq, EmbedDim: Integer;
	GridDimX, BlockDim: Integer;
	OutputBytes, CacheBytes: SIZE_T;
	OutputBytes64, CacheBytes64: Int64;
	Params: array [0 .. 8] of Pointer;
begin
	Result := False;
	d_Output := TDeviceMatrix.Empty;
	d_MeanCache := TDeviceMatrix.Empty;
	d_RstdCache := TDeviceMatrix.Empty;

	if not TCUDAContext.IsCudaAvailable then
		Exit;

	if d_Input.d_Ptr = 0 then
		Exit;

	// Input: [SeqLen x EmbedDim] - Height=SeqLen, Width=EmbedDim
	if (d_Input.Height > Cardinal(MaxInt)) or (d_Input.Width > Cardinal(MaxInt)) then
	begin
		WriteLn(Format('[LayerNormForwardGPU] Error: input dims too large: %dx%d', [d_Input.Width, d_Input.Height]));
		Exit;
	end;
	BatchSeq := Integer(d_Input.Height);
	EmbedDim := Integer(d_Input.Width);
	if (BatchSeq <= 0) or (EmbedDim <= 0) then
		Exit;

	// Allocate output (same size as input)
	OutputBytes64 := Int64(BatchSeq) * Int64(EmbedDim) * SizeOf(Single);
	if OutputBytes64 <= 0 then
		Exit;
	OutputBytes := SIZE_T(OutputBytes64);
	d_Output.d_Ptr := FMemoryPool.GetBuffer(OutputBytes);
	d_Output.Width := d_Input.Width;
	d_Output.Height := d_Input.Height;
	d_Output.ElementSize := SizeOf(Single);

	// Allocate caches (one value per row)
	CacheBytes64 := Int64(BatchSeq) * SizeOf(Single);
	if CacheBytes64 <= 0 then
		Exit;
	CacheBytes := SIZE_T(CacheBytes64);
	d_MeanCache.d_Ptr := FMemoryPool.GetBuffer(CacheBytes);
	d_MeanCache.Width := 1;
	d_MeanCache.Height := BatchSeq;
	d_MeanCache.ElementSize := SizeOf(Single);

	d_RstdCache.d_Ptr := FMemoryPool.GetBuffer(CacheBytes);
	d_RstdCache.Width := 1;
	d_RstdCache.Height := BatchSeq;
	d_RstdCache.ElementSize := SizeOf(Single);

	// Launch kernel: one thread per sequence position (row)
	BlockDim := 256;
	GridDimX := (BatchSeq + BlockDim - 1) div BlockDim;

	// LayerNormForwardKernel(input, gamma, beta, output, mean_cache, rstd_cache, batch_seq, embed_dim, epsilon)
	Params[0] := @d_Input.d_Ptr;
	Params[1] := @d_Gamma.d_Ptr;
	Params[2] := @d_Beta.d_Ptr;
	Params[3] := @d_Output.d_Ptr;
	Params[4] := @d_MeanCache.d_Ptr;
	Params[5] := @d_RstdCache.d_Ptr;
	Params[6] := @BatchSeq;
	Params[7] := @EmbedDim;
	Params[8] := @Epsilon;

	TCUDAContext.LaunchKernel1D(TCUDAKernelManager.LayerNormForward_Kernel, GridDimX, BlockDim, Params);
	Result := True;
end;

class function TCUDAMath.LayerNormBackwardGPU(const d_GradOutput, d_Input, d_Gamma, d_MeanCache,
	d_RstdCache: TDeviceMatrix; out d_GradInput, d_GammaGrad, d_BetaGrad: TDeviceMatrix): Boolean;
var
	BatchSeq, EmbedDim: Integer;
	GridDimX, BlockDim: Integer;
	OutputBytes, ParamBytes: SIZE_T;
	OutputBytes64, ParamBytes64: Int64;
	Params: array [0 .. 9] of Pointer;
begin
	Result := False;
	d_GradInput := TDeviceMatrix.Empty;
	d_GammaGrad := TDeviceMatrix.Empty;
	d_BetaGrad := TDeviceMatrix.Empty;

	if not TCUDAContext.IsCudaAvailable then
		Exit;
	if (d_GradOutput.d_Ptr = 0) or (d_Input.d_Ptr = 0) then
		Exit;
	if (d_Gamma.d_Ptr = 0) or (d_MeanCache.d_Ptr = 0) or (d_RstdCache.d_Ptr = 0) then
		Exit;

	// Input: [SeqLen x EmbedDim]
	if (d_Input.Height > Cardinal(MaxInt)) or (d_Input.Width > Cardinal(MaxInt)) then
	begin
		WriteLn(Format('[LayerNormBackwardGPU] Error: input dims too large: %dx%d', [d_Input.Width, d_Input.Height]));
		Exit;
	end;
	BatchSeq := Integer(d_Input.Height);
	EmbedDim := Integer(d_Input.Width);
	if (BatchSeq = 0) or (EmbedDim = 0) then
		Exit;

	// Allocate dInput
	OutputBytes64 := Int64(BatchSeq) * Int64(EmbedDim) * SizeOf(Single);
	if OutputBytes64 <= 0 then
		Exit;
	OutputBytes := SIZE_T(OutputBytes64);
	if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
		d_GradInput.d_Ptr := FMemoryPool.GetBuffer(OutputBytes)
	else
		d_GradInput.d_Ptr := TCUDAContext.AllocateDeviceMemory(OutputBytes);
	d_GradInput.Width := d_Input.Width;
	d_GradInput.Height := d_Input.Height;
	d_GradInput.ElementSize := SizeOf(Single);

	// Allocate dGamma/dBeta (embed_dim)
	ParamBytes64 := Int64(EmbedDim) * SizeOf(Single);
	if ParamBytes64 <= 0 then
		Exit;
	ParamBytes := SIZE_T(ParamBytes64);
	if FConfig.UseMemoryPool and Assigned(FMemoryPool) then
	begin
		d_GammaGrad.d_Ptr := FMemoryPool.GetBuffer(ParamBytes);
		d_BetaGrad.d_Ptr := FMemoryPool.GetBuffer(ParamBytes);
	end
	else
	begin
		d_GammaGrad.d_Ptr := TCUDAContext.AllocateDeviceMemory(ParamBytes);
		d_BetaGrad.d_Ptr := TCUDAContext.AllocateDeviceMemory(ParamBytes);
	end;
	d_GammaGrad.Width := EmbedDim;
	d_GammaGrad.Height := 1;
	d_GammaGrad.ElementSize := SizeOf(Single);
	d_BetaGrad.Width := EmbedDim;
	d_BetaGrad.Height := 1;
	d_BetaGrad.ElementSize := SizeOf(Single);

	// Zero dGamma/dBeta for atomicAdd accumulation
	TCUDAContext.MemSetD32(d_GammaGrad.d_Ptr, 0, EmbedDim);
	TCUDAContext.MemSetD32(d_BetaGrad.d_Ptr, 0, EmbedDim);

	// Launch kernel: one thread per sequence position (row)
	BlockDim := 256;
	GridDimX := (BatchSeq + BlockDim - 1) div BlockDim;

	// LayerNormBackwardKernel(dout, input, gamma, mean_cache, rstd_cache, dinput, dgamma, dbeta, batch_seq, embed_dim)
	Params[0] := @d_GradOutput.d_Ptr;
	Params[1] := @d_Input.d_Ptr;
	Params[2] := @d_Gamma.d_Ptr;
	Params[3] := @d_MeanCache.d_Ptr;
	Params[4] := @d_RstdCache.d_Ptr;
	Params[5] := @d_GradInput.d_Ptr;
	Params[6] := @d_GammaGrad.d_Ptr;
	Params[7] := @d_BetaGrad.d_Ptr;
	Params[8] := @BatchSeq;
	Params[9] := @EmbedDim;

	TCUDAContext.LaunchKernel1D(TCUDAKernelManager.LayerNormBackward_Kernel, GridDimX, BlockDim, Params);
	Result := True;
end;

class procedure TCUDAMath.ClearGPUCache;
// var
// d_Ptr: TCUdeviceptr;
begin
	if not Assigned(FGPUMatrixCache) then
		Exit;

	// WEAK REFERENCE CACHE:
	// We do NOT release buffers here because they are owned by the Model/Training layers.
	// We only clear the lookup table.

	{
		// Release all cached GPU buffers back to memory pool
		for d_Ptr in FGPUMatrixCache.Values do
		begin
		if (d_Ptr <> 0) and Assigned(FMemoryPool) then
		FMemoryPool.ReleaseBuffer(d_Ptr);
		end;
	}

	FGPUMatrixCache.Clear;
	FGPUCacheHits := 0;
	FGPUCacheMisses := 0;
end;

class procedure TCUDAMath.RegisterWeight(Mat: TDoubleMatrix; d_Ptr: TCUdeviceptr);
begin
	if Assigned(FGPUMatrixCache) and (Mat <> nil) and (d_Ptr <> 0) then
		// Use Pointer(Mat) instead of StartElement for robust object identity
		FGPUMatrixCache.AddOrSetValue(Pointer(Mat), d_Ptr);
end;

class procedure TCUDAMath.UnregisterWeight(Mat: TDoubleMatrix);
begin
	if Assigned(FGPUMatrixCache) and (Mat <> nil) then
		FGPUMatrixCache.Remove(Pointer(Mat));
end;

class function TCUDAMath.IsWeightRegistered(Mat: TDoubleMatrix): Boolean;
begin
	if not Assigned(FGPUMatrixCache) then
		Exit(False);
	if Mat = nil then
		Exit(False);
	Result := FGPUMatrixCache.ContainsKey(Pointer(Mat));
end;

class function TCUDAMath.TimeCPU(const A, B: TDoubleMatrix): Double;
var
	sw: TStopwatch;
	j: Integer;
	C: TDoubleMatrix;
begin
	// CPU warmup
	for j := 1 to WARMUP_ITERS do
	begin
		C := MatMulCPU(A, B, False);
		C.Free;
	end;

	sw := TStopwatch.StartNew;
	for j := 1 to MEASURE_ITERS do
	begin
		C := MatMulCPU(A, B, False);
		C.Free;
	end;
	sw.Stop;

	Result := sw.Elapsed.TotalMilliseconds / MEASURE_ITERS;
end;

class function TCUDAMath.TimeGPU(const A, B: TDoubleMatrix): Double;
var
	sw: TStopwatch;
	j: Integer;
	C: TDoubleMatrix;
begin
	// GPU warmup (must sync so warmup actually completes)
	for j := 1 to WARMUP_ITERS do
	begin
		C := MatMulCUDA(A, B, False);
		TCUDAContext.Synchronize;
		C.Free;
	end;

	sw := TStopwatch.StartNew;
	for j := 1 to MEASURE_ITERS do
	begin
		C := MatMulCUDA(A, B, False);
		TCUDAContext.Synchronize;
		C.Free;
	end;
	sw.Stop;

	Result := sw.Elapsed.TotalMilliseconds / MEASURE_ITERS;
end;

class procedure TCUDAMath.ScaleInplaceGPU(const d_X: TCUdeviceptr; const N: Integer; const Scale: Single);
var
	BlockDim, GridDimX: Cardinal;
	Params: array [0 .. 2] of Pointer;
	sw: TStopwatch;
begin
	if (d_X = 0) or (N <= 0) then
		Exit;

	// Fast no-op shortcut
	if Scale = 1.0 then
		Exit;

	BlockDim := 256;
	GridDimX := (Cardinal(N) + BlockDim - 1) div BlockDim;

	Params[0] := @d_X;
	Params[1] := @N;
	Params[2] := @Scale;

	// Optional timing: keep it consistent with your other “Stopwatch” measurements
	if FConfig.ProfileKernels then
	begin
		sw := TStopwatch.StartNew;
		TCUDAContext.LaunchKernel1D(TCUDAKernelManager.ScaleInplace_Kernel, GridDimX, BlockDim, Params);
		TCUDAContext.Synchronize; // Ensure kernel finishes before timing stop
		sw.Stop;

		// Track compute time (no transfers)
		FTransferStats.ComputeTimeMs := FTransferStats.ComputeTimeMs + sw.Elapsed.TotalMilliseconds;
		UpdatePerformanceStat('ScaleInplace_GPU', sw.Elapsed.TotalMilliseconds);
	end
	else
	begin
		TCUDAContext.LaunchKernel1D(TCUDAKernelManager.ScaleInplace_Kernel, GridDimX, BlockDim, Params);
		// No synchronize here (let the pipeline run async)
	end;
end;

class procedure TCUDAMath.ScaleInplaceGPU64(const d_X: TCUdeviceptr; const N: Int64; const Scale: Single);
var
	Remaining, OffsetElems: Int64;
	ChunkN: Integer;
	Ptr: TCUdeviceptr;
begin
	if (d_X = 0) or (N <= 0) then
		Exit;

	// Fast no-op shortcut
	if Scale = 1.0 then
		Exit;

	Remaining := N;
	OffsetElems := 0;
	while Remaining > 0 do
	begin
		if Remaining > MaxInt then
			ChunkN := MaxInt
		else
			ChunkN := Integer(Remaining);

		Ptr := d_X + TCUdeviceptr(OffsetElems * SizeOf(Single));
		ScaleInplaceGPU(Ptr, ChunkN, Scale);

		Inc(OffsetElems, ChunkN);
		Dec(Remaining, ChunkN);
	end;
end;

class function TCUDAMath.MulInplaceDeviceGPU(const d_A, d_B: TDeviceMatrix): Boolean;
var
	N: Integer;
	N64: Int64;
	H, W: Cardinal;
	GridDimX, BlockDim: Integer;
	Params: array [0 .. 3] of Pointer;
begin
	Result := False;

	if not TCUDAContext.IsCudaAvailable then
		Exit;

	if (d_A.d_Ptr = 0) or (d_B.d_Ptr = 0) then
		Exit;

	// Dimensions should match
	if (d_A.Width <> d_B.Width) or (d_A.Height <> d_B.Height) then
		Exit;

	N64 := Int64(d_A.Width) * Int64(d_A.Height);
	if (N64 <= 0) or (N64 > MaxInt) then
	begin
		WriteLn(Format('[MulInplaceDeviceGPU] Error: tensor too large: %dx%d (N=%d)',
			[d_A.Width, d_A.Height, N64]));
		Exit;
	end;
	N := Integer(N64);
	H := d_A.Height;
	W := d_A.Width;

	// Launch ElemMulInplace kernel: A := A * B
	BlockDim := 256;
	GridDimX := (N + BlockDim - 1) div BlockDim;

	// F12 (kernel audit): ElemMulInplaceKernel is (A, B, n) over n elements; passing (H, W) made it
	// multiply only the first H elements.
	Params[0] := @d_A.d_Ptr;
	Params[1] := @d_B.d_Ptr;
	Params[2] := @N;

	TCUDAContext.LaunchKernel1D(TCUDAKernelManager.ElemMulInplace_Kernel, GridDimX, BlockDim, Slice(Params, 3));
	Result := True;
end;

end.
