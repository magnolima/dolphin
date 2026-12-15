{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	Attention layer for PascalGPT

	Features:
	- Softmax

	# PascalGPT.Attention.Training  v0.12.26  API: 2025-12-26

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(cols, rows). Source: https://github.com/mikerabat/mrmath/wiki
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
unit PascalGPT.Attention.Training;

interface

uses
	System.SysUtils, System.Classes, System.Math,
	System.Generics.Collections,
	Matrix,
	PascalGPT.FP16Matrix,
	PascalGPT.CUDA,
	PascalGPT.CUDA.Math,
  PascalGPT.CUDA.Kernels,
	PascalGPT.Types,
	PascalGPT.Helpers,
	PascalGPT.Optimizer,
	PascalGPT.Dataset,
	PascalGPT.Vocabulary,
	PascalGPT.Embeddings,
	PascalGPT.Attention;

type
	// Main self-attention class
	TPascalGPTAttention = class
	private
		FConfig: TAttentionConfig;
		FFullLogLevel: Boolean;
		FQueryWeights: TFP16Matrix; // Query projection: [embed_dim, embed_dim]
		FKeyWeights: TFP16Matrix; // Key projection: [embed_dim, embed_dim]
		FValueWeights: TFP16Matrix; // Value projection: [embed_dim, embed_dim]
		FOutputWeights: TFP16Matrix; // Output projection: [embed_dim, embed_dim]

		// Cache for Backward pass optimization (CPU and GPU paths)
		FForwardCache: TAttentionContext;
		FForwardCacheGPU: TAttentionContextGPU;

		// Gradients for backpropagation
		FQueryGradients: TDoubleMatrix;
		FKeyGradients: TDoubleMatrix;
		FValueGradients: TDoubleMatrix;
		FOutputGradients: TDoubleMatrix;

		// Dynamic causal mask cache for arbitrary sequence lengths
		FCausalMaskCache: TDictionary<Integer, TDoubleMatrix>;
		// Blocked causal masks for batch isolation (keyed by SeqLen+BlockSize)
		FBlockCausalMaskCache: TDictionary<Int64, TDoubleMatrix>;
		FBlockCausalAddMaskCache: TDictionary<Int64, TDoubleMatrix>;
		// Batch isolation (prevents cross-sequence attention in flattened batches)
		FBatchIsolationEnabled: Boolean;
		FBatchBlockSize: Integer;
		FGpuMaskBlockSize: Integer;
		FGpuMaskMulBlockSize: Integer;

		// Cache the converted weights and reuse same instances to avoid
		// breaking Adam's moment dictionary which uses matrix address as key
		FWQ64, FWK64, FWV64, FWO64: TDoubleMatrix;
		FWeights64Dirty: Boolean;

		FLog: TStringList; // Processing log
		FUpdateCount: Integer; // Training step counter

		// RoPE
		FRopeBase: Double;
		FRopeInvFreq: TArray<Double>; // length = HeadDim/2 (pairwise)
		Fd_InvFreq: TCUdeviceptr; // GPU copy of InvFreq (float)
		Fd_InvFreqNeg: TCUdeviceptr; // GPU copy of -InvFreq for inverse RoPE
		Fd_CausalMask: TDeviceMatrix; // Cached causal mask on GPU
		Fd_CausalMaskMul: TDeviceMatrix; // Cached multiplicative causal mask on GPU

		// Working buffers for per-head loop (avoid repeated alloc/free)
		FWorkBuf_Qh: TDoubleMatrix;
		FWorkBuf_Kh: TDoubleMatrix;
		FWorkBuf_Vh: TDoubleMatrix;
		FWorkBuf_Scores: TDoubleMatrix;
		FWorkBufSeqLen: Integer; // Track SeqLen to know when to reallocate

		// Backward pass buffers (avoid repeated alloc/free in per-head loop)
		FWorkBuf_dQh: TDoubleMatrix;
		FWorkBuf_dKh: TDoubleMatrix;
		FWorkBuf_dVh: TDoubleMatrix;
		FWorkBuf_dOh: TDoubleMatrix;
		FWorkBuf_dWh: TDoubleMatrix;
		FWorkBuf_dScores: TDoubleMatrix;

		// Softmax backward buffers (avoid repeated alloc/free in per-head loop)
		FWorkBuf_SoftmaxDot: TDoubleMatrix;      // [SeqLen x 1] for row-wise dot products
		FWorkBuf_SoftmaxTmp: TDoubleMatrix;      // [SeqLen x SeqLen] for intermediate calculations

		// Private methods
		procedure InitializeWeights;
		procedure InitializeCausalMaskCache;
		function GetCausalMask(SeqLen: Integer): TDoubleMatrix;
		function GetCausalMaskWithBlocks(SeqLen: Integer): TDoubleMatrix;
		function GetCausalAdditiveMaskWithBlocks(SeqLen: Integer): TDoubleMatrix;
		procedure AddToLog(const Message: string);
		function ApplyCausalMask(const AttentionScores: TDoubleMatrix): TDoubleMatrix;
		function ReshapeForMultiHead(const X: TDoubleMatrix): TDoubleMatrix;
		function ReshapeFromMultiHead(const X: TDoubleMatrix): TDoubleMatrix;
		procedure ValidateInputDimensions(const Input: TDoubleMatrix);
		function ComputeAttentionScores(const Q, K: TDoubleMatrix): TDoubleMatrix;
		function GetParameterCount: Integer;
		function GetTrainableTensors: TArray<TTrainableTensor>;
		procedure EnsureRopeInvFreq;
		procedure ApplyRoPEPairsInPlace(var M: TDoubleMatrix; const PositionOffset: Integer);
		procedure ApplyRoPEPairsInverseInPlace(var M: TDoubleMatrix; const PositionOffset: Integer);

		// Weight cache management
		procedure EnsureDoubleWeights;
		procedure InvalidateDoubleWeights;

		// Working buffer management for per-head loop
		procedure EnsureWorkBuffers(SeqLen: Integer);
	public
		// F1: copy the trained FP64 master weights into the FP16 storage (export/checkpoint).
		// Does NOT invalidate the FP64 cache, so training precision is kept.
		procedure SyncFP16FromMaster;
		constructor Create(const AConfig: TAttentionConfig);
		destructor Destroy; override;

		// Core functionality - forward and backward passes
		function RunForwardPass(const Input: TDoubleMatrix): TDoubleMatrix;
		function ForwardWithDetails(const Input: TDoubleMatrix; out AttentionWeights: TDoubleMatrix;
			 const PositionOffset: Integer = 0): TDoubleMatrix;

		// GPU-optimized forward: tries GPU path, falls back to CPU on failure
		function ForwardGPUOptimized(const Input: TDoubleMatrix; const PositionOffset: Integer = 0): TDoubleMatrix;

		// Pure GPU forward: d_Input -> d_Output (no CPU transfers)
		function ForwardGPU(const d_Input: TDeviceMatrix; out d_Output: TDeviceMatrix;
			 const PositionOffset: Integer = 0; DoCache: Boolean = True): Boolean;

		// Pure GPU forward with optimized Native kernels (RoPE, 2D copy)
		// Internal helper for ForwardGPU
		function ForwardGPU_Native(const d_Input: TDeviceMatrix; out d_Output: TDeviceMatrix;
			 const PositionOffset: Integer = 0; DoCache: Boolean = True): Boolean;

		// Backward pass for training
		// procedure Backward(const Input, GradOutput: TDoubleMatrix; out GradInput: TDoubleMatrix; const PositionOffset: Integer);
		procedure Backward(const Input, GradOutput: TDoubleMatrix; out GradInput: TDoubleMatrix;
			 const PositionOffset: Integer = 0);
		// GPU backward (requires ForwardGPU_Native with DoCache=True)
		function BackwardGPU(const d_Input, d_GradOutput: TDeviceMatrix; out d_GradInput: TDeviceMatrix;
			 const PositionOffset: Integer = 0): Boolean;
		procedure BackwardWithDetails(const Input, AttentionWeights, GradOutput: TDoubleMatrix;
			 out GradInput: TDoubleMatrix; const PositionOffset: Integer = 0);

		// Weight updates and training
		procedure UpdateWeights(LearningRate: Double; Optimizer: TBaseOptimizer = nil);
		procedure ZeroGradients;
		procedure SetDropoutRate(Value: Double);
		procedure ClearCache; // Explicitly free forward cache
		procedure SetBatchIsolation(BlockSize: Integer);

		// Utility and debugging methods
		procedure ShowStatistics;
		procedure ShowDetailedStats;
		// procedure TestForward(const TestInput: TDoubleMatrix);
		function VisualizeAttention(const Input: TDoubleMatrix): TDoubleMatrix;

		// Validation methods
		function ValidateAttention: Boolean;
		function TestRoundTrip(const TestInput: TDoubleMatrix): Boolean;

		// GPU-resident weight cache access for TransformerBlock registration
		// CRITICAL: These return stable pointers that must be used for GPU cache registration
		function GetCachedQueryWeights: TDoubleMatrix;
		function GetCachedKeyWeights: TDoubleMatrix;
		function GetCachedValueWeights: TDoubleMatrix;
		function GetCachedOutputWeights: TDoubleMatrix;

		// Properties for integration
		property FullLog: Boolean read FFullLogLevel;
		property Config: TAttentionConfig read FConfig;
		property QueryWeights: TFP16Matrix read FQueryWeights;
		property KeyWeights: TFP16Matrix read FKeyWeights;
		property ValueWeights: TFP16Matrix read FValueWeights;

		property QueryGradients: TDoubleMatrix read FQueryGradients;
		property KeyGradients: TDoubleMatrix read FKeyGradients;
		property ValueGradients: TDoubleMatrix read FValueGradients;
		property ParameterCount: Integer read GetParameterCount;
		property UpdateCount: Integer read FUpdateCount;
		property Log: TStringList read FLog;
		property OutputWeights: TFP16Matrix read FOutputWeights;
		property OutputGradients: TDoubleMatrix read FOutputGradients;
	end;

implementation

const
	MAX_DYNAMIC_MASK_CACHE = 4;

{ ===============================================================================
	TPascalGPTAttention Implementation
	=============================================================================== }
function CreateCausalAdditiveMask(SeqLength: Integer): TDoubleMatrix;
const
	NEG = -1.0E9; // use -Infinity
var
	i, j: Integer;
begin
	Result := TDoubleMatrix.Create(SeqLength, SeqLength);
	for i := 0 to SeqLength - 1 do // query row
		for j := 0 to SeqLength - 1 do // key col
			if j <= i then
				Result[j, i] := 0.0
			else
				Result[j, i] := NEG;
end;

function CreateCausalAdditiveMaskBlocked(SeqLength, BlockSize: Integer): TDoubleMatrix;
const
	NEG = -1.0E9; // use -Infinity
var
	i, j: Integer;
	BlockI, BlockJ: Integer;
begin
	Result := TDoubleMatrix.Create(SeqLength, SeqLength);
	if (BlockSize <= 0) or (BlockSize >= SeqLength) then
	begin
		for i := 0 to SeqLength - 1 do
			for j := 0 to SeqLength - 1 do
				if j <= i then
					Result[j, i] := 0.0
				else
					Result[j, i] := NEG;
		Exit;
	end;

	for i := 0 to SeqLength - 1 do // query row
	begin
		BlockI := i div BlockSize;
		for j := 0 to SeqLength - 1 do // key col
		begin
			BlockJ := j div BlockSize;
			if BlockJ <> BlockI then
				Result[j, i] := NEG
			else if j <= i then
				Result[j, i] := 0.0
			else
				Result[j, i] := NEG;
		end;
	end;
end;

function CreateCausalMaskBlocked(SeqLength, BlockSize: Integer): TDoubleMatrix;
var
	i, j: Integer;
	BlockI, BlockJ: Integer;
begin
	Result := TDoubleMatrix.Create(SeqLength, SeqLength);
	if (BlockSize <= 0) or (BlockSize >= SeqLength) then
	begin
		for i := 0 to SeqLength - 1 do
			for j := 0 to SeqLength - 1 do
				if j <= i then
					Result[j, i] := 1.0
				else
					Result[j, i] := 0.0;
		Exit;
	end;

	for i := 0 to SeqLength - 1 do // query row
	begin
		BlockI := i div BlockSize;
		for j := 0 to SeqLength - 1 do // key col
		begin
			BlockJ := j div BlockSize;
			if (BlockJ = BlockI) and (j <= i) then
				Result[j, i] := 1.0
			else
				Result[j, i] := 0.0;
		end;
	end;
end;

constructor TPascalGPTAttention.Create(const AConfig: TAttentionConfig);
begin
	inherited Create;
	FConfig := AConfig;
	FConfig.Validate;
	if FConfig.UseRoPE and ((FConfig.HeadDim and 1) <> 0) then
		raise EArgumentException.CreateFmt('Attention: HeadDim=%d must be even for pairwise RoPE', [FConfig.HeadDim]);

	FRopeBase := 10000.0; // LLaMA-style default
	if FConfig.UseRoPE then
		EnsureRopeInvFreq
	else
		SetLength(FRopeInvFreq, 0);

	FLog := TStringList.Create;
	FUpdateCount := 0;

	// Initialize FP16 matrices for weights
	FQueryWeights := TFP16Matrix.Create(FConfig.EmbedDim, FConfig.EmbedDim);
	FKeyWeights := TFP16Matrix.Create(FConfig.EmbedDim, FConfig.EmbedDim);
	FValueWeights := TFP16Matrix.Create(FConfig.EmbedDim, FConfig.EmbedDim);
	FOutputWeights := TFP16Matrix.Create(FConfig.EmbedDim, FConfig.EmbedDim);

	// Initialize gradients matrices
	FQueryGradients := TDoubleMatrix.Create(FConfig.EmbedDim, FConfig.EmbedDim, 0.0);
	FKeyGradients := TDoubleMatrix.Create(FConfig.EmbedDim, FConfig.EmbedDim, 0.0);
	FValueGradients := TDoubleMatrix.Create(FConfig.EmbedDim, FConfig.EmbedDim, 0.0);
	FOutputGradients := TDoubleMatrix.Create(FConfig.EmbedDim, FConfig.EmbedDim, 0.0);

	// Initialize weight cache (for Adam optimizer)
	FWQ64 := nil;
	FWK64 := nil;
	FWV64 := nil;
	FWO64 := nil;
	FWeights64Dirty := True;

	InitializeWeights;

	// Initialize dynamic causal mask cache
	FCausalMaskCache := TDictionary<Integer, TDoubleMatrix>.Create;
	FBlockCausalMaskCache := TDictionary<Int64, TDoubleMatrix>.Create;
	FBlockCausalAddMaskCache := TDictionary<Int64, TDoubleMatrix>.Create;
	FBatchIsolationEnabled := False;
	FBatchBlockSize := 0;
	FGpuMaskBlockSize := 0;
	FGpuMaskMulBlockSize := 0;

	AddToLog(Format('Attention initialized: EmbedDim=%d x %d, %d heads (%d parameters)',
		 [FConfig.EmbedDim, FConfig.EmbedDim, FConfig.NumHeads, GetParameterCount]));
	
	Fd_InvFreq := 0;
	Fd_InvFreqNeg := 0;
end;

destructor TPascalGPTAttention.Destroy;
begin
	if Fd_InvFreq <> 0 then
		TCUDAContext.FreeDeviceMemory(Fd_InvFreq);
	if Fd_InvFreqNeg <> 0 then
		TCUDAContext.FreeDeviceMemory(Fd_InvFreqNeg);
	if Fd_CausalMask.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_CausalMask);
	if Fd_CausalMaskMul.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_CausalMaskMul);

	FQueryWeights.Free;
	FKeyWeights.Free;
	FValueWeights.Free;
	FOutputWeights.Free;
	FQueryGradients.Free;
	FKeyGradients.Free;
	FValueGradients.Free;
	FOutputGradients.Free;

	// Free cached double weights
	FWQ64.Free;
	FWK64.Free;
	FWV64.Free;
	FWO64.Free;

	// Free all cached causal masks
	if Assigned(FCausalMaskCache) then
	begin
		for var Mask in FCausalMaskCache.Values do
			Mask.Free;
		FCausalMaskCache.Free;
	end;
	if Assigned(FBlockCausalMaskCache) then
	begin
		for var Mask in FBlockCausalMaskCache.Values do
			Mask.Free;
		FBlockCausalMaskCache.Free;
	end;
	if Assigned(FBlockCausalAddMaskCache) then
	begin
		for var Mask in FBlockCausalAddMaskCache.Values do
			Mask.Free;
		FBlockCausalAddMaskCache.Free;
	end;
	FLog.Free;
	FForwardCache.Clear;
	FForwardCacheGPU.Clear;

	// Free working buffers
	FreeAndNil(FWorkBuf_Qh);
	FreeAndNil(FWorkBuf_Kh);
	FreeAndNil(FWorkBuf_Vh);
	FreeAndNil(FWorkBuf_Scores);

	// Free backward pass buffers
	FreeAndNil(FWorkBuf_dQh);
	FreeAndNil(FWorkBuf_dKh);
	FreeAndNil(FWorkBuf_dVh);
	FreeAndNil(FWorkBuf_dOh);
	FreeAndNil(FWorkBuf_dWh);
	FreeAndNil(FWorkBuf_dScores);

	// Free softmax backward buffers
	FreeAndNil(FWorkBuf_SoftmaxDot);
	FreeAndNil(FWorkBuf_SoftmaxTmp);

	inherited;
end;

{ ===============================================================================
	Weight Initialization
	Using Kaiming for Q, K, V and Xavier for Output
	(this is a common trick to prevent output logits from exploding initially).
	=============================================================================== }
procedure TPascalGPTAttention.InitializeWeights;
var
	ResidualScale: Double;
begin
	// Q, K, V: Use He (Kaiming) for GELU/ReLU activations
	FQueryWeights.InitWeights(FConfig.EmbedDim, FConfig.EmbedDim, wimHe);
	FKeyWeights.InitWeights(FConfig.EmbedDim, FConfig.EmbedDim, wimHe);
	FValueWeights.InitWeights(FConfig.EmbedDim, FConfig.EmbedDim, wimHe);

	// Output: Use Xavier to keep initial logits stable
	FOutputWeights.InitWeights(FConfig.EmbedDim, FConfig.EmbedDim, wimXavier);

	// Apply user-defined InitScale if present
	if FConfig.InitScale > 0 then
	begin
		FQueryWeights.MulScalarInPlace(FConfig.InitScale);
		FKeyWeights.MulScalarInPlace(FConfig.InitScale);
		FValueWeights.MulScalarInPlace(FConfig.InitScale);
		FOutputWeights.MulScalarInPlace(FConfig.InitScale);
	end;

	// Apply GPT-2 scaled init to OutputWeights (residual projection only).
	// The output projection feeds into the residual stream and accumulates
	// gradients across all transformer layers during backprop, contributing
	// ~15% of total gradient norm per debug trace. Scaling by
	// 1/sqrt(2*NumLayers) corrects the initial magnitude (GPT-2 paper, Appendix B).
	if FConfig.NumLayers > 1 then
	begin
		ResidualScale := 1.0 / Sqrt(2.0 * FConfig.NumLayers);
		FOutputWeights.MulScalarInPlace(ResidualScale);
	end;

	// Zero gradients
	FQueryGradients.SetValue(0.0);
	FKeyGradients.SetValue(0.0);
	FValueGradients.SetValue(0.0);
	FOutputGradients.SetValue(0.0);
end;

procedure TPascalGPTAttention.InitializeCausalMaskCache;
begin
	// Cache is initialized in constructor, nothing to do here
	// Kept for compatibility
end;

function TPascalGPTAttention.GetCausalMask(SeqLen: Integer): TDoubleMatrix;
begin
	if not FConfig.UseCausalMask then
		Exit(nil);

	// Check cache first
	if FCausalMaskCache.TryGetValue(SeqLen, Result) then
	begin
		// VALIDATION: Check if cached mask is corrupted (freed memory)
		// A valid mask should have Width = Height = SeqLen
		if (Result.Width <> SeqLen) or (Result.Height <> SeqLen) then
		begin
			// Cache contains corrupted/freed pointer - remove and recreate
{$IFDEF DEBUG}
			WriteLn(Format('[GetCausalMask] WARNING: Corrupted cache entry for SeqLen=%d (got %dx%d). Recreating...',
				 [SeqLen, Result.Width, Result.Height]));
{$ENDIF}
			FCausalMaskCache.Remove(SeqLen);
			// Don't free Result - it's already garbage/freed memory
			Result := CreateCausalMask(SeqLen);
			if FCausalMaskCache.Count >= MAX_DYNAMIC_MASK_CACHE then
			begin
				for var CachedMask in FCausalMaskCache.Values do
					CachedMask.Free;
				FCausalMaskCache.Clear;
			end;
			FCausalMaskCache.Add(SeqLen, Result);
		end;
		Exit;
	end;

	// Create new mask and cache it
	Result := CreateCausalMask(SeqLen);
	if FCausalMaskCache.Count >= MAX_DYNAMIC_MASK_CACHE then
	begin
		for var CachedMask in FCausalMaskCache.Values do
			CachedMask.Free;
		FCausalMaskCache.Clear;
	end;
	FCausalMaskCache.Add(SeqLen, Result);
end;

function MakeMaskKey(const SeqLen, BlockSize: Integer): Int64; inline;
begin
	Result := (Int64(SeqLen) shl 32) or Cardinal(BlockSize);
end;

function TPascalGPTAttention.GetCausalMaskWithBlocks(SeqLen: Integer): TDoubleMatrix;
var
	Key: Int64;
begin
	if not FConfig.UseCausalMask then
		Exit(nil);
	if (not FBatchIsolationEnabled) or (FBatchBlockSize <= 0) then
		Exit(GetCausalMask(SeqLen));

	Key := MakeMaskKey(SeqLen, FBatchBlockSize);
	if FBlockCausalMaskCache.TryGetValue(Key, Result) then
		Exit;

	Result := CreateCausalMaskBlocked(SeqLen, FBatchBlockSize);
	if FBlockCausalMaskCache.Count >= MAX_DYNAMIC_MASK_CACHE then
	begin
		for var CachedMask in FBlockCausalMaskCache.Values do
			CachedMask.Free;
		FBlockCausalMaskCache.Clear;
	end;
	FBlockCausalMaskCache.Add(Key, Result);
end;

function TPascalGPTAttention.GetCausalAdditiveMaskWithBlocks(SeqLen: Integer): TDoubleMatrix;
var
	Key: Int64;
	EffectiveBlockSize: Integer;
begin
	if not FConfig.UseCausalMask then
		Exit(nil);

	// Always cache additive masks (including non-isolated mode) because
	// ForwardGPU_Native treats the returned matrix as cache-owned.
	if FBatchIsolationEnabled and (FBatchBlockSize > 0) then
		EffectiveBlockSize := FBatchBlockSize
	else
		EffectiveBlockSize := 0;

	Key := MakeMaskKey(SeqLen, EffectiveBlockSize);
	if FBlockCausalAddMaskCache.TryGetValue(Key, Result) then
	begin
		if (Result.Width <> SeqLen) or (Result.Height <> SeqLen) then
		begin
{$IFDEF DEBUG}
			WriteLn(Format('[GetCausalAdditiveMaskWithBlocks] WARNING: Corrupted cache entry for SeqLen=%d (got %dx%d). Recreating...',
				 [SeqLen, Result.Width, Result.Height]));
{$ENDIF}
			FBlockCausalAddMaskCache.Remove(Key);
			if EffectiveBlockSize > 0 then
				Result := CreateCausalAdditiveMaskBlocked(SeqLen, EffectiveBlockSize)
			else
				Result := CreateCausalAdditiveMask(SeqLen);
			if FBlockCausalAddMaskCache.Count >= MAX_DYNAMIC_MASK_CACHE then
			begin
				for var CachedMask in FBlockCausalAddMaskCache.Values do
					CachedMask.Free;
				FBlockCausalAddMaskCache.Clear;
			end;
			FBlockCausalAddMaskCache.Add(Key, Result);
		end;
		Exit;
	end;

	if EffectiveBlockSize > 0 then
		Result := CreateCausalAdditiveMaskBlocked(SeqLen, EffectiveBlockSize)
	else
		Result := CreateCausalAdditiveMask(SeqLen);
	if FBlockCausalAddMaskCache.Count >= MAX_DYNAMIC_MASK_CACHE then
	begin
		for var CachedMask in FBlockCausalAddMaskCache.Values do
			CachedMask.Free;
		FBlockCausalAddMaskCache.Clear;
	end;
	FBlockCausalAddMaskCache.Add(Key, Result);
end;

// Copy head slice INTO existing buffer (no allocation)
procedure ExtractHeadSliceInto(const Src: TDoubleMatrix; HeadDim, HeadIndex: Integer; Dest: TDoubleMatrix);
var
	ColStart, X, Y: Integer;
	pSrc, pDst: PDouble;
begin
	ColStart := HeadIndex * HeadDim;
	for Y := 0 to Src.Height - 1 do
	begin
		pSrc := PDouble(PByte(Src.StartElement) + Y * Src.LineWidth);
		Inc(pSrc, ColStart);
		pDst := PDouble(PByte(Dest.StartElement) + Y * Dest.LineWidth);
		for X := 0 to HeadDim - 1 do
		begin
			pDst^ := pSrc^;
			Inc(pSrc);
			Inc(pDst);
		end;
	end;
end;

// In-place Softmax Backward using pre-allocated buffers (no allocations)
// Formula: dL/dx = S ⊙ (dL/dy - Σ(dL/dy ⊙ S))
// where S = softmax(x), dL/dy = upstream gradient
//
// CRITICAL: Result, DotBuffer, and TmpBuffer must be PRE-ALLOCATED by caller.
// This function writes into them but does NOT allocate them.
// - Result: [SeqLen x SeqLen] output matrix
// - DotBuffer: [1 x SeqLen] for row-wise dot products
// - TmpBuffer: [SeqLen x SeqLen] for intermediate calculations
procedure SoftmaxBackwardRowWiseInto(const S, dS: TDoubleMatrix; Result: TDoubleMatrix;
	DotBuffer, TmpBuffer: TDoubleMatrix);
var
	i, j: Integer;
	pS, pdS, pTmp, pResult: PDouble;
	rowSum: Double;
begin
	// Step 1: Compute row-wise dot products: dot[row] = sum(dS[row,:] * S[row,:])
	for i := 0 to S.Height - 1 do
	begin
		rowSum := 0.0;
		pS := PDouble(PByte(S.StartElement) + i * S.LineWidth);
		pdS := PDouble(PByte(dS.StartElement) + i * dS.LineWidth);

		for j := 0 to S.Width - 1 do
		begin
			rowSum := rowSum + (pS^ * pdS^);
			Inc(pS);
			Inc(pdS);
		end;

		DotBuffer[0, i] := rowSum;
	end;

	// Step 2: Compute tmp = dS - broadcast(dot)  (broadcast column vector across rows)
	for i := 0 to dS.Height - 1 do
	begin
		pdS := PDouble(PByte(dS.StartElement) + i * dS.LineWidth);
		pTmp := PDouble(PByte(TmpBuffer.StartElement) + i * TmpBuffer.LineWidth);
		rowSum := DotBuffer[0, i];

		for j := 0 to dS.Width - 1 do
		begin
			pTmp^ := pdS^ - rowSum;
			Inc(pdS);
			Inc(pTmp);
		end;
	end;

	// Step 3: Result = S ⊙ tmp (element-wise multiplication)
	for i := 0 to S.Height - 1 do
	begin
		pS := PDouble(PByte(S.StartElement) + i * S.LineWidth);
		pTmp := PDouble(PByte(TmpBuffer.StartElement) + i * TmpBuffer.LineWidth);
		pResult := PDouble(PByte(Result.StartElement) + i * Result.LineWidth);

		for j := 0 to S.Width - 1 do
		begin
			pResult^ := pS^ * pTmp^;
			Inc(pS);
			Inc(pTmp);
			Inc(pResult);
		end;
	end;
end;

// In-place causal mask application (no allocation)
// Directly modifies the input matrix
// Note: MrMath uses [col, row] indexing, so AttentionScores[j, i] = column j, row i
procedure ApplyCausalMaskInPlace(AttentionScores: TDoubleMatrix);
var
	i, j: Integer;
	SeqLen: Integer;
begin
	SeqLen := AttentionScores.Width;

	// Apply causal mask: position j can only attend to positions <= j
	// Since mask is lower triangular: allow j <= i, mask j > i
	for i := 0 to SeqLen - 1 do // row (query position)
		for j := 0 to SeqLen - 1 do // column (key position)
			if j > i then  // Future position - mask it
				AttentionScores[j, i] := -1E9;
	// Note: positions where j <= i are left unchanged (current and past)
end;

procedure ApplyBatchIsolationMaskInPlace(AttentionScores: TDoubleMatrix; BlockSize: Integer);
var
	i, j: Integer;
	SeqLen: Integer;
	BlockI, BlockJ: Integer;
begin
	if (BlockSize <= 0) then
		Exit;

	SeqLen := AttentionScores.Width;
	if BlockSize >= SeqLen then
		Exit;

	for i := 0 to SeqLen - 1 do // row (query position)
	begin
		BlockI := i div BlockSize;
		for j := 0 to SeqLen - 1 do // column (key position)
		begin
			BlockJ := j div BlockSize;
			if BlockJ <> BlockI then
				AttentionScores[j, i] := -1E9;
		end;
	end;
end;

{ ===============================================================================
	Forward Pass Implementation
	=============================================================================== }
function TPascalGPTAttention.RunForwardPass(const Input: TDoubleMatrix): TDoubleMatrix;
var
	AttentionWeights: TDoubleMatrix;
begin
	// AttentionWeights belongs to FForwardCache (Backward reads it): do not free it here
	Result := ForwardWithDetails(Input, AttentionWeights);
end;

function TPascalGPTAttention.ForwardWithDetails(const Input: TDoubleMatrix; out AttentionWeights: TDoubleMatrix;
	 const PositionOffset: Integer = 0): TDoubleMatrix;
var
	X, X_Tmp: TDoubleMatrix;
	InputWasTransposed: Boolean;
	lQ, lK, lV: TDoubleMatrix;
	// We keep these locals for the calculations, then transfer ownership to cache
	FinalOutput, ConcatOut, AvgWeights: TDoubleMatrix;
	Scores, MaskedScores, Wh, HeadOut: TDoubleMatrix;
	SeqLen: Integer;
	scale: Double;
	WQ_Double, WK_Double, WV_Double, WO_Double: TDoubleMatrix;
	// GPU Opt vars
	d_In, d_Out: TDeviceMatrix;

	function ExtractHeadSlice(const M: TDoubleMatrix; HeadIndex, HeadDim: Integer): TDoubleMatrix;
	var
		ColStart, ColEnd: Integer;
	begin
		// M: [EmbedDim x SeqLen]
		ColStart := HeadIndex * HeadDim;
		ColEnd := ColStart + HeadDim - 1;
		Result := M.SubMtx(ColStart, ColEnd, 0, M.Height - 1);
	end;

	procedure ScatterHeadSlice(const HeadM: TDoubleMatrix; Dest: TDoubleMatrix; HeadIndex, HeadDim: Integer);
	var
		ColStart: Integer;
	begin
		ColStart := HeadIndex * HeadDim;
		Dest.AssignSubMatrix(HeadM, ColStart, 0);
	end;

	procedure AccumulateInPlace(Target, Add: TDoubleMatrix);
	begin
		Target.AddInplace(Add);
	end;

var
	h: Integer;
	Qh, Kh, Vh: TDoubleMatrix;
	UseMask: Boolean;
begin
	// always clear previous cache
	FForwardCache.Clear;

	ValidateInputDimensions(Input);

	AttentionWeights := nil;
	Result := nil;

	// === GPU OPTIMIZATION HOOK ===
	// Only try optimization if shape matches (Width=EmbedDim)
	// Disabled for now to avoid hybrid CPU/GPU cache mixing.
	// ForwardWithDetails is the CPU-cached training path; GPU-resident path is ForwardGPU_Native.
	// ==============================

	X := nil;
	X_Tmp := nil;
	lQ := nil;
	lK := nil;
	lV := nil;
	ConcatOut := nil;
	AvgWeights := nil;
	FinalOutput := nil;
	Scores := nil;
	MaskedScores := nil;
	Wh := nil;
	HeadOut := nil;

	WQ_Double := nil;
	WK_Double := nil;
	WV_Double := nil;
	WO_Double := nil;

	InputWasTransposed := False;

	// Standardize input to [EmbedDim x SeqLen] internally
	if Input.Width = FConfig.EmbedDim then
	begin
		X := Input;
		InputWasTransposed := False;
	end
	else if Input.Height = FConfig.EmbedDim then
	begin
		X_Tmp := Input.Transpose;
		X := X_Tmp;
		InputWasTransposed := True;
	end
	else
		raise EArgumentException.CreateFmt('Attention.Forward: Input dims [%dx%d] incompatible with EmbedDim=%d',
			 [Input.Width, Input.Height, FConfig.EmbedDim]);

	SeqLen := X.Height;
	UseMask := FConfig.UseCausalMask;
	scale := 1.0 / Sqrt(FConfig.HeadDim);

	try
		// Use cached double weights (avoids repeated FP16->FP64 conversion)
		EnsureDoubleWeights;
		WQ_Double := FWQ64;
		WK_Double := FWK64;
		WV_Double := FWV64;
		WO_Double := FWO64;

		// --- STEP 1: PROJECTIONS ---
		lQ := TCUDAMath.MatMul(X, WQ_Double, False);
		lK := TCUDAMath.MatMul(X, WK_Double, False);
		lV := TCUDAMath.MatMul(X, WV_Double, False);

		// --- STEP 2: PREPARE OUTPUTS & CACHE ---
		ConcatOut := TDoubleMatrix.Create(FConfig.EmbedDim, SeqLen, 0);
		AvgWeights := TDoubleMatrix.Create(SeqLen, SeqLen, 0);

		// Transfer ConcatOut to Cache immediately to keep ownership simple
		FForwardCache.ConcatOut := ConcatOut;
		ConcatOut := nil; // Local is now nil, we use FForwardCache.ConcatOut

		FForwardCache.IsValid := True;
		FForwardCache.SeqLen := SeqLen;
		SetLength(FForwardCache.HeadWeights, FConfig.NumHeads);

		// --- STEP 3: MULTI-HEAD LOOP ---
		// Ensure work buffers are allocated for this SeqLen
		EnsureWorkBuffers(SeqLen);

		for h := 0 to FConfig.NumHeads - 1 do
		begin

			// Extract head slices INTO pre-allocated buffers (no allocation!)
			ExtractHeadSliceInto(lQ, FConfig.HeadDim, h, FWorkBuf_Qh);
			ExtractHeadSliceInto(lK, FConfig.HeadDim, h, FWorkBuf_Kh);
			ExtractHeadSliceInto(lV, FConfig.HeadDim, h, FWorkBuf_Vh);

			// RoPE only on Q and K - per head before the product
			if FConfig.UseRoPE then
			begin
				ApplyRoPEPairsInPlace(FWorkBuf_Qh, PositionOffset);
				ApplyRoPEPairsInPlace(FWorkBuf_Kh, PositionOffset);
			end;

			// Scores = Qh * Kh^T  => [SeqLen x SeqLen]
			// Use MultT2 to compute Q * K^T without allocating transpose
			Scores := FWorkBuf_Qh.MultT2(FWorkBuf_Kh);
			try
				Scores.ScaleInPlace(scale);

			if UseMask then
				ApplyCausalMaskInPlace(Scores); // Modify in-place (no allocation)
			if FBatchIsolationEnabled then
				ApplyBatchIsolationMaskInPlace(Scores, FBatchBlockSize);

			// Wh = softmax_row(Scores)  - now operates on masked Scores directly
			Wh := ApplySoftmax(Scores);

				// --- OPTIMIZATION: Cache Wh for Backward ---
				FForwardCache.HeadWeights[h] := Wh;
				Wh := nil; // Ownership transferred. Do not free in finally block.

				// HeadOut = Wh * Vh  => [HeadDim x SeqLen]
				HeadOut := TCUDAMath.MatMul(FForwardCache.HeadWeights[h], FWorkBuf_Vh, False);
				try
					// Scatter into FForwardCache.ConcatOut
					ScatterHeadSlice(HeadOut, FForwardCache.ConcatOut, h, FConfig.HeadDim);
				finally
					HeadOut.Free;
					HeadOut := nil;
				end;

				// Accumulate for average attention weights
				AccumulateInPlace(AvgWeights, FForwardCache.HeadWeights[h]);

			finally
				Scores.Free;
				Scores := nil;
			end;
		end;

		// --- STEP 4: FINALIZE AVERAGE WEIGHTS ---
		AvgWeights.ScaleInPlace(1.0 / FConfig.NumHeads);

		// Transfer AvgWeights to Cache
		FForwardCache.AttentionWeights := AvgWeights;
		AvgWeights := nil; // Ownership transferred

		// --- STEP 5: STORE Q, K, V IN CACHE ---
		FForwardCache.Q := lQ;
		lQ := nil; // Ownership transferred
		FForwardCache.K := lK;
		lK := nil; // Ownership transferred
		FForwardCache.V := lV;
		lV := nil; // Ownership transferred

		// --- STEP 6: FINAL PROJECTION ---
		// We use FForwardCache.ConcatOut here because local ConcatOut is nil.
		FinalOutput := TCUDAMath.MatMul(FForwardCache.ConcatOut, WO_Double, False);

		// Return AttentionWeights from cache
		AttentionWeights := FForwardCache.AttentionWeights;

		// Return in the same orientation as input
		if InputWasTransposed then
		begin
			Result := FinalOutput.Transpose;
			FinalOutput.Free;
			FinalOutput := nil;
		end
		else
		begin
			Result := FinalOutput;
			FinalOutput := nil;
		end;

	finally
		if Assigned(X_Tmp) then
			X_Tmp.Free;

		// These should all be nil now because ownership was transferred to Cache.
		// But we check just in case something went wrong.
		if Assigned(lQ) then
			lQ.Free;
		if Assigned(lK) then
			lK.Free;
		if Assigned(lV) then
			lV.Free;

		if Assigned(ConcatOut) then
			ConcatOut.Free;
		if Assigned(AvgWeights) then
			AvgWeights.Free;
		if Assigned(FinalOutput) then
			FinalOutput.Free;

		// NOTE: Do NOT free WQ_Double, WK_Double, WV_Double, WO_Double
		// They are now aliases to cached FWQ64, FWK64, FWV64, FWO64
	end;
end;

// Pure GPU forward: d_Input -> d_Output (no CPU transfers)
function TPascalGPTAttention.ForwardGPU(const d_Input: TDeviceMatrix; out d_Output: TDeviceMatrix;
	 const PositionOffset: Integer = 0; DoCache: Boolean = True): Boolean;
begin
	// ForwardGPU_Native already implements the optimized resident path
	Result := ForwardGPU_Native(d_Input, d_Output, PositionOffset, DoCache);
end;

// GPU-optimized forward pass wrapper
// Uses ForwardWithDetails which already leverages TCUDAMath for GPU operations
// This method provides a consistent interface for TransformerBlock's GPU path
function TPascalGPTAttention.ForwardGPUOptimized(const Input: TDoubleMatrix; const PositionOffset: Integer = 0)
	 : TDoubleMatrix;
var
	AttentionWeights: TDoubleMatrix;
begin
	// ForwardWithDetails already uses TCUDAMath.MatMul which dispatches to GPU
	// The cache is populated for backward pass
	Result := ForwardWithDetails(Input, AttentionWeights, PositionOffset);

	// AttentionWeights is stored in FForwardCache, no need to free here
	// (ownership transferred to cache in ForwardWithDetails)
end;

// Pure GPU forward with optimized Native kernels (RoPE, 2D copy)
function TPascalGPTAttention.ForwardGPU_Native(const d_Input: TDeviceMatrix; out d_Output: TDeviceMatrix;
	 const PositionOffset: Integer = 0; DoCache: Boolean = True): Boolean;
var
	d_WQ, d_WK, d_WV, d_WO: TDeviceMatrix;
	d_Q, d_K, d_V: TDeviceMatrix;
	d_Qh, d_Kh, d_Vh: TDeviceMatrix;
	d_Scores, d_Softmax, d_HeadOut: TDeviceMatrix;
	d_Concat: TDeviceMatrix;
	d_Mask: TDeviceMatrix;
	WQRegistered, WKRegistered, WVRegistered, WORegistered: Boolean;
	h: Integer;
	CopyParam: CUDA_MEMCPY2D;
	Scale: Single;
	SeqLen: Integer;
	MaskCPU: TDoubleMatrix;
	StagePart: string;
	StageHead: Integer;
	
	procedure FreeIfExists(var M: TDeviceMatrix);
	begin
		// Use unified device-matrix free path so ownership rules are always respected
		// (pool/direct alloc, registered weights, and wrapper reset).
		if M.d_Ptr <> 0 then
			TCUDAMath.FreeDeviceMatrix(M);
		M := TDeviceMatrix.Empty;
	end;

 	function Alloc(Cols, Rows: Integer): TDeviceMatrix;
	var
		Bytes64: Int64;
 	begin
		Result := TDeviceMatrix.Empty;
		if (Cols <= 0) or (Rows <= 0) then
			Exit;
 		Result.Width := Cols;
 		Result.Height := Rows;
 		Result.ElementSize := 4; // Float
		Bytes64 := Int64(Cols) * Int64(Rows) * SizeOf(Single);
		if Bytes64 <= 0 then
			Exit;
		Result.d_Ptr := TCUDAMath.MemoryPool.GetBuffer(SIZE_T(Bytes64));
 	end;

	function CloneDeviceMatrix(const Src: TDeviceMatrix): TDeviceMatrix;
	begin
		Result := TDeviceMatrix.Empty;
		if not Src.IsValid then
			Exit;
		Result.Width := Src.Width;
		Result.Height := Src.Height;
		Result.ElementSize := Src.ElementSize;
		Result.d_Ptr := TCUDAMath.MemoryPool.GetBuffer(Src.ByteSize);
		TCUDAContext.CopyDeviceToDevice(Result.d_Ptr, Src.d_Ptr, Src.ByteSize);
	end;

begin
	Result := False;
	d_Output := TDeviceMatrix.Empty;

	// Ensure weights are on GPU
	EnsureDoubleWeights; 
	if FConfig.UseRoPE then
		EnsureRopeInvFreq;
	WQRegistered := TCUDAMath.IsWeightRegistered(FWQ64);
	WKRegistered := TCUDAMath.IsWeightRegistered(FWK64);
	WVRegistered := TCUDAMath.IsWeightRegistered(FWV64);
	WORegistered := TCUDAMath.IsWeightRegistered(FWO64);
	{$IFDEF DEBUGLOG}
	if (not WQRegistered) or (not WKRegistered) or (not WVRegistered) or (not WORegistered) then
		AddToLog('[ForwardGPU_Native] WARNING: One or more attention weights not registered in GPU cache');
	{$ENDIF}
	if not TCUDAMath.MatrixToDeviceMatrix(FWQ64, d_WQ) then Exit;
	if not TCUDAMath.MatrixToDeviceMatrix(FWK64, d_WK) then Exit;
	if not TCUDAMath.MatrixToDeviceMatrix(FWV64, d_WV) then Exit;
	if not TCUDAMath.MatrixToDeviceMatrix(FWO64, d_WO) then Exit; // Corrected: WO usually not needed until end

	if d_Input.Height > Cardinal(MaxInt) then
		Exit;
	SeqLen := Integer(d_Input.Height); // Assuming [EmbedDim x SeqLen] layout (Height=SeqLen)
	if SeqLen <= 0 then
		Exit;

	// 1. Projections: Q, K, V
	// d_Input: [Width=EmbedDim, Height=SeqLen] (Cols x Rows)
	// d_W: [EmbedDim x EmbedDim]
	// Result: [EmbedDim x SeqLen]
	// Using MatMulDeviceToDevice (A, B, TransposeA, TransposeB, C)
	// We want Input * W.
	// Input is [SeqLen rows, EmbedDim cols].
	// W is [EmbedDim rows, EmbedDim cols].
	// Result [SeqLen rows, EmbedDim cols].
	if not TCUDAMath.MatMulDeviceToDevice(d_Input, d_WQ, False, False, d_Q) then Exit;
	if not TCUDAMath.MatMulDeviceToDevice(d_Input, d_WK, False, False, d_K) then Exit;
	if not TCUDAMath.MatMulDeviceToDevice(d_Input, d_WV, False, False, d_V) then Exit;

	// Allocate working buffers
	d_Concat := Alloc(FConfig.EmbedDim, SeqLen);
	d_Qh := Alloc(FConfig.HeadDim, SeqLen);
	d_Kh := Alloc(FConfig.HeadDim, SeqLen);
	d_Vh := Alloc(FConfig.HeadDim, SeqLen);
	d_Softmax := Alloc(SeqLen, SeqLen);
	if (not d_Concat.IsValid) or (not d_Qh.IsValid) or (not d_Kh.IsValid) or (not d_Vh.IsValid) or (not d_Softmax.IsValid) then
		Exit;
	
	Scale := 1.0 / Sqrt(FConfig.HeadDim);

	if not DoCache then
		FForwardCacheGPU.Clear;

	if DoCache then
	begin
		// GPU-resident cache only (no D2H)
		FForwardCacheGPU.Clear;
		FForwardCacheGPU.IsValid := True;
		FForwardCacheGPU.SeqLen := SeqLen;
		SetLength(FForwardCacheGPU.HeadWeights, FConfig.NumHeads);
	end;

	StageHead := -1;
	StagePart := 'mask';
	try
		try
			// Causal Mask Handling
			if FConfig.UseCausalMask then
			begin
				if (not Fd_CausalMask.IsValid) or (Fd_CausalMask.Width <> Cardinal(SeqLen)) or (Fd_CausalMask.Height <> Cardinal(SeqLen)) or
					((FBatchIsolationEnabled and (FGpuMaskBlockSize <> FBatchBlockSize)) or
					((not FBatchIsolationEnabled) and (FGpuMaskBlockSize <> 0))) then
				begin
					if Fd_CausalMask.IsValid then TCUDAMath.FreeDeviceMatrix(Fd_CausalMask);
					
					MaskCPU := GetCausalAdditiveMaskWithBlocks(SeqLen);
					// NOTE: MaskCPU is cached; do NOT free it here.
					if (not Assigned(MaskCPU)) or (not TCUDAMath.MatrixToDeviceMatrix(MaskCPU, Fd_CausalMask)) or (not Fd_CausalMask.IsValid) then
						Exit;
					if FBatchIsolationEnabled then
						FGpuMaskBlockSize := FBatchBlockSize
					else
						FGpuMaskBlockSize := 0;
				end;
				d_Mask := Fd_CausalMask;
			end;

		// Initialize CopyParam base structure
		FillChar(CopyParam, SizeOf(CopyParam), 0);
		CopyParam.srcMemoryType := CU_MEMORYTYPE_DEVICE;
		CopyParam.dstMemoryType := CU_MEMORYTYPE_DEVICE;
		CopyParam.WidthInBytes := FConfig.HeadDim * 4; // Width of one head
		CopyParam.Height := SeqLen;

			for h := 0 to FConfig.NumHeads - 1 do
			begin
				StageHead := h;
				StagePart := 'slice';
			// --- EXTRACT HEADS ---
			// Copy2D: Slice Q -> Qh
			CopyParam.srcDevice := d_Q.d_Ptr;
			CopyParam.dstDevice := d_Qh.d_Ptr;
			CopyParam.srcXInBytes := h * FConfig.HeadDim * 4;
			CopyParam.srcPitch := d_Q.Width * 4;
			CopyParam.dstXInBytes := 0;
			CopyParam.dstPitch := d_Qh.Width * 4;
			TCUDAContext.Copy2D(CopyParam);

			// Copy2D: Slice K -> Kh
			CopyParam.srcDevice := d_K.d_Ptr;
			CopyParam.dstDevice := d_Kh.d_Ptr;
			TCUDAContext.Copy2D(CopyParam);

			// Copy2D: Slice V -> Vh
			CopyParam.srcDevice := d_V.d_Ptr;
			CopyParam.dstDevice := d_Vh.d_Ptr;
			TCUDAContext.Copy2D(CopyParam);

			// --- ROPE ---
			if FConfig.UseRoPE and (Fd_InvFreq <> 0) then
			begin
				StagePart := 'rope';
				var Params: array [0..4] of Pointer;
				var pH, pS, pO: Pointer;
				pH := @FConfig.HeadDim;
				pS := @SeqLen;
				pO := @PositionOffset;
				
				// Apply to Qh
				Params[0] := @d_Qh.d_Ptr;
				Params[1] := @Fd_InvFreq;
				Params[2] := pH;
				Params[3] := pS;
				Params[4] := pO;
				
 				if FBatchIsolationEnabled and (FBatchBlockSize > 0) then
 				begin
					// Iterate over batch-isolated blocks. IMPORTANT: The RoPE kernel uses `seq_len` for bounds,
					// and our grid is rounded up, so we must pass the *block* length here to avoid OOB writes.
					var BlockOffset := 0;
					while BlockOffset < SeqLen do
					begin
						var BlockLen := SeqLen - BlockOffset;
						if BlockLen > FBatchBlockSize then
							BlockLen := FBatchBlockSize;
						if BlockLen <= 0 then
							Break;

						var pBL: Pointer := @BlockLen;
						Params[3] := pBL; // seq_len = per-block length
						Params[4] := pO;  // position_offset is per-sequence, not per-block

						var d_Qh_block := d_Qh.d_Ptr + UInt64(BlockOffset) * UInt64(FConfig.HeadDim) * UInt64(SizeOf(Single));
						var d_Kh_block := d_Kh.d_Ptr + UInt64(BlockOffset) * UInt64(FConfig.HeadDim) * UInt64(SizeOf(Single));

						Params[0] := @d_Qh_block;
						TCUDAContext.LaunchKernel2D(
							TCUDAKernelManager.RoPE_Kernel,
							(FConfig.HeadDim div 2 + 15) div 16, (BlockLen + 15) div 16,
							16, 16, Params);

						Params[0] := @d_Kh_block;
						TCUDAContext.LaunchKernel2D(
							TCUDAKernelManager.RoPE_Kernel,
							(FConfig.HeadDim div 2 + 15) div 16, (BlockLen + 15) div 16,
							16, 16, Params);

						Inc(BlockOffset, FBatchBlockSize);
					end;
 				end
 				else
 				begin
					TCUDAContext.LaunchKernel2D(
						TCUDAKernelManager.RoPE_Kernel,
						(FConfig.HeadDim div 2 + 15) div 16, (SeqLen + 15) div 16,
						16, 16, Params);

					// Apply to Kh (re-using params but swapping Qh -> Kh)
					Params[0] := @d_Kh.d_Ptr;
					TCUDAContext.LaunchKernel2D(
						TCUDAKernelManager.RoPE_Kernel,
						(FConfig.HeadDim div 2 + 15) div 16, (SeqLen + 15) div 16,
						16, 16, Params);
				end;
			end;

			// --- ATTENTION SCORES ---
			// Scores = Qh * Kh^T
			StagePart := 'scores matmul';
			FreeIfExists(d_Scores);
			if not TCUDAMath.MatMulDeviceToDevice(d_Qh, d_Kh, False, True, d_Scores) then
				Exit;
			
			// Scale
			StagePart := 'scores scale';
			TCUDAMath.ScaleInplaceGPU64(d_Scores.d_Ptr, Int64(SeqLen) * Int64(SeqLen), Scale);
			
			// Mask
			if FConfig.UseCausalMask and d_Mask.IsValid then
			begin
				StagePart := 'scores mask';
				if not TCUDAMath.AddInplaceDeviceGPU(d_Scores, d_Mask) then
					Exit;
			end;
				
			// Softmax
			StagePart := 'softmax';
			if not TCUDAMath.SoftmaxRowGPUDirect(d_Scores.d_Ptr, d_Softmax.d_Ptr, SeqLen, SeqLen, 1.0) then
				Exit;
			
			// --- ATTENTION OUTPUT ---
			// HeadOut = Softmax * Vh
			StagePart := 'headout matmul';
			FreeIfExists(d_HeadOut);
			if not TCUDAMath.MatMulDeviceToDevice(d_Softmax, d_Vh, False, False, d_HeadOut) then
				Exit;
			
			if DoCache then
				// Cache per-head softmax (device)
				FForwardCacheGPU.HeadWeights[h] := CloneDeviceMatrix(d_Softmax);
			
			// --- SCATTER OUTPUT ---
			// Copy2D: HeadOut -> ConcatOut slice
			StagePart := 'scatter';
			CopyParam.srcDevice := d_HeadOut.d_Ptr;
			CopyParam.dstDevice := d_Concat.d_Ptr;
			CopyParam.srcXInBytes := 0;
			CopyParam.srcPitch := d_HeadOut.Width * 4;
			CopyParam.dstXInBytes := h * FConfig.HeadDim * 4;
			CopyParam.dstPitch := d_Concat.Width * 4;
			TCUDAContext.Copy2D(CopyParam);
			end;

		// Final Output = Concat * WO
			StageHead := -1;
			StagePart := 'final output matmul';
		if not TCUDAMath.MatMulDeviceToDevice(d_Concat, d_WO, False, False, d_Output) then
			Exit;

		if DoCache then
		begin
			// Cache projections (device)
			FForwardCacheGPU.Q := d_Q;
			FForwardCacheGPU.K := d_K;
			FForwardCacheGPU.V := d_V;

			FForwardCacheGPU.ConcatOut := d_Concat;
		end;

			Result := True;
		finally
		// Free interim buffers (pooled)
		if not DoCache then
		begin
			FreeIfExists(d_Q);
			FreeIfExists(d_K);
			FreeIfExists(d_V);
			FreeIfExists(d_Concat);
		end
		else
		begin
			// Cached buffers will be released by FForwardCacheGPU.Clear
			d_Q := TDeviceMatrix.Empty;
			d_K := TDeviceMatrix.Empty;
			d_V := TDeviceMatrix.Empty;
			d_Concat := TDeviceMatrix.Empty;
		end;
		FreeIfExists(d_Qh);
		FreeIfExists(d_Kh);
		FreeIfExists(d_Vh);
		FreeIfExists(d_Scores);
		FreeIfExists(d_Softmax);
		FreeIfExists(d_HeadOut);
		// Only free weight buffers if they were NOT registered (cache miss)
		if not WQRegistered then
			TCUDAMath.FreeDeviceMatrix(d_WQ);
		if not WKRegistered then
			TCUDAMath.FreeDeviceMatrix(d_WK);
		if not WVRegistered then
			TCUDAMath.FreeDeviceMatrix(d_WV);
		if not WORegistered then
			TCUDAMath.FreeDeviceMatrix(d_WO);
		// Do NOT free d_Mask if cached
		end;
	except
		on E: Exception do
		begin
			var Where: string;
			if StageHead >= 0 then
				Where := Format('head %d: %s', [StageHead, StagePart])
			else
				Where := StagePart;
			raise Exception.CreateFmt('ForwardGPU_Native[%s]: %s', [Where, E.Message]);
		end;
	end;

end;

{ ===============================================================================
	Attention Computation Methods
	=============================================================================== }
function TPascalGPTAttention.ComputeAttentionScores(const Q, K: TDoubleMatrix): TDoubleMatrix;
begin
var
	K_T := K.Transpose;

	try
		Result := TCUDAMath.MatMul(Q, K_T, False);
	finally
		K_T.Free;
	end;
end;

function TPascalGPTAttention.ApplyCausalMask(const AttentionScores: TDoubleMatrix): TDoubleMatrix;
var
	i, j: Integer;
	SeqLen: Integer;
	Mask: TDoubleMatrix;
begin

	Result := TDoubleMatrix.Create(AttentionScores.Width, AttentionScores.Height);
	SeqLen := AttentionScores.Width;

	// Get dynamically sized causal mask
	Mask := GetCausalMaskWithBlocks(SeqLen);
	if not Assigned(Mask) then
	begin
		// No masking, just copy scores
		for i := 0 to AttentionScores.Height - 1 do
			for j := 0 to AttentionScores.Width - 1 do
				Result[j, i] := AttentionScores[j, i];
		Exit;
	end;

	// Copy scores and apply mask
	for i := 0 to AttentionScores.Height - 1 do // Outer loop over Height (queries)
		for j := 0 to AttentionScores.Width - 1 do // Inner over Width (keys)
		begin
			if (i < SeqLen) and (j < SeqLen) and (Mask[j, i] = 0) then
				// Swapped i/j in mask access for row=query, col=key orientation
				Result[j, i] := -1E9
			else
				Result[j, i] := AttentionScores[j, i]; // Swapped access
		end;
end;

{ ===============================================================================
	Backward Pass Implementation
	=============================================================================== }
procedure TPascalGPTAttention.Backward(const Input, GradOutput: TDoubleMatrix; out GradInput: TDoubleMatrix;
	 const PositionOffset: Integer = 0);
begin
	if FForwardCacheGPU.IsValid then
		raise EInvalidOpException.Create('CPU Backward called while GPU cache is active. Use BackwardGPU.');

	ValidateInputDimensions(Input);

	// ensure we have valid cached data from a recent Forward pass
	if not FForwardCache.IsValid then
		raise EInvalidOpException.Create('Backward called without a valid Forward cache. Call Forward first.');

	// Call the detailed backward pass directly using the Cache.
	// We DO NOT call ForwardWithDetails here (that was the redundancy).
	// We DO NOT need a local AttentionWeights variable because we pass the cached reference.
	// The BackwardWithDetails method will use FForwardCache.Q, .K, .V, .HeadWeights etc.

	BackwardWithDetails(Input, FForwardCache.AttentionWeights, GradOutput, GradInput, PositionOffset);
end;

function TPascalGPTAttention.BackwardGPU(const d_Input, d_GradOutput: TDeviceMatrix; out d_GradInput: TDeviceMatrix;
	 const PositionOffset: Integer = 0): Boolean;
var
	h: Integer;
	SeqLen: Integer;
	HeadDim: Integer;
	Scale: Single;
	UseRoPE: Boolean;
	WQRegistered, WKRegistered, WVRegistered, WORegistered: Boolean;
	d_WQ, d_WK, d_WV, d_WO: TDeviceMatrix;
	d_GradConcat: TDeviceMatrix;
	d_WOGrad, d_WQGrad, d_WKGrad, d_WVGrad: TDeviceMatrix;
	d_dQ, d_dK, d_dV: TDeviceMatrix;
	d_Qh, d_Kh, d_Vh: TDeviceMatrix;
	d_HeadOut: TDeviceMatrix;
	d_SoftmaxGrad, d_Scores: TDeviceMatrix;
	d_dQh, d_dKh, d_dVh: TDeviceMatrix;
	d_Temp: TDeviceMatrix;
	CopyParam: CUDA_MEMCPY2D;
	ParamsRoPE: array [0 .. 4] of Pointer;
	GridRoPE_X, GridRoPE_Y: Cardinal;
	GradMat: TDoubleMatrix;

	function DoCPUFallback: Boolean;
	var
		InputCPU, GradOutputCPU, GradInputCPU: TDoubleMatrix;
		h: Integer;
	begin
		Result := False;
		AddToLog('[BackwardGPU] CPU fallback for Attention (GPU backward not implemented for this path)');
		InputCPU := nil;
		GradOutputCPU := nil;
		GradInputCPU := nil;
		try
			InputCPU := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_Input));
			GradOutputCPU := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_GradOutput));

			// Populate CPU cache from GPU cache
			FForwardCache.Clear;
			FForwardCache.IsValid := True;
			FForwardCache.SeqLen := FForwardCacheGPU.SeqLen;
			SetLength(FForwardCache.HeadWeights, Length(FForwardCacheGPU.HeadWeights));

			FForwardCache.Q := TCUDAMath.GPUTensorToMatrix(TGPUTensor(FForwardCacheGPU.Q));
			FForwardCache.K := TCUDAMath.GPUTensorToMatrix(TGPUTensor(FForwardCacheGPU.K));
			FForwardCache.V := TCUDAMath.GPUTensorToMatrix(TGPUTensor(FForwardCacheGPU.V));
			FForwardCache.ConcatOut := TCUDAMath.GPUTensorToMatrix(TGPUTensor(FForwardCacheGPU.ConcatOut));

			for h := 0 to High(FForwardCacheGPU.HeadWeights) do
				FForwardCache.HeadWeights[h] := TCUDAMath.GPUTensorToMatrix(TGPUTensor(FForwardCacheGPU.HeadWeights[h]));

			FForwardCache.AttentionWeights := nil;

			BackwardWithDetails(InputCPU, FForwardCache.AttentionWeights, GradOutputCPU, GradInputCPU, PositionOffset);

			if not TCUDAMath.MatrixToDeviceMatrix(GradInputCPU, d_GradInput) then
				Exit;

			Result := True;
		finally
			if Assigned(InputCPU) then
				InputCPU.Free;
			if Assigned(GradOutputCPU) then
				GradOutputCPU.Free;
			if Assigned(GradInputCPU) then
				GradInputCPU.Free;
			FForwardCacheGPU.Clear;
		end;
	end;
begin
	Result := False;
	d_GradInput := TDeviceMatrix.Empty;

	if not FForwardCacheGPU.IsValid then
		Exit;
	if (not d_Input.IsValid) or (not d_GradOutput.IsValid) then
		Exit;


	UseRoPE := FConfig.UseRoPE;
	if UseRoPE then
	begin
		EnsureRopeInvFreq;
		if (Fd_InvFreq = 0) or (Fd_InvFreqNeg = 0) then
		begin
			AddToLog('[Attention.BackwardGPU] RoPE enabled but inv_freq not available - using CPU fallback');
			Result := DoCPUFallback;
			Exit;
		end;
	end;
	// AddToLog(Format('[Attention.BackwardGPU] Executing on GPU (SeqLen=%d)', [FForwardCacheGPU.SeqLen]));

	SeqLen := FForwardCacheGPU.SeqLen;
	if SeqLen = 0 then
		SeqLen := d_Input.Height;
	HeadDim := FConfig.HeadDim;
	Scale := 1.0 / Sqrt(HeadDim);
	if UseRoPE then
	begin
		GridRoPE_X := (HeadDim div 2 + 15) div 16;
		GridRoPE_Y := (SeqLen + 15) div 16;
	end;

	if FConfig.UseCausalMask then
	begin
		if (not Fd_CausalMaskMul.IsValid) or (Fd_CausalMaskMul.Height <> SeqLen) or
			((FBatchIsolationEnabled and (FGpuMaskMulBlockSize <> FBatchBlockSize)) or
			((not FBatchIsolationEnabled) and (FGpuMaskMulBlockSize <> 0))) then
		begin
			if Fd_CausalMaskMul.IsValid then
				TCUDAMath.FreeDeviceMatrix(Fd_CausalMaskMul);
			var MaskCPU := GetCausalMaskWithBlocks(SeqLen);
			if Assigned(MaskCPU) then
				TCUDAMath.MatrixToDeviceMatrix(MaskCPU, Fd_CausalMaskMul);
			if FBatchIsolationEnabled then
				FGpuMaskMulBlockSize := FBatchBlockSize
			else
				FGpuMaskMulBlockSize := 0;
		end;
	end;

	d_WQ := TDeviceMatrix.Empty;
	d_WK := TDeviceMatrix.Empty;
	d_WV := TDeviceMatrix.Empty;
	d_WO := TDeviceMatrix.Empty;
	d_GradConcat := TDeviceMatrix.Empty;
	d_WOGrad := TDeviceMatrix.Empty;
	d_WQGrad := TDeviceMatrix.Empty;
	d_WKGrad := TDeviceMatrix.Empty;
	d_WVGrad := TDeviceMatrix.Empty;
	d_dQ := TDeviceMatrix.Empty;
	d_dK := TDeviceMatrix.Empty;
	d_dV := TDeviceMatrix.Empty;
	d_Qh := TDeviceMatrix.Empty;
	d_Kh := TDeviceMatrix.Empty;
	d_Vh := TDeviceMatrix.Empty;
	d_HeadOut := TDeviceMatrix.Empty;
	d_SoftmaxGrad := TDeviceMatrix.Empty;
	d_Scores := TDeviceMatrix.Empty;
	d_dQh := TDeviceMatrix.Empty;
	d_dKh := TDeviceMatrix.Empty;
	d_dVh := TDeviceMatrix.Empty;
	d_Temp := TDeviceMatrix.Empty;
	GradMat := nil;

	WQRegistered := TCUDAMath.IsWeightRegistered(FWQ64);
	WKRegistered := TCUDAMath.IsWeightRegistered(FWK64);
	WVRegistered := TCUDAMath.IsWeightRegistered(FWV64);
	WORegistered := TCUDAMath.IsWeightRegistered(FWO64);

	try
		EnsureDoubleWeights;
		if not TCUDAMath.MatrixToDeviceMatrix(FWQ64, d_WQ) then Exit;
		if not TCUDAMath.MatrixToDeviceMatrix(FWK64, d_WK) then Exit;
		if not TCUDAMath.MatrixToDeviceMatrix(FWV64, d_WV) then Exit;
		if not TCUDAMath.MatrixToDeviceMatrix(FWO64, d_WO) then Exit;

		// dWo = ConcatOut^T * dY
		if not TCUDAMath.MatMulDeviceToDevice(FForwardCacheGPU.ConcatOut, d_GradOutput, True, False, d_WOGrad) then Exit;
		// dConcatOut = dY * Wo^T
		if not TCUDAMath.MatMulDeviceToDevice(d_GradOutput, d_WO, False, True, d_GradConcat) then Exit;

		// Allocate full gradients (EmbedDim x SeqLen)
		d_dQ.Width := FConfig.EmbedDim;
		d_dQ.Height := SeqLen;
		d_dQ.ElementSize := 4;
		d_dQ.d_Ptr := TCUDAMath.MemoryPool.GetBuffer(d_dQ.ByteSize);

		d_dK.Width := FConfig.EmbedDim;
		d_dK.Height := SeqLen;
		d_dK.ElementSize := 4;
		d_dK.d_Ptr := TCUDAMath.MemoryPool.GetBuffer(d_dK.ByteSize);

		d_dV.Width := FConfig.EmbedDim;
		d_dV.Height := SeqLen;
		d_dV.ElementSize := 4;
		d_dV.d_Ptr := TCUDAMath.MemoryPool.GetBuffer(d_dV.ByteSize);

		// Per-head buffers
		d_Qh.Width := FConfig.HeadDim;
		d_Qh.Height := SeqLen;
		d_Qh.ElementSize := 4;
		d_Qh.d_Ptr := TCUDAMath.MemoryPool.GetBuffer(d_Qh.ByteSize);

		d_Kh.Width := FConfig.HeadDim;
		d_Kh.Height := SeqLen;
		d_Kh.ElementSize := 4;
		d_Kh.d_Ptr := TCUDAMath.MemoryPool.GetBuffer(d_Kh.ByteSize);

		d_Vh.Width := FConfig.HeadDim;
		d_Vh.Height := SeqLen;
		d_Vh.ElementSize := 4;
		d_Vh.d_Ptr := TCUDAMath.MemoryPool.GetBuffer(d_Vh.ByteSize);

		d_HeadOut.Width := FConfig.HeadDim;
		d_HeadOut.Height := SeqLen;
		d_HeadOut.ElementSize := 4;
		d_HeadOut.d_Ptr := TCUDAMath.MemoryPool.GetBuffer(d_HeadOut.ByteSize);

		// Copy2D setup
		FillChar(CopyParam, SizeOf(CopyParam), 0);
		CopyParam.srcMemoryType := CU_MEMORYTYPE_DEVICE;
		CopyParam.dstMemoryType := CU_MEMORYTYPE_DEVICE;
		CopyParam.WidthInBytes := FConfig.HeadDim * 4;
		CopyParam.Height := SeqLen;


		for h := 0 to FConfig.NumHeads - 1 do
		begin
			// Slice Q -> Qh
			CopyParam.srcDevice := FForwardCacheGPU.Q.d_Ptr;
			CopyParam.dstDevice := d_Qh.d_Ptr;
			CopyParam.srcXInBytes := h * FConfig.HeadDim * 4;
			CopyParam.srcPitch := FForwardCacheGPU.Q.Width * 4;
			CopyParam.dstXInBytes := 0;
			CopyParam.dstPitch := d_Qh.Width * 4;
			TCUDAContext.Copy2D(CopyParam);

			// Slice K -> Kh
			CopyParam.srcDevice := FForwardCacheGPU.K.d_Ptr;
			CopyParam.dstDevice := d_Kh.d_Ptr;
			CopyParam.srcPitch := FForwardCacheGPU.K.Width * 4;
			CopyParam.dstPitch := d_Kh.Width * 4;
			TCUDAContext.Copy2D(CopyParam);

 			// Apply RoPE to Qh/Kh if enabled
 			if UseRoPE and (Fd_InvFreq <> 0) then
 			begin
				ParamsRoPE[1] := @Fd_InvFreq;
				ParamsRoPE[2] := @HeadDim;
				ParamsRoPE[4] := @PositionOffset;

				if FBatchIsolationEnabled and (FBatchBlockSize > 0) then
				begin
					var BlockOffset := 0;
					while BlockOffset < SeqLen do
					begin
						var BlockLen := SeqLen - BlockOffset;
						if BlockLen > FBatchBlockSize then
							BlockLen := FBatchBlockSize;
						if BlockLen <= 0 then
							Break;

						var pBL: Pointer := @BlockLen;
						ParamsRoPE[3] := pBL;
						var GridY := (Cardinal(BlockLen) + 15) div 16;

						var d_Qh_block := d_Qh.d_Ptr + UInt64(BlockOffset) * UInt64(HeadDim) * UInt64(SizeOf(Single));
						ParamsRoPE[0] := @d_Qh_block;
						TCUDAContext.LaunchKernel2D(TCUDAKernelManager.RoPE_Kernel, GridRoPE_X, GridY, 16, 16, ParamsRoPE);

						var d_Kh_block := d_Kh.d_Ptr + UInt64(BlockOffset) * UInt64(HeadDim) * UInt64(SizeOf(Single));
						ParamsRoPE[0] := @d_Kh_block;
						TCUDAContext.LaunchKernel2D(TCUDAKernelManager.RoPE_Kernel, GridRoPE_X, GridY, 16, 16, ParamsRoPE);

						Inc(BlockOffset, FBatchBlockSize);
					end;
				end
				else
				begin
					ParamsRoPE[3] := @SeqLen;
					ParamsRoPE[0] := @d_Qh.d_Ptr;
					TCUDAContext.LaunchKernel2D(TCUDAKernelManager.RoPE_Kernel, GridRoPE_X, GridRoPE_Y, 16, 16, ParamsRoPE);
					ParamsRoPE[0] := @d_Kh.d_Ptr;
					TCUDAContext.LaunchKernel2D(TCUDAKernelManager.RoPE_Kernel, GridRoPE_X, GridRoPE_Y, 16, 16, ParamsRoPE);
				end;
 			end;

			// Slice V -> Vh
			CopyParam.srcDevice := FForwardCacheGPU.V.d_Ptr;
			CopyParam.dstDevice := d_Vh.d_Ptr;
			CopyParam.srcPitch := FForwardCacheGPU.V.Width * 4;
			CopyParam.dstPitch := d_Vh.Width * 4;
			TCUDAContext.Copy2D(CopyParam);

			// Slice dConcatOut -> dHeadOut
			CopyParam.srcDevice := d_GradConcat.d_Ptr;
			CopyParam.dstDevice := d_HeadOut.d_Ptr;
			CopyParam.srcPitch := d_GradConcat.Width * 4;
			CopyParam.dstPitch := d_HeadOut.Width * 4;
			TCUDAContext.Copy2D(CopyParam);

			// dSoftmaxGrad = dHeadOut * Vh^T
			if not TCUDAMath.MatMulDeviceToDevice(d_HeadOut, d_Vh, False, True, d_SoftmaxGrad) then Exit;
			// dVh = Softmax^T * dHeadOut
			if not TCUDAMath.MatMulDeviceToDevice(FForwardCacheGPU.HeadWeights[h], d_HeadOut, True, False, d_dVh) then Exit;
 			// dScores = SoftmaxBackward(softmax, dSoftmaxGrad)
 			if not TCUDAMath.SoftmaxBackwardRowGPU(FForwardCacheGPU.HeadWeights[h], d_SoftmaxGrad, d_Scores) then Exit;
			TCUDAMath.ScaleInplaceGPU64(d_Scores.d_Ptr, Int64(SeqLen) * Int64(SeqLen), Scale);
 			if FConfig.UseCausalMask and Fd_CausalMaskMul.IsValid then
 				TCUDAMath.MulInplaceDeviceGPU(d_Scores, Fd_CausalMaskMul);

			// dQh = dScores * Kh
			if not TCUDAMath.MatMulDeviceToDevice(d_Scores, d_Kh, False, False, d_dQh) then Exit;
			// dKh = dScores^T * Qh
			if not TCUDAMath.MatMulDeviceToDevice(d_Scores, d_Qh, True, False, d_dKh) then Exit;

 			// Inverse RoPE on gradients
 			if UseRoPE and (Fd_InvFreqNeg <> 0) then
 			begin
				ParamsRoPE[1] := @Fd_InvFreqNeg;
				ParamsRoPE[2] := @HeadDim;
				ParamsRoPE[4] := @PositionOffset;

				if FBatchIsolationEnabled and (FBatchBlockSize > 0) then
				begin
					var BlockOffset := 0;
					while BlockOffset < SeqLen do
					begin
						var BlockLen := SeqLen - BlockOffset;
						if BlockLen > FBatchBlockSize then
							BlockLen := FBatchBlockSize;
						if BlockLen <= 0 then
							Break;

						var pBL: Pointer := @BlockLen;
						ParamsRoPE[3] := pBL;
						var GridY := (Cardinal(BlockLen) + 15) div 16;

						var d_dQh_block := d_dQh.d_Ptr + UInt64(BlockOffset) * UInt64(HeadDim) * UInt64(SizeOf(Single));
						ParamsRoPE[0] := @d_dQh_block;
						TCUDAContext.LaunchKernel2D(TCUDAKernelManager.RoPE_Kernel, GridRoPE_X, GridY, 16, 16, ParamsRoPE);

						var d_dKh_block := d_dKh.d_Ptr + UInt64(BlockOffset) * UInt64(HeadDim) * UInt64(SizeOf(Single));
						ParamsRoPE[0] := @d_dKh_block;
						TCUDAContext.LaunchKernel2D(TCUDAKernelManager.RoPE_Kernel, GridRoPE_X, GridY, 16, 16, ParamsRoPE);

						Inc(BlockOffset, FBatchBlockSize);
					end;
				end
				else
				begin
					ParamsRoPE[3] := @SeqLen;
					ParamsRoPE[0] := @d_dQh.d_Ptr;
					TCUDAContext.LaunchKernel2D(TCUDAKernelManager.RoPE_Kernel, GridRoPE_X, GridRoPE_Y, 16, 16, ParamsRoPE);
					ParamsRoPE[0] := @d_dKh.d_Ptr;
					TCUDAContext.LaunchKernel2D(TCUDAKernelManager.RoPE_Kernel, GridRoPE_X, GridRoPE_Y, 16, 16, ParamsRoPE);
				end;
 			end;

			// Scatter to full matrices
			CopyParam.srcDevice := d_dQh.d_Ptr;
			CopyParam.dstDevice := d_dQ.d_Ptr;
			CopyParam.srcXInBytes := 0;
			CopyParam.dstXInBytes := h * FConfig.HeadDim * 4;
			CopyParam.srcPitch := d_dQh.Width * 4;
			CopyParam.dstPitch := d_dQ.Width * 4;
			TCUDAContext.Copy2D(CopyParam);

			CopyParam.srcDevice := d_dKh.d_Ptr;
			CopyParam.dstDevice := d_dK.d_Ptr;
			CopyParam.srcPitch := d_dKh.Width * 4;
			CopyParam.dstPitch := d_dK.Width * 4;
			TCUDAContext.Copy2D(CopyParam);

			CopyParam.srcDevice := d_dVh.d_Ptr;
			CopyParam.dstDevice := d_dV.d_Ptr;
			CopyParam.srcPitch := d_dVh.Width * 4;
			CopyParam.dstPitch := d_dV.Width * 4;
			TCUDAContext.Copy2D(CopyParam);

			TCUDAMath.FreeDeviceMatrix(d_SoftmaxGrad);
			TCUDAMath.FreeDeviceMatrix(d_Scores);
			TCUDAMath.FreeDeviceMatrix(d_dQh);
			TCUDAMath.FreeDeviceMatrix(d_dKh);
			TCUDAMath.FreeDeviceMatrix(d_dVh);
		end;

		// Weight gradients
		if not TCUDAMath.MatMulDeviceToDevice(d_Input, d_dQ, True, False, d_WQGrad) then Exit;
		if not TCUDAMath.MatMulDeviceToDevice(d_Input, d_dK, True, False, d_WKGrad) then Exit;
		if not TCUDAMath.MatMulDeviceToDevice(d_Input, d_dV, True, False, d_WVGrad) then Exit;

		// dInput = dQ*WQ^T + dK*WK^T + dV*WV^T
		if not TCUDAMath.MatMulDeviceToDevice(d_dQ, d_WQ, False, True, d_GradInput) then Exit;
		if not TCUDAMath.MatMulDeviceToDevice(d_dK, d_WK, False, True, d_Temp) then Exit;
		TCUDAMath.AddInplaceDeviceGPU(d_GradInput, d_Temp);
		TCUDAMath.FreeDeviceMatrix(d_Temp);
		if not TCUDAMath.MatMulDeviceToDevice(d_dV, d_WV, False, True, d_Temp) then Exit;
		TCUDAMath.AddInplaceDeviceGPU(d_GradInput, d_Temp);
		TCUDAMath.FreeDeviceMatrix(d_Temp);

		// Accumulate weight grads on CPU
		GradMat := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_WQGrad));
		if not Assigned(FQueryGradients) then
			FQueryGradients := TDoubleMatrix.Create(GradMat.Width, GradMat.Height, 0);
		FQueryGradients.AddInplace(GradMat);
		GradMat.Free;

		GradMat := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_WKGrad));
		if not Assigned(FKeyGradients) then
			FKeyGradients := TDoubleMatrix.Create(GradMat.Width, GradMat.Height, 0);
		FKeyGradients.AddInplace(GradMat);
		GradMat.Free;

		GradMat := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_WVGrad));
		if not Assigned(FValueGradients) then
			FValueGradients := TDoubleMatrix.Create(GradMat.Width, GradMat.Height, 0);
		FValueGradients.AddInplace(GradMat);
		GradMat.Free;

		// Output weights gradient. F22: no 1/sqrt(2*NumLayers) on dWo (GPT-2 scales the residual projections' init, not their gradient; see F19)
		GradMat := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_WOGrad));

		if not Assigned(FOutputGradients) then
			FOutputGradients := TDoubleMatrix.Create(GradMat.Width, GradMat.Height, 0);
		FOutputGradients.AddInplace(GradMat);
		GradMat.Free;

		Result := True;
	finally
		TCUDAMath.FreeDeviceMatrix(d_GradConcat);
		TCUDAMath.FreeDeviceMatrix(d_WOGrad);
		TCUDAMath.FreeDeviceMatrix(d_WQGrad);
		TCUDAMath.FreeDeviceMatrix(d_WKGrad);
		TCUDAMath.FreeDeviceMatrix(d_WVGrad);
		TCUDAMath.FreeDeviceMatrix(d_dQ);
		TCUDAMath.FreeDeviceMatrix(d_dK);
		TCUDAMath.FreeDeviceMatrix(d_dV);
		TCUDAMath.FreeDeviceMatrix(d_Qh);
		TCUDAMath.FreeDeviceMatrix(d_Kh);
		TCUDAMath.FreeDeviceMatrix(d_Vh);
		TCUDAMath.FreeDeviceMatrix(d_HeadOut);
		TCUDAMath.FreeDeviceMatrix(d_SoftmaxGrad);
		TCUDAMath.FreeDeviceMatrix(d_Scores);
		TCUDAMath.FreeDeviceMatrix(d_dQh);
		TCUDAMath.FreeDeviceMatrix(d_dKh);
		TCUDAMath.FreeDeviceMatrix(d_dVh);
		TCUDAMath.FreeDeviceMatrix(d_Temp);

		if not WQRegistered then
			TCUDAMath.FreeDeviceMatrix(d_WQ);
		if not WKRegistered then
			TCUDAMath.FreeDeviceMatrix(d_WK);
		if not WVRegistered then
			TCUDAMath.FreeDeviceMatrix(d_WV);
		if not WORegistered then
			TCUDAMath.FreeDeviceMatrix(d_WO);

		if not Result then
		begin
			// Ensure any partial GPU output is released before fallback
			if d_GradInput.IsValid then
				TCUDAMath.FreeDeviceMatrix(d_GradInput);
			Result := DoCPUFallback;
		end
		else
			FForwardCacheGPU.Clear;
	end;
end;

procedure TPascalGPTAttention.BackwardWithDetails(const Input, AttentionWeights, GradOutput: TDoubleMatrix;
	 out GradInput: TDoubleMatrix; const PositionOffset: Integer = 0);
var
	X, X_Tmp: TDoubleMatrix;
	GO, GO_Tmp: TDoubleMatrix;
	InputWasTransposed: Boolean;
	ConcatOut: TDoubleMatrix; // [EmbedDim x SeqLen]
	WQ_Double, WK_Double, WV_Double, WO_Double: TDoubleMatrix;
	dWo: TDoubleMatrix; // [EmbedDim x EmbedDim]
	dConcatOut: TDoubleMatrix; // [EmbedDim x SeqLen]
	dQ, dK, dV: TDoubleMatrix; // [EmbedDim x SeqLen]
	dXq, dXk, dXv, dX: TDoubleMatrix; // [EmbedDim x SeqLen]
	SeqLen: Integer;
	scale: Double;
	UseMask: Boolean;

	procedure ScatterHeadSliceAssign(const HeadM: TDoubleMatrix; Dest: TDoubleMatrix; HeadIndex, HeadDim: Integer);
	var
		ColStart: Integer;
	begin
		ColStart := HeadIndex * HeadDim;
		Dest.AssignSubMatrix(HeadM, ColStart, 0);
	end;

	function ExtractHeadSlice(const M: TDoubleMatrix; HeadIndex, HeadDim: Integer): TDoubleMatrix;
	var
		ColStart, ColEnd: Integer;
	begin
		ColStart := HeadIndex * HeadDim;
		ColEnd := ColStart + HeadDim - 1;
		Result := M.SubMtx(ColStart, ColEnd, 0, M.Height - 1);
	end;

	procedure ScatterHeadSliceAdd(const HeadM: TDoubleMatrix; Dest: TDoubleMatrix; HeadIndex, HeadDim: Integer);
	var
		r, c, ColStart: Integer;
	begin
		ColStart := HeadIndex * HeadDim;
		for r := 0 to HeadM.Height - 1 do
			for c := 0 to HeadDim - 1 do
				Dest[ColStart + c, r] := Dest[ColStart + c, r] + HeadM[c, r];
	end;

	procedure AccumulateMatrixInPlace(Target, Add: TDoubleMatrix);
	begin
		Target.AddInplace(Add);
	end;

var
	h: Integer;
	// Qh, Kh, Vh: TDoubleMatrix;  // Now using FWorkBuf_Qh/Kh/Vh
	Wh, HeadOut: TDoubleMatrix; // Kept for local logic clarity, though Wh comes from cache
	// dOh: TDoubleMatrix;  // Now using FWorkBuf_dOh
	// dVh, dWh, dScores, dQh, dKh removed (using FWorkBuf_*)
	MaskSlice: TDoubleMatrix;
	dWq, dWk, dWv: TDoubleMatrix;

	procedure NormalizeShapeInputGradOutput(const Input, GradOutput: TDoubleMatrix; out X, GO: TDoubleMatrix;
		 out X_Tmp, GO_Tmp: TDoubleMatrix; out InputWasTransposed: Boolean; out SeqLen: Integer);
	var
		GO_New: TDoubleMatrix;
	begin
		X := nil;
		GO := nil;
		X_Tmp := nil;
		GO_Tmp := nil;
		InputWasTransposed := False;

		if Input.Width = FConfig.EmbedDim then
			X := Input
		else if Input.Height = FConfig.EmbedDim then
		begin
			X_Tmp := Input.Transpose;
			X := X_Tmp;
			InputWasTransposed := True;
		end
		else
			raise EArgumentException.CreateFmt('Attention.Backward: Input dims [%dx%d] incompatible with EmbedDim=%d',
				 [Input.Width, Input.Height, FConfig.EmbedDim]);

		SeqLen := X.Height;

		if GradOutput.Width = FConfig.EmbedDim then
			GO := GradOutput
		else if GradOutput.Height = FConfig.EmbedDim then
		begin
			GO_Tmp := GradOutput.Transpose;
			GO := GO_Tmp;
		end
		else
			raise EArgumentException.CreateFmt('Attention.Backward: GradOutput dims [%dx%d] incompatible with EmbedDim=%d',
				 [GradOutput.Width, GradOutput.Height, FConfig.EmbedDim]);

		if GO.Height = SeqLen then
			Exit;

		if GO.Height < SeqLen then
		begin
			GO_New := TDoubleMatrix.Create(FConfig.EmbedDim, SeqLen, 0);
			GO_New.AssignSubMatrix(GO, 0, 0);
			if Assigned(GO_Tmp) then
				GO_Tmp.Free;
			GO_Tmp := GO_New;
			GO := GO_Tmp;
			Exit;
		end;

		raise EArgumentException.CreateFmt('Attention.Backward: GradOutput SeqLen (%d) > Input SeqLen (%d).',
			 [GO.Height, SeqLen]);
	end;

begin
	dQ := nil;
	dK := nil;
	dV := nil;
	dX := nil;
	dConcatOut := nil;
	dWo := nil;
	dWk := nil;
	dWv := nil;
	dWq := nil;
	dXk := nil;
	dXv := nil;
	dXq := nil;
	WQ_Double := nil;
	WK_Double := nil;
	WV_Double := nil;
	WO_Double := nil;

	ValidateInputDimensions(Input);
	MaskSlice := nil;
	InputWasTransposed := False;

	NormalizeShapeInputGradOutput(Input, GradOutput, X, GO, X_Tmp, GO_Tmp, InputWasTransposed, SeqLen);

	UseMask := FConfig.UseCausalMask;
	scale := 1.0 / Sqrt(FConfig.HeadDim);

	try
		// Use cached double weights (avoids repeated FP16->FP64 conversion)
		EnsureDoubleWeights;
		WQ_Double := FWQ64;
		WK_Double := FWK64;
		WV_Double := FWV64;
		WO_Double := FWO64;

		// === USE CACHE ===
		// No need to recompute Q, K, V, or ConcatOut
		ConcatOut := FForwardCache.ConcatOut;

		// dWo = ConcatOut^T * dY
		// F22: no 1/sqrt(2*NumLayers) on dWo (GPT-2 scales the residual projections' init, not their gradient; see F19)
		dWo := TCUDAMath.MatMul(ConcatOut, GO, True);

		// dConcatOut = dY * Wo^T
		var
		WO_T := WO_Double.Transpose;
		try
			dConcatOut := TCUDAMath.MatMul(GO, WO_T, False);
		finally
			WO_T.Free;
		end;

		dQ := TDoubleMatrix.Create(FConfig.EmbedDim, SeqLen, 0);
		dK := TDoubleMatrix.Create(FConfig.EmbedDim, SeqLen, 0);
		dV := TDoubleMatrix.Create(FConfig.EmbedDim, SeqLen, 0);

		if UseMask then
			MaskSlice := GetCausalMaskWithBlocks(SeqLen);

		// Ensure work buffers are allocated for this SeqLen
		EnsureWorkBuffers(SeqLen);

		// === PER-HEAD BACKWARD ===
		for h := 0 to FConfig.NumHeads - 1 do
		begin
			// NOTE: Qh/Kh/Vh/dOh now use pre-allocated FWorkBuf_* to avoid repeated allocations
			// All backward steps now use FWorkBuf_* with MatMulInto to avoid allocations.

			try
				// 1. Extract Slices from Cache INTO pre-allocated buffers (NO ALLOCATION)
				ExtractHeadSliceInto(FForwardCache.Q, FConfig.HeadDim, h, FWorkBuf_Qh);
				ExtractHeadSliceInto(FForwardCache.K, FConfig.HeadDim, h, FWorkBuf_Kh);
				ExtractHeadSliceInto(FForwardCache.V, FConfig.HeadDim, h, FWorkBuf_Vh);

				// 2. Apply RoPE to Slices (CRITICAL: Gradients flow through the rotation)
				if FConfig.UseRoPE then
				begin
					ApplyRoPEPairsInPlace(FWorkBuf_Qh, PositionOffset);
					ApplyRoPEPairsInPlace(FWorkBuf_Kh, PositionOffset);
				end;

				ExtractHeadSliceInto(dConcatOut, FConfig.HeadDim, h, FWorkBuf_dOh);

				// 3. Get Cached Attention Weights (Wh)
				Wh := FForwardCache.HeadWeights[h];

				// 4. Backprop through MatMul (V = Wh * Vh)
			// 4. Backprop through MatMul (V = Wh * Vh)
				// dVh = Wh^T * dOh -> MatMul(..., True)
				TCUDAMath.MatMulInto(Wh, FWorkBuf_dOh, FWorkBuf_dVh, True);

				// 5. Backprop through MatMul (dWh = dOh * Vh^T)
				// Use MultT2 directly which targets FWorkBuf_dWh (CPU only path, but heavily optimized)
				FWorkBuf_dOh.MultT2(FWorkBuf_Vh, FWorkBuf_dWh);

				// 6. Backprop through Softmax (writes directly to FWorkBuf_dScores)
				// Result is in FWorkBuf_dScores
				SoftmaxBackwardRowWiseInto(Wh, FWorkBuf_dWh, FWorkBuf_dScores,
					FWorkBuf_SoftmaxDot, FWorkBuf_SoftmaxTmp);

				if Assigned(MaskSlice) then
					FWorkBuf_dScores.ElementWiseMultInPlace(MaskSlice);

				FWorkBuf_dScores.ScaleInPlace(scale);
				
				// NO allocation of dScores! Using FWorkBuf_dScores directly.

				// 7. Backprop through Scores MatMul (dScores = Qh * Kh^T -> dQh/dKh)
				// dQh = dScores * Kh
				TCUDAMath.MatMulInto(FWorkBuf_dScores, FWorkBuf_Kh, FWorkBuf_dQh, False);
				// dKh = dScores^T * Qh
				TCUDAMath.MatMulInto(FWorkBuf_dScores, FWorkBuf_Qh, FWorkBuf_dKh, True);

				// 8. Backprop through RoPE (Inverse Rotation)
				if FConfig.UseRoPE then
				begin
					ApplyRoPEPairsInverseInPlace(FWorkBuf_dQh, PositionOffset);
					ApplyRoPEPairsInverseInPlace(FWorkBuf_dKh, PositionOffset);
				end;

				// 9. Accumulate into full matrices
				ScatterHeadSliceAdd(FWorkBuf_dVh, dV, h, FConfig.HeadDim);
				ScatterHeadSliceAdd(FWorkBuf_dQh, dQ, h, FConfig.HeadDim);
				ScatterHeadSliceAdd(FWorkBuf_dKh, dK, h, FConfig.HeadDim);

			finally
				// NOTE: FWorkBuf_* are reused across iterations/heads.
				// No per-head cleanup needed anymore!
			end;
		end;

		// === WEIGHT GRADIENTS ===
		// These MatMul will fall back to use CPU is CUDA is not available
		dWq := TCUDAMath.MatMul(X, dQ, True);
		dWk := TCUDAMath.MatMul(X, dK, True);
		dWv := TCUDAMath.MatMul(X, dV, True);

		if not Assigned(FQueryGradients) then
			FQueryGradients := TDoubleMatrix.Create(dWq.Width, dWq.Height, 0);
		AccumulateMatrixInPlace(FQueryGradients, dWq);

		if not Assigned(FKeyGradients) then
			FKeyGradients := TDoubleMatrix.Create(dWk.Width, dWk.Height, 0);
		AccumulateMatrixInPlace(FKeyGradients, dWk);

		if not Assigned(FValueGradients) then
			FValueGradients := TDoubleMatrix.Create(dWv.Width, dWv.Height, 0);
		AccumulateMatrixInPlace(FValueGradients, dWv);

		if not Assigned(FOutputGradients) then
			FOutputGradients := TDoubleMatrix.Create(dWo.Width, dWo.Height, 0);
		AccumulateMatrixInPlace(FOutputGradients, dWo);

		// === INPUT GRADIENT ===
		var
		WQ_T := WQ_Double.Transpose;
		try
			dXq := TCUDAMath.MatMul(dQ, WQ_T, False);
		finally
			WQ_T.Free;
		end;

		var
		WK_T := WK_Double.Transpose;
		try
			dXk := TCUDAMath.MatMul(dK, WK_T, False);
		finally
			WK_T.Free;
		end;

		var
		WV_T := WV_Double.Transpose;
		try
			dXv := TCUDAMath.MatMul(dV, WV_T, False);
		finally
			WV_T.Free;
		end;

		dX := TDoubleMatrix.Create(FConfig.EmbedDim, SeqLen, 0);
		AccumulateMatrixInPlace(dX, dXq);
		AccumulateMatrixInPlace(dX, dXk);
		AccumulateMatrixInPlace(dX, dXv);

		if InputWasTransposed then
		begin
			GradInput := dX.Transpose;
			dX.Free;
			dX := nil;
		end
		else
		begin
			GradInput := dX;
			dX := nil;
		end;

	finally
		X_Tmp.Free;
		GO_Tmp.Free;
		// Do NOT Free MaskSlice - it belongs to FCausalMaskCache and is reused across calls

		// Do NOT Free ConcatOut (it belongs to Cache)
		dWo.Free;
		dConcatOut.Free;
		dQ.Free;
		dK.Free;
		dV.Free;

		dXq.Free;
		dXk.Free;
		dXv.Free;
		dX.Free;

		dWq.Free;
		dWk.Free;
		dWv.Free;

		// NOTE: Do NOT free WQ_Double, WK_Double, WV_Double, WO_Double
		// They are now aliases to cached FWQ64, FWK64, FWV64, FWO64

		// IMPORTANT: Clear the cache at the end of Backward
		FForwardCache.Clear;
	end;
end;

{ ===============================================================================
	Weight Updates and Gradient Management
	=============================================================================== }
procedure TPascalGPTAttention.ClearCache;
begin
	FForwardCache.Clear;
	FForwardCacheGPU.Clear;
end;

procedure TPascalGPTAttention.ZeroGradients;
begin
	// Reset all gradient matrices to zero before a new optimization step
	FQueryGradients.SetValue(0.0);
	FKeyGradients.SetValue(0.0);
	FValueGradients.SetValue(0.0);
	FOutputGradients.SetValue(0.0);
end;

// In Implementation
procedure TPascalGPTAttention.UpdateWeights(LearningRate: Double; Optimizer: TBaseOptimizer = nil);
var
	Tensors: TArray<TTrainableTensor>;
begin
	if Assigned(Optimizer) then
	begin
		// === OPTION 1: Advanced Optimizer (Adam) ===

		// If using Adam, we typically ignore the passed LearningRate argument
		// because Adam has its own internal LR.
		// However, if you want to support LR scheduling passed from outside:
		if Optimizer is TAdamOptimizer then
			TAdamOptimizer(Optimizer).LearningRate := LearningRate;

		// Get cached weight matrices (same instances across calls)
		Tensors := GetTrainableTensors;

		// Perform the optimizer step (updates weights on GPU in-place)
		Optimizer.Step(Tensors);

		// NOTE: With GPU as source of truth, we skip FP16 sync during training.
		// The GPU weights are updated directly by the optimizer.
		// FP16 copy will be synced only at checkpoints or end of training.
		//
		// LEGACY (now disabled):
		// FQueryWeights.FromDoubleMatrix(FWQ64);
		// FKeyWeights.FromDoubleMatrix(FWK64);
		// FValueWeights.FromDoubleMatrix(FWV64);
		// FOutputWeights.FromDoubleMatrix(FWO64);
		// InvalidateDoubleWeights;

		Inc(FUpdateCount);
		// AddToLog(Format('Updated weights using %s', [Optimizer.ClassName]));
	end
	else
	begin
		// === OPTION 2: Legacy SGD (The "Simple" Way) ===
		// NOTE: using InPlace methods to avoid leaks!

		FQueryWeights.AddScaled(FQueryGradients, -LearningRate);
		FKeyWeights.AddScaled(FKeyGradients, -LearningRate);
		FValueWeights.AddScaled(FValueGradients, -LearningRate);
		FOutputWeights.AddScaled(FOutputGradients, -LearningRate);

		// Invalidate cache since FP16 weights changed
		InvalidateDoubleWeights;

		Inc(FUpdateCount);
		AddToLog(Format('Weights updated using SGD (lr=%.6f, step=%d)', [LearningRate, FUpdateCount]));
	end;
end;

procedure TPascalGPTAttention.SetDropoutRate(Value: Double);
begin
	if (Value < 0.0) or (Value >= 1.0) then
		Exit; // Safety check
	FConfig.DropoutRate := Value;
end;

procedure TPascalGPTAttention.SetBatchIsolation(BlockSize: Integer);
begin
	if BlockSize <= 0 then
	begin
		FBatchIsolationEnabled := False;
		FBatchBlockSize := 0;
	end
	else
	begin
		FBatchIsolationEnabled := True;
		FBatchBlockSize := BlockSize;
	end;
end;

{ ===============================================================================
	Debug and Visualization Utilities
	=============================================================================== }
procedure TPascalGPTAttention.ShowStatistics;
begin
	AddToLog(Format('=== Attention Stats (Heads=%d) ===', [FConfig.NumHeads]));
	AddToLog(Format('EmbedDim: %d | Parameters: %d | Updates: %d', [FConfig.EmbedDim, GetParameterCount, FUpdateCount]));
	AddToLog(Format('Mean(Q)=%.6f  Mean(K)=%.6f  Mean(V)=%.6f', [FQueryWeights.Mean, FKeyWeights.Mean,
		 FValueWeights.Mean]));
	AddToLog('');
end;

procedure TPascalGPTAttention.ShowDetailedStats;
begin
	AddToLog('=== Detailed Attention Weight Stats ===');
	AddToLog(Format('Query:  mean=%.6f  std=%.6f', [FQueryWeights.Mean, 0.0]));
	AddToLog(Format('Key:    mean=%.6f  std=%.6f', [FKeyWeights.Mean, 0.0]));
	AddToLog(Format('Value:  mean=%.6f  std=%.6f', [FValueWeights.Mean, 0.0]));
	AddToLog(Format('Output: mean=%.6f  std=%.6f', [FOutputWeights.Mean, 0.0]));
	AddToLog('');
end;

function TPascalGPTAttention.VisualizeAttention(const Input: TDoubleMatrix): TDoubleMatrix;
var
	AttentionWeights: TDoubleMatrix;
begin
	// Returns the raw attention weights matrix for visualization or analysis
	Result := nil;
	AttentionWeights := nil;
	try
		ForwardWithDetails(Input, AttentionWeights);
		// Make a copy for external use (caller must free it)
		Result := TDoubleMatrix.Create(AttentionWeights.Width, AttentionWeights.Height);
		for var i := 0 to AttentionWeights.Height - 1 do // Outer over Height (queries)
			for var j := 0 to AttentionWeights.Width - 1 do
				Result[j, i] := AttentionWeights[j, i]; // Swapped access
	finally
		if Assigned(AttentionWeights) then
			AttentionWeights.Free;
	end;
end;

{ ===============================================================================
	Validation Methods
	=============================================================================== }

function TPascalGPTAttention.ValidateAttention: Boolean;
var
	TestInput, TestOutput: TDoubleMatrix;
	TempQ, TempK, TempV: TDoubleMatrix;
	QMean, KMean, VMean: Double;
begin
	Result := True;
	TempQ := nil;
	TempK := nil;
	TempV := nil;

	// Check matrix dimensions
	if (FQueryWeights.Width <> FConfig.EmbedDim) or (FQueryWeights.Height <> FConfig.EmbedDim) then
	begin
		AddToLog('Validation failed: Query weight matrix dimensions incorrect');
		Result := False;
	end;
	TempQ := FQueryWeights.ToDoubleMatrix;
	TempK := FKeyWeights.ToDoubleMatrix;
	TempV := FValueWeights.ToDoubleMatrix;
	try

		// Check for NaN or infinite values
		QMean := GlobalMean(TempQ);
		KMean := GlobalMean(TempK);
		VMean := GlobalMean(TempV);

		if IsNaN(QMean) or IsInfinite(QMean) or IsNaN(KMean) or IsInfinite(KMean) or IsNaN(VMean) or IsInfinite(VMean) then
		begin
			AddToLog('Validation failed: NaN or infinite values detected in weights');
			Result := False;
		end;

		try
			// Test forward pass with small input
			TestInput := TDoubleMatrix.Create(3, FConfig.EmbedDim); // No change (keeps original convention)
			try
				// Fill test input with small random values
				for var i := 0 to 2 do
					for var j := 0 to FConfig.EmbedDim - 1 do
						TestInput[i, j] := (Random * 2 - 1) * 0.1;

				TestOutput := RunForwardPass(TestInput);
				try
					// Check output dimensions
					if (TestOutput.Height <> 3) or (TestOutput.Width <> FConfig.EmbedDim) then
					// Check Height=seq, Width=embed (output now swapped internally)
					begin
						AddToLog('Validation failed: Forward pass output dimensions incorrect');
						Result := False;
					end;

					// Check for reasonable output values
					var
					OutputMean := GlobalMean(TestOutput); // .Mean(False).Vec[0];
					if IsNaN(OutputMean) or IsInfinite(OutputMean) then
					begin
						AddToLog('Validation failed: Forward pass produced NaN or infinite outputs');
						Result := False;
					end;

				finally
					TestOutput.Free;
				end;
			finally
				TestInput.Free;
			end;

			if Result then
				AddToLog('Attention validation passed');

		except
			on E: Exception do
			begin
				AddToLog('Validation failed with exception: ' + E.Message);
				Result := False;
			end;
		end;
	finally
		TempQ.Free;
		TempK.Free;
		TempV.Free;
	end;
end;

function TPascalGPTAttention.TestRoundTrip(const TestInput: TDoubleMatrix): Boolean;
var
	Output: TDoubleMatrix;
	InputMean, OutputMean: Double;
begin
	try
		// Forward pass
		Output := RunForwardPass(TestInput);
		try
			// Check that we get reasonable transformation
			InputMean := GlobalMean(TestInput);
			OutputMean := GlobalMean(Output);

			// Result is valid if we don't crash and get finite outputs
			Result := not IsNaN(OutputMean) and not IsInfinite(OutputMean);

			AddToLog(Format('Attention round-trip test: Input mean=%.6f, Output mean=%.6f, Success=%s',
				 [InputMean, OutputMean, BoolToStr(Result, True)]));

		finally
			Output.Free;
		end;
	except
		on E: Exception do
		begin
			AddToLog('Attention round-trip test failed with exception: ' + E.Message);
			Result := False;
		end;
	end;
end;

{ ===============================================================================
	Private Helper Methods
	=============================================================================== }
procedure TPascalGPTAttention.ValidateInputDimensions(const Input: TDoubleMatrix);
begin
	// Accept both orientations:
	// - Standard:   Input.Width = EmbedDim, Input.Height = SeqLen
	// - Transposed: Input.Height = EmbedDim, Input.Width = SeqLen
	if not((Input.Width = FConfig.EmbedDim) or (Input.Height = FConfig.EmbedDim)) then
		raise EArgumentException.CreateFmt('Attention input dims mismatch: expected one side = %d, got [%dx%d]',
			 [FConfig.EmbedDim, Input.Width, Input.Height]);

	if (Input.Width <= 0) or (Input.Height <= 0) then
		raise EArgumentException.Create('Attention input must have positive dimensions');
end;

function TPascalGPTAttention.GetParameterCount: Integer;
begin
	Result := FConfig.GetParameterCount;
end;

procedure TPascalGPTAttention.AddToLog(const Message: string);
begin
	FLog.Add(Format('%s', [TimeToStr(Now), Message]));
end;

// Placeholder implementations for multi-head reshaping (would need full implementation)
function TPascalGPTAttention.ReshapeForMultiHead(const X: TDoubleMatrix): TDoubleMatrix;
begin
	// For now, return copy - would need proper multi-head reshaping
	Result := TDoubleMatrix.Create(X.Width, X.Height);
	for var i := 0 to X.Height - 1 do // Adjusted loop for new orientation
		for var j := 0 to X.Width - 1 do
			Result[j, i] := X[j, i];
end;

function TPascalGPTAttention.ReshapeFromMultiHead(const X: TDoubleMatrix): TDoubleMatrix;
begin
	// For now, return copy - would need proper multi-head reshaping
	Result := TDoubleMatrix.Create(X.Width, X.Height);
	for var i := 0 to X.Height - 1 do
		for var j := 0 to X.Width - 1 do
			Result[j, i] := X[j, i];
end;

{ ===============================================================================
	Utility Functions
	=============================================================================== }
function ScaledDotProductAttention(const Q, K, V: TDoubleMatrix; const Mask: TDoubleMatrix): TDoubleMatrix;
var
	Scores, AttentionWeights: TDoubleMatrix;
	scale: Double;
	i, j: Integer;
begin
	// Compute Q × K^T
	Scores := Q.MultT2(K);

	// Apply scaling
	scale := 1.0 / Sqrt(Q.Width); // Changed to Width (head_dim now in Width for Q)
	Scores.ScaleInPlace(scale);

	// Apply mask if provided
	if Assigned(Mask) then
	begin
		for i := 0 to Min(Scores.Height, Mask.Height) - 1 do // Outer over Height (queries)
			for j := 0 to Min(Scores.Width, Mask.Width) - 1 do
				if Mask[j, i] = 0 then // Swapped i/j
					Scores[j, i] := -1E9;
	end;

	// Apply softmax
	AttentionWeights := SoftmaxAlongDim(Scores, 0); // Changed to Dim=0

	// Apply attention to values
	Result := AttentionWeights.Mult(V);

	AttentionWeights.Free;
	Scores.Free;
end;

function CreateCausalMask(SeqLength: Integer): TDoubleMatrix;
var
	i, j: Integer;
begin
	Result := TDoubleMatrix.Create(SeqLength, SeqLength);

	// Create lower triangular mask (1 = allowed, 0 = masked)
	// Note: In MrMath, [i, j] means column i, row j
	// We want Result[key_position, query_position] where query can attend to key if key <= query
	for i := 0 to SeqLength - 1 do // query position (row)
		for j := 0 to SeqLength - 1 do // key position (column)
			if j <= i then
				Result[j, i] := 1.0 // Allow attention to current and previous positions
			else
				Result[j, i] := 0.0; // Mask future positions
end;

function TPascalGPTAttention.GetTrainableTensors: TArray<TTrainableTensor>;
begin
	// CRITICAL: Ensure we have cached double weights
	// This guarantees Adam optimizer gets the SAME matrix addresses each call
	EnsureDoubleWeights;

	SetLength(Result, 4);

	Result[0].Name := 'Query';
	Result[0].Weight := FWQ64; // Use cached matrix
	Result[0].Grad := FQueryGradients;

	Result[1].Name := 'Key';
	Result[1].Weight := FWK64; // Use cached matrix
	Result[1].Grad := FKeyGradients;

	Result[2].Name := 'Value';
	Result[2].Weight := FWV64; // Use cached matrix
	Result[2].Grad := FValueGradients;

	Result[3].Name := 'Output';
	Result[3].Weight := FWO64; // Use cached matrix
	Result[3].Grad := FOutputGradients;
end;

// RoPE implementation (pairwise) - only Q and K, per head
procedure TPascalGPTAttention.EnsureRopeInvFreq;
var
	i, NumPairs: Integer;
	LnBase: Double;
	h_InvFreq: TArray<Single>;
	h_InvFreqNeg: TArray<Single>;
begin
	if FRopeBase <= 0 then
		FRopeBase := 10000.0;

	NumPairs := FConfig.HeadDim div 2;

	// Build CPU frequency table only once
	if Length(FRopeInvFreq) <> NumPairs then
	begin
		SetLength(FRopeInvFreq, NumPairs);
		LnBase := Ln(FRopeBase);
		for i := 0 to NumPairs - 1 do
			// inv_freq[i] = base ^ (-(2*i)/HeadDim)
			FRopeInvFreq[i] := Exp(-LnBase * (2.0 * i) / FConfig.HeadDim);
	end;

	// Upload GPU buffers whenever CUDA is available and buffers are missing.
	// CRITICAL: At construction time CUDA may not be initialized yet, so we
	// cannot early-exit purely on the CPU array state. We must always check
	// whether the GPU copies need to be (re-)created.
	if not TCUDAContext.IsCUDAAvailable then
		Exit;

	if (Fd_InvFreq <> 0) and (Fd_InvFreqNeg <> 0) then
		Exit; // GPU buffers already allocated

	SetLength(h_InvFreq, NumPairs);
	SetLength(h_InvFreqNeg, NumPairs);
	for i := 0 to NumPairs - 1 do
	begin
		h_InvFreq[i] := FRopeInvFreq[i]; // Convert Double -> Single
		h_InvFreqNeg[i] := -h_InvFreq[i];
	end;

	if Fd_InvFreq <> 0 then
		TCUDAContext.FreeDeviceMemory(Fd_InvFreq);
	if Fd_InvFreqNeg <> 0 then
		TCUDAContext.FreeDeviceMemory(Fd_InvFreqNeg);

	Fd_InvFreq := TCUDAContext.AllocateDeviceMemory(NumPairs * SizeOf(Single));
	Fd_InvFreqNeg := TCUDAContext.AllocateDeviceMemory(NumPairs * SizeOf(Single));
	TCUDAContext.CopyHostToDevice(Fd_InvFreq, @h_InvFreq[0], NumPairs * SizeOf(Single));
	TCUDAContext.CopyHostToDevice(Fd_InvFreqNeg, @h_InvFreqNeg[0], NumPairs * SizeOf(Single));
end;

procedure TPascalGPTAttention.ApplyRoPEPairsInPlace(var M: TDoubleMatrix; const PositionOffset: Integer);
var
	t, i: Integer;
	Pos: Integer;
	Theta, S, c: Double;
	d0, d1: Integer;
	x0, x1: Double;
begin
	// M expected as [HeadDim x SeqLen] => Width=HeadDim, Height=SeqLen
	if not Assigned(M) then
		Exit;
	if (M.Width and 1) <> 0 then
		raise EArgumentException.CreateFmt('RoPE: HeadDim=%d must be even', [M.Width]);

	EnsureRopeInvFreq;

	for t := 0 to M.Height - 1 do
	begin
		if FBatchIsolationEnabled and (FBatchBlockSize > 0) then
			Pos := (PositionOffset + t) mod FBatchBlockSize
		else
			Pos := PositionOffset + t;

		for i := 0 to High(FRopeInvFreq) do
		begin
			Theta := Pos * FRopeInvFreq[i];
			SinCos(Theta, S, c);

			d0 := 2 * i;
			d1 := d0 + 1;

			x0 := M[d0, t];
			x1 := M[d1, t];
			M[d0, t] := x0 * c - x1 * S;
			M[d1, t] := x0 * S + x1 * c;
		end;
	end;
end;

procedure TPascalGPTAttention.ApplyRoPEPairsInverseInPlace(var M: TDoubleMatrix; const PositionOffset: Integer);
var
	t, i, Pos: Integer;
	Theta, S, c: Double;
	d0, d1: Integer;
	x0, x1: Double;
begin
	// Inverse rotation: R(-theta)
	EnsureRopeInvFreq;

	for t := 0 to M.Height - 1 do
	begin
		if FBatchIsolationEnabled and (FBatchBlockSize > 0) then
			Pos := (PositionOffset + t) mod FBatchBlockSize
		else
			Pos := PositionOffset + t;

		for i := 0 to High(FRopeInvFreq) do
		begin
			Theta := Pos * FRopeInvFreq[i];
			SinCos(Theta, S, c);

			d0 := 2 * i;
			d1 := d0 + 1;

			x0 := M[d0, t];
			x1 := M[d1, t];

			// R(-theta)
			M[d0, t] := x0 * c + x1 * S;
			M[d1, t] := -x0 * S + x1 * c;
		end;
	end;
end;

{ ===============================================================================
	Weight Cache Management for Adam Optimizer
	=============================================================================== }

procedure TPascalGPTAttention.SyncFP16FromMaster;
begin
	if (not Assigned(FWQ64)) or FWeights64Dirty then
		Exit;
	FQueryWeights.FromDoubleMatrix(FWQ64);
	FKeyWeights.FromDoubleMatrix(FWK64);
	FValueWeights.FromDoubleMatrix(FWV64);
	FOutputWeights.FromDoubleMatrix(FWO64);
end;

procedure TPascalGPTAttention.InvalidateDoubleWeights;
begin
	FWeights64Dirty := True;
end;

procedure TPascalGPTAttention.EnsureDoubleWeights;
var
	FirstAllocation: Boolean;
begin
	// CRITICAL: Once allocated, NEVER re-allocate to preserve GPU cache identity.
	// The optimizer and GPU cache key on Pointer(FWQ64). Re-allocation would
	// invalidate the cache causing unbounded VRAM growth.
	FirstAllocation := not Assigned(FWQ64);

	if FirstAllocation then
	begin
		// First time: allocate the cache matrices
		FWQ64 := FQueryWeights.ToDoubleMatrix;
		FWK64 := FKeyWeights.ToDoubleMatrix;
		FWV64 := FValueWeights.ToDoubleMatrix;
		FWO64 := FOutputWeights.ToDoubleMatrix;
		FWeights64Dirty := False;
		// Debug: log pointer identity only on first allocation
		AddToLog(Format('[Attention] FWQ64=%p FWK64=%p FWV64=%p FWO64=%p',
			[Pointer(FWQ64), Pointer(FWK64), Pointer(FWV64), Pointer(FWO64)]));
	end
	else if FWeights64Dirty then
	begin
		// Cache exists but is dirty: sync data WITHOUT changing addresses
		// CRITICAL: This preserves memory addresses for GPU cache and Adam's dictionary!
		FQueryWeights.ToDoubleMatrixInPlace(FWQ64);
		FKeyWeights.ToDoubleMatrixInPlace(FWK64);
		FValueWeights.ToDoubleMatrixInPlace(FWV64);
		FOutputWeights.ToDoubleMatrixInPlace(FWO64);
		FWeights64Dirty := False;
	end;
	// If not dirty and already allocated, nothing to do (fast path)
end;

function TPascalGPTAttention.GetCachedQueryWeights: TDoubleMatrix;
begin
	// Ensure cache is populated - returns stable pointer for GPU registration
	EnsureDoubleWeights;
	Result := FWQ64;
end;

function TPascalGPTAttention.GetCachedKeyWeights: TDoubleMatrix;
begin
	EnsureDoubleWeights;
	Result := FWK64;
end;

function TPascalGPTAttention.GetCachedValueWeights: TDoubleMatrix;
begin
	EnsureDoubleWeights;
	Result := FWV64;
end;

function TPascalGPTAttention.GetCachedOutputWeights: TDoubleMatrix;
begin
	EnsureDoubleWeights;
	Result := FWO64;
end;

procedure TPascalGPTAttention.EnsureWorkBuffers(SeqLen: Integer);
begin
	// Only reallocate if SeqLen changed or buffers don't exist
	if (FWorkBufSeqLen = SeqLen) and Assigned(FWorkBuf_Qh) then
		Exit;

	// Free old forward buffers if they exist
	FreeAndNil(FWorkBuf_Qh);
	FreeAndNil(FWorkBuf_Kh);
	FreeAndNil(FWorkBuf_Vh);
	FreeAndNil(FWorkBuf_Scores);

	// Free old backward buffers if they exist
	FreeAndNil(FWorkBuf_dQh);
	FreeAndNil(FWorkBuf_dKh);
	FreeAndNil(FWorkBuf_dVh);
	FreeAndNil(FWorkBuf_dOh);
	FreeAndNil(FWorkBuf_dWh);
	FreeAndNil(FWorkBuf_dScores);

	// Free old softmax backward buffers if they exist
	FreeAndNil(FWorkBuf_SoftmaxDot);
	FreeAndNil(FWorkBuf_SoftmaxTmp);

	// Allocate forward pass buffers for this SeqLen
	// Shape: HeadDim x SeqLen for Q/K/V, SeqLen x SeqLen for Scores
	FWorkBuf_Qh := TDoubleMatrix.Create(FConfig.HeadDim, SeqLen);
	FWorkBuf_Kh := TDoubleMatrix.Create(FConfig.HeadDim, SeqLen);
	FWorkBuf_Vh := TDoubleMatrix.Create(FConfig.HeadDim, SeqLen);
	FWorkBuf_Scores := TDoubleMatrix.Create(SeqLen, SeqLen);

	// Allocate backward pass buffers for this SeqLen
	// Shape: HeadDim x SeqLen for dQ/dK/dV/dO, SeqLen x SeqLen for dWh/dScores
	FWorkBuf_dQh := TDoubleMatrix.Create(FConfig.HeadDim, SeqLen);
	FWorkBuf_dKh := TDoubleMatrix.Create(FConfig.HeadDim, SeqLen);
	FWorkBuf_dVh := TDoubleMatrix.Create(FConfig.HeadDim, SeqLen);
	FWorkBuf_dOh := TDoubleMatrix.Create(FConfig.HeadDim, SeqLen);
	FWorkBuf_dWh := TDoubleMatrix.Create(SeqLen, SeqLen);
	FWorkBuf_dScores := TDoubleMatrix.Create(SeqLen, SeqLen);

	// Allocate softmax backward buffers for this SeqLen
	// Shape: SeqLen x 1 for dot products, SeqLen x SeqLen for intermediate
	FWorkBuf_SoftmaxDot := TDoubleMatrix.Create(1, SeqLen);  // Column vector
	FWorkBuf_SoftmaxTmp := TDoubleMatrix.Create(SeqLen, SeqLen);

	FWorkBufSeqLen := SeqLen;
end;

end.
