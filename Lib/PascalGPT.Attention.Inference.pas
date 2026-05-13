{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	Attention layer for PascalGPT

	Features:
	- Softmax

	# PascalGPT.Attention.Inference  v0.12.26  API: 2025-12-26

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
unit PascalGPT.Attention.Inference;

interface

uses
	System.SysUtils, System.Classes, System.Math,
	System.Generics.Collections,
	Matrix, // MrMath core matrix operations
	PascalGPT.FP16Matrix,
	PascalGPT.CUDA.Math,
	PascalGPT.Types,
	PascalGPT.Helpers,
	PascalGPT.Optimizer,
	PascalGPT.Dataset, // For types and constants
	PascalGPT.Vocabulary, // For integration
	PascalGPT.Embeddings, // For pipeline integration
	PascalGPT.Attention; // Common attention types and functions

type
	// Main self-attention class
	TPascalGPTAttentionInference = class
	private
		FConfig: TAttentionConfig;
		FFullLogLevel: Boolean;
		FQueryWeights: TFP16Matrix; // Query projection: [embed_dim, embed_dim]
		FKeyWeights: TFP16Matrix; // Key projection: [embed_dim, embed_dim]
		FValueWeights: TFP16Matrix; // Value projection: [embed_dim, embed_dim]
		FOutputWeights: TFP16Matrix; // Output projection: [embed_dim, embed_dim]

		// KV Cache for fast autoregressive generation (inference-specific)
		FKCache: TDoubleMatrix; // [EmbedDim x MaxCacheSize]
		FVCache: TDoubleMatrix; // [EmbedDim x MaxCacheSize]
		FCachePosition: Integer; // Current position in cache
		FMaxCacheSize: Integer; // Pre-allocated cache size

		// Cache for Backward pass optimization
		FForwardCache: TAttentionContext;

		// Gradients for backpropagation
		FQueryGradients: TDoubleMatrix;
		FKeyGradients: TDoubleMatrix;
		FValueGradients: TDoubleMatrix;
		FOutputGradients: TDoubleMatrix;

		// Causal mask for autoregressive generation
		FCausalMask: TDoubleMatrix;

		// CRITICAL: Cached Double Weights for Adam Optimizer
		// Problem: GetTrainableTensors creates NEW matrices each call via ToDoubleMatrix
		// This breaks Adam's moment dictionary which uses matrix address as key
		// Solution: Cache the converted weights and reuse same instances
		FWQ64, FWK64, FWV64, FWO64: TDoubleMatrix;
		FWeights64Dirty: Boolean;

		FLog: TStringList; // Processing log
		FUpdateCount: Integer; // Training step counter

		// RoPE
		FRopeBase: Double;
		FRopeInvFreq: TArray<Double>; // length = HeadDim/2 (pairwise)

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
		FWorkBuf_SoftmaxDot: TDoubleMatrix; // [SeqLen x 1] for row-wise dot products
		FWorkBuf_SoftmaxTmp: TDoubleMatrix; // [SeqLen x SeqLen] for intermediate calculations
		// Private methods
		procedure InitializeWeights;
		procedure InitializeCausalMask;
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
		constructor Create(const AConfig: TAttentionConfig);
		destructor Destroy; override;

		// Core functionality - forward and backward passes
		function RunForwardPass(const Input: TDoubleMatrix): TDoubleMatrix;
		function ForwardWithDetails(const Input: TDoubleMatrix; out AttentionWeights: TDoubleMatrix;
			 const PositionOffset: Integer = 0): TDoubleMatrix;

		// Backward pass for training
		// procedure Backward(const Input, GradOutput: TDoubleMatrix; out GradInput: TDoubleMatrix; const PositionOffset: Integer);
		procedure Backward(const Input, GradOutput: TDoubleMatrix; out GradInput: TDoubleMatrix;
			 const PositionOffset: Integer = 0);
		procedure BackwardWithDetails(const Input, AttentionWeights, GradOutput: TDoubleMatrix;
			 out GradInput: TDoubleMatrix; const PositionOffset: Integer = 0);

		// Weight updates and training
		procedure UpdateWeights(LearningRate: Double; Optimizer: TBaseOptimizer = nil);
		procedure ZeroGradients;
		procedure SetDropoutRate(Value: Double);
		procedure ClearCache; // Explicitly free forward cache

		// Utility and debugging methods
		procedure ShowStatistics;
		procedure ShowDetailedStats;
		// procedure TestForward(const TestInput: TDoubleMatrix);
		function VisualizeAttention(const Input: TDoubleMatrix): TDoubleMatrix;

		// Validation methods
		function ValidateAttention: Boolean;
		function TestRoundTrip(const TestInput: TDoubleMatrix): Boolean;

		// Properties for integration
		property FullLog: Boolean read FFullLogLevel;
		property Config: TAttentionConfig read FConfig;
		property QueryWeights: TFP16Matrix read FQueryWeights;
		property KeyWeights: TFP16Matrix read FKeyWeights;
		property ValueWeights: TFP16Matrix read FValueWeights;

		property QueryGradients: TDoubleMatrix read FQueryGradients;
		property KeyGradients: TDoubleMatrix read FKeyGradients;
		property ValueGradients: TDoubleMatrix read FValueGradients;
		property CausalMask: TDoubleMatrix read FCausalMask;
		property ParameterCount: Integer read GetParameterCount;
		property UpdateCount: Integer read FUpdateCount;
		property Log: TStringList read FLog;
		property OutputWeights: TFP16Matrix read FOutputWeights;
		property OutputGradients: TDoubleMatrix read FOutputGradients;
	end;

implementation

{ ===============================================================================
	TPascalGPTAttention Implementation
	=============================================================================== }
constructor TPascalGPTAttentionInference.Create(const AConfig: TAttentionConfig);
begin
	inherited Create;

	// Assign config BEFORE validation to prevent access violation
	FConfig := AConfig;
	FConfig.Validate;

	if (FConfig.HeadDim and 1) <> 0 then
		raise EArgumentException.CreateFmt('Attention: HeadDim=%d must be even for pairwise RoPE', [FConfig.HeadDim]);

	FRopeBase := 10000.0; // LLaMA-style default
	EnsureRopeInvFreq;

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

	if FConfig.UseCausalMask then
		InitializeCausalMask;

	AddToLog(Format('Attention initialized: EmbedDim=%d x %d, %d heads (%d parameters)',
		 [FConfig.EmbedDim, FConfig.EmbedDim, FConfig.NumHeads, GetParameterCount]));
end;

destructor TPascalGPTAttentionInference.Destroy;
begin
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

	if Assigned(FCausalMask) then
		FCausalMask.Free;
	FLog.Free;
	FForwardCache.Clear;
	inherited;
end;

{ ===============================================================================
	Weight Initialization
	Using Kaiming for Q, K, V and Xavier for Output
	(this is a common trick to prevent output logits from exploding initially).
	=============================================================================== }
procedure TPascalGPTAttentionInference.InitializeWeights;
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

	// Zero gradients
	FQueryGradients.SetValue(0.0);
	FKeyGradients.SetValue(0.0);
	FValueGradients.SetValue(0.0);
	FOutputGradients.SetValue(0.0);
end;

procedure TPascalGPTAttentionInference.InitializeCausalMask;
begin
	FCausalMask := CreateCausalMask(FConfig.MaxSeqLength);
	AddToLog(Format('Causal mask initialized for max sequence length: %d', [FConfig.MaxSeqLength]));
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
			if j > i then // Future position - mask it
				AttentionScores[j, i] := -1E9;
	// Note: positions where j <= i are left unchanged (current and past)
end;

{ ===============================================================================
	Forward Pass Implementation
	=============================================================================== }
function TPascalGPTAttentionInference.RunForwardPass(const Input: TDoubleMatrix): TDoubleMatrix;
var
	AttentionWeights: TDoubleMatrix;
begin
	Result := ForwardWithDetails(Input, AttentionWeights);
	if Assigned(AttentionWeights) then
		AttentionWeights.Free;
end;

function TPascalGPTAttentionInference.ForwardWithDetails(const Input: TDoubleMatrix;
	 out AttentionWeights: TDoubleMatrix; const PositionOffset: Integer = 0): TDoubleMatrix;
var
	X, X_Tmp: TDoubleMatrix;
	InputWasTransposed: Boolean;
	lQ, lK, lV: TDoubleMatrix;
	// We keep these locals for the calculations, then transfer ownership to cache
	FinalOutput, ConcatOut, AvgWeights: TDoubleMatrix;
	Scores, Wh, HeadOut: TDoubleMatrix;
	SeqLen: Integer;
	scale: Double;
	WQ_Double, WK_Double, WV_Double, WO_Double: TDoubleMatrix;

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
	UseMask: Boolean;
begin
	// always clear previous cache
	FForwardCache.Clear;

	ValidateInputDimensions(Input);

	AttentionWeights := nil;
	Result := nil;

	X := nil;
	X_Tmp := nil;
	lQ := nil;
	lK := nil;
	lV := nil;
	ConcatOut := nil;
	AvgWeights := nil;
	FinalOutput := nil;
	Scores := nil;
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
		// Use cached double weights
		EnsureDoubleWeights;
		WQ_Double := FWQ64;
		WK_Double := FWK64;
		WV_Double := FWV64;
		WO_Double := FWO64;

		// --- STEP 1: PROJECTIONS ---
		// We use TCUDAMath for potential GPU ACCELERATION
		lQ := TCUDAMath.MatMul(X, WQ_Double, False);
		lK := TCUDAMath.MatMul(X, WK_Double, False);
		lV := TCUDAMath.MatMul(X, WV_Double, False);

		// --- STEP 2: PREPARE OUTPUTS & CACHE ---
		ConcatOut := TDoubleMatrix.Create(FConfig.EmbedDim, SeqLen, 0);
		AvgWeights := TDoubleMatrix.Create(SeqLen, SeqLen, 0);

		// Transfer ConcatOut to Cache immediately
		FForwardCache.ConcatOut := ConcatOut;
		ConcatOut := nil;

		FForwardCache.IsValid := True;
		FForwardCache.SeqLen := SeqLen;
		SetLength(FForwardCache.HeadWeights, FConfig.NumHeads);

		// --- STEP 3: MULTI-HEAD LOOP ---
		// Ensure work buffers are allocated
		EnsureWorkBuffers(SeqLen);

		for h := 0 to FConfig.NumHeads - 1 do
		begin

			// Extract head slices INTO pre-allocated buffers (no allocation!)
			ExtractHeadSliceInto(lQ, FConfig.HeadDim, h, FWorkBuf_Qh);
			ExtractHeadSliceInto(lK, FConfig.HeadDim, h, FWorkBuf_Kh);
			ExtractHeadSliceInto(lV, FConfig.HeadDim, h, FWorkBuf_Vh);

			// RoPE only on Q and K
			if FConfig.UseRoPE then
			begin
				ApplyRoPEPairsInPlace(FWorkBuf_Qh, PositionOffset);
				ApplyRoPEPairsInPlace(FWorkBuf_Kh, PositionOffset);
			end;

			// Scores = Qh * Kh^T
			Scores := FWorkBuf_Qh.MultT2(FWorkBuf_Kh);
			try
				Scores.ScaleInPlace(scale);

				if UseMask then
					ApplyCausalMaskInPlace(Scores); // Modify in-place

				// Wh = softmax(Scores)
				Wh := ApplySoftmax(Scores);

				// Cache Wh
				FForwardCache.HeadWeights[h] := Wh;
				Wh := nil; // Ownership transferred

				// HeadOut = Wh * Vh
				// Use TCUDAMath here too? Training uses it.
				HeadOut := TCUDAMath.MatMul(FForwardCache.HeadWeights[h], FWorkBuf_Vh, False);
				try
					ScatterHeadSlice(HeadOut, FForwardCache.ConcatOut, h, FConfig.HeadDim);
				finally
					HeadOut.Free;
					HeadOut := nil; // Safety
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

		FForwardCache.AttentionWeights := AvgWeights;
		AvgWeights := nil;

		// --- STEP 5: STORE Q, K, V IN CACHE ---
		FForwardCache.Q := lQ;
		lQ := nil;
		FForwardCache.K := lK;
		lK := nil;
		FForwardCache.V := lV;
		lV := nil;

		// --- STEP 6: FINAL PROJECTION ---
		FinalOutput := TCUDAMath.MatMul(FForwardCache.ConcatOut, WO_Double, False);

		AttentionWeights := FForwardCache.AttentionWeights;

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
	end;
end;

{ ===============================================================================
	Attention Computation Methods
	=============================================================================== }
function TPascalGPTAttentionInference.ComputeAttentionScores(const Q, K: TDoubleMatrix): TDoubleMatrix;
begin
	Result := Q.MultT2(K); // Q � K^T (no change needed, dims match with MultT1 projections)
end;

function TPascalGPTAttentionInference.ApplyCausalMask(const AttentionScores: TDoubleMatrix): TDoubleMatrix;
var
	i, j: Integer;
	SeqLen: Integer;
begin
	Result := TDoubleMatrix.Create(AttentionScores.Width, AttentionScores.Height);
	SeqLen := Min(AttentionScores.Width, FCausalMask.Width);

	// Copy scores and apply mask
	for i := 0 to AttentionScores.Height - 1 do // Outer loop over Height (queries)
		for j := 0 to AttentionScores.Width - 1 do // Inner over Width (keys)
		begin
			if (i < SeqLen) and (j < SeqLen) and (FCausalMask[j, i] = 0) then
				// Swapped i/j in mask access for row=query, col=key orientation
				Result[j, i] := -1E9
			else
				Result[j, i] := AttentionScores[j, i]; // Swapped access
		end;
end;

{ ===============================================================================
	Backward Pass Implementation
	=============================================================================== }
procedure TPascalGPTAttentionInference.Backward(const Input, GradOutput: TDoubleMatrix; out GradInput: TDoubleMatrix;
	 const PositionOffset: Integer = 0);
begin
	// 1. Validate Input Dimensions
	ValidateInputDimensions(Input);

	// 2. Ensure we have valid cached data from a recent Forward pass
	if not FForwardCache.IsValid then
		raise EInvalidOpException.Create('Backward called without a valid Forward cache. Call Forward first.');

	// 3. Call the detailed backward pass directly using the Cache.
	// We DO NOT call ForwardWithDetails here (that was the redundancy).
	// We DO NOT need a local AttentionWeights variable because we pass the cached reference.
	// The BackwardWithDetails method will use FForwardCache.Q, .K, .V, .HeadWeights etc.

	BackwardWithDetails(Input, FForwardCache.AttentionWeights, GradOutput, GradInput, PositionOffset);

	// Note: BackwardWithDetails is responsible for calling FForwardCache.Clear
	// at the end of its execution to free memory.
end;

procedure TPascalGPTAttentionInference.BackwardWithDetails(const Input, AttentionWeights, GradOutput: TDoubleMatrix;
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

var
	h: Integer;
	MaskSlice: TDoubleMatrix;
	// Working buffers (aliased to fields for clarity)
	Qh, Kh, Vh: TDoubleMatrix;
	dOh, dVh, dWh, dScores: TDoubleMatrix;
	dQh, dKh: TDoubleMatrix;
	dWq, dWk, dWv: TDoubleMatrix;
	Wh: TDoubleMatrix;
begin
	ValidateInputDimensions(Input);
	MaskSlice := nil;
	InputWasTransposed := False;

	NormalizeShapeInputGradOutput(Input, GradOutput, X, GO, X_Tmp, GO_Tmp, InputWasTransposed, SeqLen);
	EnsureWorkBuffers(SeqLen);

	UseMask := FConfig.UseCausalMask;
	// Inference needs mask slice if using mask.
	if UseMask and Assigned(FCausalMask) then
		MaskSlice := FCausalMask.SubMtx(0, SeqLen - 1, 0, SeqLen - 1);

	scale := 1.0 / Sqrt(FConfig.HeadDim);

	try
		// CACHED weights
		EnsureDoubleWeights;
		WQ_Double := FWQ64;
		WK_Double := FWK64;
		WV_Double := FWV64;
		WO_Double := FWO64;

		// === USE CACHE ===
		ConcatOut := FForwardCache.ConcatOut;

		// dWo = ConcatOut^T * dY
		dWo := ConcatOut.MultT1(GO);

		// dConcatOut = dY * Wo^T
		dConcatOut := GO.MultT2(WO_Double);

		dQ := TDoubleMatrix.Create(FConfig.EmbedDim, SeqLen, 0);
		dK := TDoubleMatrix.Create(FConfig.EmbedDim, SeqLen, 0);
		dV := TDoubleMatrix.Create(FConfig.EmbedDim, SeqLen, 0);

		// === PER-HEAD BACKWARD ===
		for h := 0 to FConfig.NumHeads - 1 do
		begin
			// Setup buffer aliases
			Qh := FWorkBuf_Qh;
			Kh := FWorkBuf_Kh;
			Vh := FWorkBuf_Vh;

			dOh := FWorkBuf_dOh;
			dVh := FWorkBuf_dVh;
			dWh := FWorkBuf_dWh;
			dScores := FWorkBuf_dScores;
			dQh := FWorkBuf_dQh;
			dKh := FWorkBuf_dKh;

			// 1. Extract Slices from Cache INTO buffers
			ExtractHeadSliceInto(FForwardCache.Q, FConfig.HeadDim, h, Qh);
			ExtractHeadSliceInto(FForwardCache.K, FConfig.HeadDim, h, Kh);
			ExtractHeadSliceInto(FForwardCache.V, FConfig.HeadDim, h, Vh);

			// 2. Apply RoPE to Slices (Forward logic did this, but we need fresh rotated Q,K for Backward)
			if FConfig.UseRoPE then
			begin
				ApplyRoPEPairsInPlace(Qh, PositionOffset);
				ApplyRoPEPairsInPlace(Kh, PositionOffset);
			end;

			// Extract dOh into buffer
			ExtractHeadSliceInto(dConcatOut, FConfig.HeadDim, h, dOh);

			// 3. Get Cached Attention Weights (Wh)
			Wh := FForwardCache.HeadWeights[h]; // Note: Wh is reused locally, do not free

			// 4. Backprop through MatMul (V = Wh * Vh) -> dVh = Wh^T * dOh
			var
				dVh_Alloc, dWh_Alloc, dQh_Alloc, dKh_Alloc: TDoubleMatrix;
			begin
				// ... (Setup Qh, Kh, Vh buffers as above) ...

				dVh_Alloc := Wh.MultT1(dOh);
				// Accumulate dVh_Alloc into dV immediately?
				ScatterHeadSliceAdd(dVh_Alloc, dV, h, FConfig.HeadDim);
				dVh_Alloc.Free;

				dWh_Alloc := dOh.MultT2(Vh);

				// Softmax Backward into FWorkBuf_dScores
				SoftmaxBackwardRowWiseInto(Wh, dWh_Alloc, dScores, FWorkBuf_SoftmaxDot, FWorkBuf_SoftmaxTmp);
				dWh_Alloc.Free;

				if Assigned(MaskSlice) then
					dScores.ElementWiseMultInPlace(MaskSlice);

				dScores.ScaleInPlace(scale);

				dQh_Alloc := dScores.Mult(Kh);
				dKh_Alloc := dScores.MultT1(Qh);

				if FConfig.UseRoPE then
				begin
					ApplyRoPEPairsInverseInPlace(dQh_Alloc, PositionOffset);
					ApplyRoPEPairsInverseInPlace(dKh_Alloc, PositionOffset);
				end;

				ScatterHeadSliceAdd(dQh_Alloc, dQ, h, FConfig.HeadDim);
				ScatterHeadSliceAdd(dKh_Alloc, dK, h, FConfig.HeadDim);

				dQh_Alloc.Free;
				dKh_Alloc.Free;
			end;
		end;

		// === WEIGHT GRADIENTS ===
		dWq := X.MultT1(dQ);
		dWk := X.MultT1(dK);
		dWv := X.MultT1(dV);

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
		dXq := dQ.MultT2(WQ_Double);
		dXk := dK.MultT2(WK_Double);
		dXv := dV.MultT2(WV_Double);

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
		if Assigned(MaskSlice) then
			MaskSlice.Free;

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

		// Don't free WQ/K/V/O_Double as they are cached
		// WQ_Double.Free; -> NO!

		// IMPORTANT: Clear the cache at the end of Backward
		FForwardCache.Clear;
	end;
end;

{ ===============================================================================
	Weight Updates and Gradient Management
	=============================================================================== }
procedure TPascalGPTAttentionInference.ClearCache;
begin
	FForwardCache.Clear;
end;

procedure TPascalGPTAttentionInference.ZeroGradients;
begin
	// Reset all gradient matrices to zero before a new optimization step
	FQueryGradients.SetValue(0.0);
	FKeyGradients.SetValue(0.0);
	FValueGradients.SetValue(0.0);
	FOutputGradients.SetValue(0.0);
end;

// In Implementation
procedure TPascalGPTAttentionInference.UpdateWeights(LearningRate: Double; Optimizer: TBaseOptimizer = nil);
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

		// Perform the optimizer step (updates the double matrices in-place)
		Optimizer.Step(Tensors);

		// CRITICAL: Sync changes back to FP16 weights
		// The optimizer modified FWQ64, FWK64, FWV64, FWO64 in-place
		// We need to copy those changes back to the FP16 storage
		FQueryWeights.FromDoubleMatrix(FWQ64);
		FKeyWeights.FromDoubleMatrix(FWK64);
		FValueWeights.FromDoubleMatrix(FWV64);
		FOutputWeights.FromDoubleMatrix(FWO64);

		// Mark cache as dirty so it gets rebuilt next time if needed
		InvalidateDoubleWeights;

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

procedure TPascalGPTAttentionInference.SetDropoutRate(Value: Double);
begin
	if (Value < 0.0) or (Value >= 1.0) then
		Exit; // Safety check
	FConfig.DropoutRate := Value;
end;

{ ===============================================================================
	Debug and Visualization Utilities
	=============================================================================== }
procedure TPascalGPTAttentionInference.ShowStatistics;
begin
	AddToLog(Format('=== Attention Stats (Heads=%d) ===', [FConfig.NumHeads]));
	AddToLog(Format('EmbedDim: %d | Parameters: %d | Updates: %d', [FConfig.EmbedDim, GetParameterCount, FUpdateCount]));
	AddToLog(Format('Mean(Q)=%.6f  Mean(K)=%.6f  Mean(V)=%.6f', [FQueryWeights.Mean, FKeyWeights.Mean,
		 FValueWeights.Mean]));
	AddToLog('');
end;

procedure TPascalGPTAttentionInference.ShowDetailedStats;
begin
	AddToLog('=== Detailed Attention Weight Stats ===');
	AddToLog(Format('Query:  mean=%.6f  std=%.6f', [FQueryWeights.Mean, 0.0]));
	AddToLog(Format('Key:    mean=%.6f  std=%.6f', [FKeyWeights.Mean, 0.0]));
	AddToLog(Format('Value:  mean=%.6f  std=%.6f', [FValueWeights.Mean, 0.0]));
	AddToLog(Format('Output: mean=%.6f  std=%.6f', [FOutputWeights.Mean, 0.0]));
	AddToLog('');
end;

function TPascalGPTAttentionInference.VisualizeAttention(const Input: TDoubleMatrix): TDoubleMatrix;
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

function TPascalGPTAttentionInference.ValidateAttention: Boolean;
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

function TPascalGPTAttentionInference.TestRoundTrip(const TestInput: TDoubleMatrix): Boolean;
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
procedure TPascalGPTAttentionInference.ValidateInputDimensions(const Input: TDoubleMatrix);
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

function TPascalGPTAttentionInference.GetParameterCount: Integer;
begin
	Result := FConfig.GetParameterCount;
end;

procedure TPascalGPTAttentionInference.AddToLog(const Message: string);
begin
	FLog.Add(Format('%s', [TimeToStr(Now), Message]));
end;

// Placeholder implementations for multi-head reshaping (would need full implementation)
function TPascalGPTAttentionInference.ReshapeForMultiHead(const X: TDoubleMatrix): TDoubleMatrix;
begin
	// For now, return copy - would need proper multi-head reshaping
	Result := TDoubleMatrix.Create(X.Width, X.Height);
	for var i := 0 to X.Height - 1 do // Adjusted loop for new orientation
		for var j := 0 to X.Width - 1 do
			Result[j, i] := X[j, i];
end;

function TPascalGPTAttentionInference.ReshapeFromMultiHead(const X: TDoubleMatrix): TDoubleMatrix;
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
	// Compute Q � K^T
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

function TPascalGPTAttentionInference.GetTrainableTensors: TArray<TTrainableTensor>;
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
procedure TPascalGPTAttentionInference.EnsureRopeInvFreq;
var
	i, NumPairs: Integer;
	LnBase: Double;
begin
	if FRopeBase <= 0 then
		FRopeBase := 10000.0;

	NumPairs := FConfig.HeadDim div 2;
	if Length(FRopeInvFreq) = NumPairs then
		Exit;

	SetLength(FRopeInvFreq, NumPairs);
	LnBase := Ln(FRopeBase);

	for i := 0 to NumPairs - 1 do
		// inv_freq[i] = base ^ (-(2*i)/HeadDim)
		FRopeInvFreq[i] := Exp(-LnBase * (2.0 * i) / FConfig.HeadDim);
end;

procedure TPascalGPTAttentionInference.ApplyRoPEPairsInPlace(var M: TDoubleMatrix; const PositionOffset: Integer);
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

procedure TPascalGPTAttentionInference.ApplyRoPEPairsInverseInPlace(var M: TDoubleMatrix;
	 const PositionOffset: Integer);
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

procedure TPascalGPTAttentionInference.InvalidateDoubleWeights;
begin
	FWeights64Dirty := True;
end;

procedure TPascalGPTAttentionInference.EnsureDoubleWeights;
begin
	// If cache exists and is valid, nothing to do
	if (not FWeights64Dirty) and Assigned(FWQ64) then
		Exit;

	// First time: allocate the cache matrices
	if not Assigned(FWQ64) then
	begin
		FWQ64 := FQueryWeights.ToDoubleMatrix;
		FWK64 := FKeyWeights.ToDoubleMatrix;
		FWV64 := FValueWeights.ToDoubleMatrix;
		FWO64 := FOutputWeights.ToDoubleMatrix;
	end
	else
	begin
		// Cache exists but is dirty: sync data WITHOUT changing addresses
		// CRITICAL: This preserves memory addresses for Adam's dictionary!
		FQueryWeights.ToDoubleMatrixInPlace(FWQ64);
		FKeyWeights.ToDoubleMatrixInPlace(FWK64);
		FValueWeights.ToDoubleMatrixInPlace(FWV64);
		FOutputWeights.ToDoubleMatrixInPlace(FWO64);
	end;

	FWeights64Dirty := False;
end;

procedure TPascalGPTAttentionInference.EnsureWorkBuffers(SeqLen: Integer);
begin
	// Only reallocate if size changed
	if FWorkBufSeqLen = SeqLen then
		Exit;

	FWorkBufSeqLen := SeqLen;

	// Forward buffers
	FreeAndNil(FWorkBuf_Qh);
	FreeAndNil(FWorkBuf_Kh);
	FreeAndNil(FWorkBuf_Vh);
	FreeAndNil(FWorkBuf_Scores);

	// [HeadDim x SeqLen]
	FWorkBuf_Qh := TDoubleMatrix.Create(FConfig.HeadDim, SeqLen);
	FWorkBuf_Kh := TDoubleMatrix.Create(FConfig.HeadDim, SeqLen);
	FWorkBuf_Vh := TDoubleMatrix.Create(FConfig.HeadDim, SeqLen);

	// [SeqLen x SeqLen]
	FWorkBuf_Scores := TDoubleMatrix.Create(SeqLen, SeqLen);

	// Backward buffers
	FreeAndNil(FWorkBuf_dQh);
	FreeAndNil(FWorkBuf_dKh);
	FreeAndNil(FWorkBuf_dVh);
	FreeAndNil(FWorkBuf_dOh);
	FreeAndNil(FWorkBuf_dWh);
	FreeAndNil(FWorkBuf_dScores);

	FWorkBuf_dQh := TDoubleMatrix.Create(FConfig.HeadDim, SeqLen);
	FWorkBuf_dKh := TDoubleMatrix.Create(FConfig.HeadDim, SeqLen);
	FWorkBuf_dVh := TDoubleMatrix.Create(FConfig.HeadDim, SeqLen);
	FWorkBuf_dOh := TDoubleMatrix.Create(FConfig.HeadDim, SeqLen);

	// [SeqLen x SeqLen]
	FWorkBuf_dWh := TDoubleMatrix.Create(SeqLen, SeqLen);
	FWorkBuf_dScores := TDoubleMatrix.Create(SeqLen, SeqLen);

	// Softmax backward buffers
	FreeAndNil(FWorkBuf_SoftmaxDot);
	FreeAndNil(FWorkBuf_SoftmaxTmp);

	// [1 x SeqLen]
	FWorkBuf_SoftmaxDot := TDoubleMatrix.Create(1, SeqLen);
	// [SeqLen x SeqLen]
	FWorkBuf_SoftmaxTmp := TDoubleMatrix.Create(SeqLen, SeqLen);
end;

end.
