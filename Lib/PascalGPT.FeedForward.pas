{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	Feed Forward Network for PascalGPT

	Features:
	- Feed Forward Network & Backwards

	# PascalGPT.FeedForward  v0.11.2  API: 2025-11-14

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(rows, cols). Source:	https://github.com/mikerabat/mrmath/wiki
	===============================================================================
	 MrMath stores matrices as Width×Height (columns×rows).
	 We conceptually treat rows as time (seq_len) and columns as features.

	Feed Forward math:
	H=X⋅W1+b1
	Y=H⋅W2+b2

	Derivates:

	dW2 =H^T⋅dY
	dW1=X^T⋅dH
	T
	dH=dY⋅W
	2

	W1 for [EmbedDim, HiddenDim]
	W2 for [HiddenDim, EmbedDim]
}
unit PascalGPT.FeedForward;

interface

uses
	System.SysUtils,
	System.Classes,
	System.Math,
	System.TypInfo,
	System.Generics.Collections,
	RandomEng,
	Matrix,
	PascalGPT.FP16Matrix,
	PascalGPT.CUDA,
	PascalGPT.CUDA.Math,
	PascalGPT.CUDA.Kernels,
	PascalGPT.Types,
	PascalGPT.Helpers,
	PascalGPT.Dataset,
	PascalGPT.Vocabulary,
	PascalGPT.Embeddings;

type
	// Main feed forward network class
	TPascalGPTFeedForward = class
	private
		FConfig: TFeedForwardConfig;
		FWeights1: TFP16Matrix; // First linear layer: EmbedDim -> HiddenDim
		FWeights2: TFP16Matrix; // Second linear layer: HiddenDim -> EmbedDim
		FBias1: TDoubleMatrix; // Bias for first layer (1 x HiddenDim)
		FBias2: TDoubleMatrix; // Bias for second layer (1 x EmbedDim)
		FGradients1: TDoubleMatrix; // Gradients for weights1 (backprop)
		FGradients2: TDoubleMatrix; // Gradients for weights2 (backprop)
		FGradBias1: TDoubleMatrix; // Gradients for bias1 (backprop)
		FGradBias2: TDoubleMatrix; // Gradients for bias2 (backprop)
		FUpdateCount: Integer; // Training step counter
		FUseCUDA: Boolean;
		FLogger: TStringList;
		FFullLogLevel: Boolean;
		// Cached FP64 weights (avoids repeated FP16->FP64 conversion)
		FW1_64: TDoubleMatrix;
		FW2_64: TDoubleMatrix;
		FWeights64Dirty: Boolean;

		// GPU-cached weights (avoids re-uploading weights each forward)
		Fd_W1: TDeviceMatrix;
		Fd_W2: TDeviceMatrix;
		Fd_Bias1: TDeviceMatrix;  // GPU-cached bias1
		Fd_Bias2: TDeviceMatrix;  // GPU-cached bias2
		FGPUWeightsDirty: Boolean;
		// GPU forward cache for GPU backward
		FForwardCacheGPUValid: Boolean;
		Fd_InputCache: TDeviceMatrix;
		Fd_PreActCache: TDeviceMatrix;
		Fd_HiddenActCache: TDeviceMatrix;
		// Private methods
		procedure InitializeWeights;
		procedure AddToLog(const AText: string; Display: Boolean = true);
		function ApplyActivation(const X: TDoubleMatrix): TDoubleMatrix;
		function ApplyActivationDerivative(const Activated: TDoubleMatrix): TDoubleMatrix;
		procedure ValidateInputDimensions(const Input: TDoubleMatrix);
		function GetParameterCount: Integer;
		procedure EnsureDoubleWeights;
		procedure ClearGPUForwardCache;
	public
		procedure InvalidateDoubleWeights;
		constructor Create(const AConfig: TFeedForwardConfig);
		destructor Destroy; override;
		// Access cached FP64 weights (stable identity for GPU cache/optimizer)
		function GetCachedWeights1: TDoubleMatrix;
		function GetCachedWeights2: TDoubleMatrix;

		// Core functionality - forward and backward passes
		function RunForwardPass(const Input: TDoubleMatrix): TDoubleMatrix;
		function ForwardWithDetails(const Input: TDoubleMatrix; out HiddenActivations: TDoubleMatrix): TDoubleMatrix;

		// GPU-resident forward pass with pre-activation cache (for backward)
		function ForwardGPU_WithCache(const d_Input: TDeviceMatrix; 
			out d_Output, d_PreActivation: TDeviceMatrix): Boolean;
		// GPU-resident forward with persistent cache for GPU backward
		function ForwardGPU_WithCacheGPU(const d_Input: TDeviceMatrix; out d_Output: TDeviceMatrix): Boolean;
		// Practical GPU-optimized forward: TDoubleMatrix in/out, hidden stays on GPU
		function ForwardGPUOptimized(const Input: TDoubleMatrix): TDoubleMatrix;

		// Pure GPU forward: d_Input -> d_Output (no CPU transfers)
		function ForwardGPU(const d_Input: TDeviceMatrix; out d_Output: TDeviceMatrix): Boolean;

		// Backward pass for training
		procedure Backward(Input, GradOutput: TDoubleMatrix; out GradInput: TDoubleMatrix);
		procedure BackwardWithDetails(const Input, HiddenActivations, GradOutput: TDoubleMatrix; out GradInput: TDoubleMatrix);
		// GPU backward (requires ForwardGPU_WithCacheGPU)
		function BackwardGPU(const d_GradOutput: TDeviceMatrix; out d_GradInput: TDeviceMatrix): Boolean;

		// Weight updates and training
		procedure UpdateWeights(LearningRate: Double);
		procedure ZeroGradients;
		procedure ApplyGradientClipping(MaxNorm: Double);
		procedure SetDropoutRate(Value: Double);
		procedure ClearCache; // For interface consistency

		// Utility and debugging methods
		procedure ShowStatistics;
		procedure ShowDetailedStats;
		procedure TestForward(const TestInput: TDoubleMatrix);

		// Validation methods
		function ValidateFeedForward: Boolean;
		function TestRoundTrip(const TestInput: TDoubleMatrix): Boolean;

		// Properties for integration
		property FullLog: boolean read FFullLogLevel;
		property Config: TFeedForwardConfig read FConfig;
		property Weights1: TFP16Matrix read FWeights1;
		property Weights2: TFP16Matrix read FWeights2;
		property Bias1: TDoubleMatrix read FBias1;
		property Bias2: TDoubleMatrix read FBias2;
		property Gradients1: TDoubleMatrix read FGradients1;
		property Gradients2: TDoubleMatrix read FGradients2;
		property GradBias1: TDoubleMatrix read FGradBias1;
		property GradBias2: TDoubleMatrix read FGradBias2;
		property ParameterCount: Integer read GetParameterCount;
		property UpdateCount: Integer read FUpdateCount;
	end;

implementation

var
  // Deterministic per-process counter to avoid identical initialization across layers.
	GFeedForwardInitSerial: Integer = 0;

// =============================================================================
// Utility Functions - Activation Functions and Broadcasting
// =============================================================================

function FP16GlobalStd(const W: TFP16Matrix; const Mu: Double): Double;
var
  x, y: Integer;
  n: Int64;
  acc: Extended;
  v: Double;
begin
  n := Int64(W.Width) * Int64(W.Height);
  if n <= 0 then
    Exit(0.0);

  acc := 0.0;
  for y := 0 to W.Height - 1 do
    for x := 0 to W.Width - 1 do
    begin
      v := W[x, y]; // Uses getter (Half -> Single)
      acc := acc + (v - Mu) * (v - Mu);
    end;

  Result := Sqrt(acc / n);
end;

// Rectified Linear Unit - ReLU(x)=max(0,x)
procedure ReLUActivation(var X: Double);
begin
	if X < 0 then
		X := 0;
end;

function ReLUDerivative(X: Double): Double;
begin
	if X > 0 then
		Result := 1.0
	else
		Result := 0.0;
end;

// Gaussian Error Linear Unit - GELU(x)=x⋅Φ(x)
procedure GELUActivation(var X: Double);
begin
	X := 0.5 * X * (1 + Tanh(Sqrt(2 / PI) * (X + 0.044715 * Power(X, 3))));
end;

function GELUDerivative(X: Double): Double;
const
	SQRT_2_DIV_PI = 0.7978845608; // Sqrt(2 / PI)
	COEFF = 0.044715;
var
	x_cubed: Double;
	inner: Double;
	tanh_val: Double;
	sech_val: Double;
	sigmoid_approx: Double;
	derivative_inner: Double;
begin
	x_cubed := X * X * X;
	inner := SQRT_2_DIV_PI * (X + COEFF * x_cubed);
	tanh_val := Tanh(inner);
	sigmoid_approx := 0.5 * (1 + tanh_val);
	sech_val := 1 - tanh_val * tanh_val;
	derivative_inner := SQRT_2_DIV_PI * (1 + 3 * COEFF * X * X);
	Result := sigmoid_approx + 0.5 * X * sech_val * derivative_inner;
end;

// Google Swish - Swish(x)=x⋅σ(x)
procedure SwishActivation(var X: Double);
begin
	X := X / (1 + Exp(-X)); // x * sigmoid(x)
end;

function SwishDerivative(X: Double): Double;
var
	sig_x: Double;
begin
	sig_x := 1 / (1 + Exp(-X));
	Result := sig_x + X * sig_x * (1 - sig_x);
end;

// Leaky ReLU - f(x) = max(α*x, x). Common α = 0.01
procedure LeakyReLUActivation(var X: Double);
const
	Alpha = 0.01; // The "leakiness" factor
begin
	if X < 0 then
		X := Alpha * X;
end;

function LeakyReLUDerivative(X: Double): Double;
const
	Alpha = 0.01;
begin
	if X > 0 then
		Result := 1.0
	else
		Result := Alpha;
end;

// ELU (Exponential Linear Unit) - f(x) = x if x > 0, else α*(exp(x) - 1). Common α = 1.0
procedure ELUActivation(var X: Double);
const
	Alpha = 1.0;
begin
	if X < 0 then
		X := Alpha * (Exp(X) - 1);
end;

function ELUDerivative(X: Double): Double;
const
	Alpha = 1.0;
begin
	if X > 0 then
		Result := 1.0
	else
		Result := Alpha * Exp(X);
end;

// SELU (Scaled Exponential Linear Unit) - Self-Normalizing
// f(x) = λ*x if x > 0, else λ*α*(exp(x) - 1)
// α and λ are fixed constants for self-normalization.
procedure SELUActivation(var X: Double);
begin
	if X < 0 then
		X := Lambda * Alpha * (Exp(X) - 1)
	else
		X := Lambda * X;
end;

function SELUDerivative(X: Double): Double;
begin
	if X > 0 then
		Result := Lambda
	else
		Result := Lambda * Alpha * Exp(X);
end;

{ ===============================================================================
	TPascalGPTFeedForward Implementation
	=============================================================================== }

constructor TPascalGPTFeedForward.Create(const AConfig: TFeedForwardConfig);
begin
	inherited Create;
	FConfig := AConfig;
	FConfig.Validate;
	Self.FLogger := AConfig.Logger;

	FUpdateCount := 0;
  FUseCUDA := AConfig.IsCudaAvailable;

	// Initialize matrices
	FBias1 := TDoubleMatrix.Create(FConfig.HiddenDim, 1); // width=HiddenDim, height=1
	FBias2 := TDoubleMatrix.Create(FConfig.EmbedDim, 1); // width=EmbedDim, height=1
	FGradients1 := TDoubleMatrix.Create(FConfig.HiddenDim, FConfig.EmbedDim);
	FGradients2 := TDoubleMatrix.Create(FConfig.EmbedDim, FConfig.HiddenDim);
	FGradBias1 := TDoubleMatrix.Create(FConfig.HiddenDim, 1); // width=HiddenDim, height=1
	FGradBias2 := TDoubleMatrix.Create(FConfig.EmbedDim, 1); // width=EmbedDim, height=1

	// Cached FP64 weights
	FW1_64 := nil;
	FW2_64 := nil;
	FWeights64Dirty := True;

	// GPU weight cache (kept on GPU until UpdateWeights invalidates them)
	Fd_W1 := TDeviceMatrix.Empty;
	Fd_W2 := TDeviceMatrix.Empty;
	FGPUWeightsDirty := True;
	FForwardCacheGPUValid := False;
	Fd_InputCache := TDeviceMatrix.Empty;
	Fd_PreActCache := TDeviceMatrix.Empty;
	Fd_HiddenActCache := TDeviceMatrix.Empty;

	InitializeWeights;
	//Writeln(Format('FeedForward initialized: Using GPU: %s EmbedDim=%d x HiddenDim=%d -> HiddenDim=%d x EmbedDim=%d (%d parameters)',
	//	 [BoolToStr(FConfig.IsCudaAvailable, True), FConfig.EmbedDim, FConfig.HiddenDim, FConfig.HiddenDim, FConfig.EmbedDim, GetParameterCount]));
end;

destructor TPascalGPTFeedForward.Destroy;
begin
	FWeights1.Free;
	FWeights2.Free;
	FBias1.Free;
	FBias2.Free;
	FGradients1.Free;
	FGradients2.Free;
	FGradBias1.Free;
	FGradBias2.Free;
	// Free cached FP64 weights
	FW1_64.Free;
	FW2_64.Free;
	// Free GPU-cached weights and biases
	if Fd_W1.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_W1);
	if Fd_W2.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_W2);
	if Fd_Bias1.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_Bias1);
	if Fd_Bias2.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_Bias2);
	ClearGPUForwardCache;
	inherited;
end;

{ ===============================================================================
	Weight Initialization
	=============================================================================== }
procedure TPascalGPTFeedForward.InitializeWeights;
var
    BaseSeed: Integer;
    Weight1Mean, Weight2Mean: Double;
    ResidualScale: Double;
    X, Y: Integer;
begin
    Inc(GFeedForwardInitSerial);
    BaseSeed := 12345 + (GFeedForwardInitSerial * 1000);

    // 1. Cleanup: Free old weights if re-initializing
    FreeAndNil(FWeights1);
    FreeAndNil(FWeights2);

    // 2. Create the Matrices (Allocates memory)
    // W1: [HiddenDim x EmbedDim]
    FWeights1 := TFP16Matrix.Create(FConfig.HiddenDim, FConfig.EmbedDim);

    // W2: [EmbedDim x HiddenDim]
    FWeights2 := TFP16Matrix.Create(FConfig.EmbedDim, FConfig.HiddenDim);

    // 3. Initialize both with He (Kaiming) Uniform
    // W1 -> FanIn = EmbedDim
    FWeights1.InitWeights(FConfig.EmbedDim, FConfig.HiddenDim, wimHe, BaseSeed);

    // W2 -> FanIn = HiddenDim. Using wimXavier instead of wimHe because
    // output projections usually benefit from more conservative initializations.
    FWeights2.InitWeights(FConfig.HiddenDim, FConfig.EmbedDim, wimXavier, BaseSeed + 1);

    // 4. Apply GPT-2 scaled init to W2 (output/residual projection only).
    // Residual stream projections accumulate gradients across all transformer layers,
    // causing the output weight norm to dominate (~63% observed). Scaling by
    // 1/sqrt(2*NumLayers) corrects the initial magnitude per the GPT-2 paper (Appendix B).
    if FConfig.NumLayers > 1 then
    begin
        ResidualScale := 1.0 / Sqrt(2.0 * FConfig.NumLayers);
        for Y := 0 to FWeights2.Height - 1 do
            for X := 0 to FWeights2.Width - 1 do
                FWeights2[X, Y] := FWeights2[X, Y] * ResidualScale;
    end;

    // Biases stay at zero
    FBias1.SetValue(0.0);
    FBias2.SetValue(0.0);

    // Gradients
    ZeroGradients;

    Weight1Mean := FWeights1.Mean;
    Weight2Mean := FWeights2.Mean;
    AddToLog(Format('FeedForward: Initial weight means - W1: %.6f, W2: %.6f', [Weight1Mean, Weight2Mean]));
    AddToLog('FeedForward Weights initialized using He (W1) and Xavier (W2) + GPT-2 scaled init for W2.');
    if not FConfig.UseBias then
        AddToLog('FeedForward: UseBias is false, bias terms will be ignored.');
end;

{ ===============================================================================
	Double Weight Caching (avoids repeated FP16->FP64 conversion)
	=============================================================================== }

procedure TPascalGPTFeedForward.EnsureDoubleWeights;
var
	FirstAllocation: Boolean;
begin
	// CRITICAL: Once allocated, NEVER re-allocate to preserve GPU cache identity.
	// The optimizer and GPU cache key on Pointer(FW1_64). Re-allocation would
	// invalidate the cache causing unbounded VRAM growth.
	FirstAllocation := not Assigned(FW1_64);

	if FirstAllocation then
	begin
		// First time: allocate the cache matrices
		FW1_64 := FWeights1.ToDoubleMatrix;
		FW2_64 := FWeights2.ToDoubleMatrix;
		FWeights64Dirty := False;
		// Debug: log pointer identity only on first allocation
		{$IFDEF DEBUGLOG}
		AddToLog(Format('[FFN] FW1_64=%p FW2_64=%p', [Pointer(FW1_64), Pointer(FW2_64)]));
    {$ENDIF}
	end
	else if FWeights64Dirty then
	begin
		// Cache exists but is dirty: sync data WITHOUT changing addresses
		// This preserves memory addresses for GPU cache and Adam's dictionary
		FWeights1.ToDoubleMatrixInPlace(FW1_64);
		FWeights2.ToDoubleMatrixInPlace(FW2_64);
		FWeights64Dirty := False;
	end;
	// If not dirty and already allocated, nothing to do (fast path)
end;

procedure TPascalGPTFeedForward.InvalidateDoubleWeights;
begin
	FWeights64Dirty := True;
end;

procedure TPascalGPTFeedForward.ClearGPUForwardCache;
begin
	if FForwardCacheGPUValid then
	begin
		TCUDAMath.FreeDeviceMatrix(Fd_InputCache);
		TCUDAMath.FreeDeviceMatrix(Fd_PreActCache);
		TCUDAMath.FreeDeviceMatrix(Fd_HiddenActCache);
		FForwardCacheGPUValid := False;
	end;
end;

function TPascalGPTFeedForward.GetCachedWeights1: TDoubleMatrix;
begin
	EnsureDoubleWeights;
	Result := FW1_64;
end;

function TPascalGPTFeedForward.GetCachedWeights2: TDoubleMatrix;
begin
	EnsureDoubleWeights;
	Result := FW2_64;
end;

{ ===============================================================================
	Forward Pass Implementation
	=============================================================================== }

function TPascalGPTFeedForward.RunForwardPass(const Input: TDoubleMatrix): TDoubleMatrix;
var
	HiddenActivations: TDoubleMatrix;
begin
  HiddenActivations := nil;
	try
		Result := ForwardWithDetails(Input, HiddenActivations);
		// FFN must preserve shape (Width x Height)
		//Assert(Result.Width = Input.Width,  'FFN: width changed unexpectedly');
		//Assert(Result.Height = Input.Height,'FFN: height changed unexpectedly');
  finally
			HiddenActivations.Free;
  end;
end;

function TPascalGPTFeedForward.ForwardWithDetails(
  const Input: TDoubleMatrix; out HiddenActivations: TDoubleMatrix): TDoubleMatrix;
var
  Hidden: TDoubleMatrix;
  W1_Double, W2_Double: TDoubleMatrix;
begin
  // caller owns HiddenActivations; do NOT free it here
  HiddenActivations := nil;

  ValidateInputDimensions(Input);

  // Use cached double weights (avoids repeated FP16->FP64 conversion)
  EnsureDoubleWeights;
  W1_Double := FW1_64;
  W2_Double := FW2_64;

  // Layer 1: X * W1 + b1, activation
  Hidden := TCUDAMath.MatMul(Input, W1_Double, False);
  try
    if FConfig.UseBias then
      AddBroadcastInplace(Hidden, FBias1, baRow, FUseCUDA);
    HiddenActivations := ApplyActivation(Hidden); // allocates; caller must free
  finally
    Hidden.Free;
  end;

  // Layer 2: H * W2 + b2
  // Note: W1_Double and W2_Double are aliases to cached FW1_64/FW2_64, do NOT free
  Result := TCUDAMath.MatMul(HiddenActivations, W2_Double, False);
  if FConfig.UseBias then
    AddBroadcastInplace(Result, FBias2, baRow, FUseCUDA);
end;

function TPascalGPTFeedForward.ForwardGPU_WithCache(const d_Input: TDeviceMatrix;
  out d_Output, d_PreActivation: TDeviceMatrix): Boolean;
var
  d_Hidden, d_HiddenCopy: TDeviceMatrix;
  d_W1, d_W2, d_B1, d_B2: TDeviceMatrix;
  W1_Double, W2_Double: TDoubleMatrix;
  Scale1, Scale2: Single;
begin
  Result := False;
  d_Output := TDeviceMatrix.Empty;
  d_PreActivation := TDeviceMatrix.Empty;

  if not d_Input.IsValid then
    Exit;

  // Ensure weights are on GPU
  EnsureDoubleWeights;
  W1_Double := FW1_64;
  W2_Double := FW2_64;

  if not TCUDAMath.MatrixToDeviceMatrix(W1_Double, d_W1) then Exit;
  if not TCUDAMath.MatrixToDeviceMatrix(W2_Double, d_W2) then Exit;
  if not TCUDAMath.MatrixToDeviceMatrix(FBias1, d_B1) then Exit;
  if not TCUDAMath.MatrixToDeviceMatrix(FBias2, d_B2) then Exit;

  // Layer 1: Hidden = Input * W1
  if not TCUDAMath.MatMulDeviceToDevice(d_Input, d_W1, False, False, d_Hidden) then
  begin
    AddToLog('[ForwardGPU_WithCache] Layer 1 MatMul failed');
    Exit;
  end;

  // Scale and Bias 1
  Scale1 := 1.0; // Removed incorrect scaling 1.0 / Sqrt(FConfig.HiddenDim)
  TCUDAMath.ScaleInplaceGPU(d_Hidden.d_Ptr, d_Hidden.Width * d_Hidden.Height, Scale1);
  if FConfig.UseBias then
    TCUDAMath.AddBiasRowGPU(d_Hidden, d_B1.d_Ptr);

  // Save pre-activation for backward pass (clone before GELU)
  d_PreActivation.d_Ptr := TCUDAMath.MemoryPool.GetBuffer(d_Hidden.ByteSize);
  d_PreActivation.Width := d_Hidden.Width;
  d_PreActivation.Height := d_Hidden.Height;
  d_PreActivation.ElementSize := d_Hidden.ElementSize;
  TCUDAContext.CopyDeviceToDevice(d_PreActivation.d_Ptr, d_Hidden.d_Ptr, d_Hidden.ByteSize);

  // Clone for GELU (inplace operation)
  d_HiddenCopy.d_Ptr := TCUDAMath.MemoryPool.GetBuffer(d_Hidden.ByteSize);
  d_HiddenCopy.Width := d_Hidden.Width;
  d_HiddenCopy.Height := d_Hidden.Height;
  d_HiddenCopy.ElementSize := d_Hidden.ElementSize;
  TCUDAContext.CopyDeviceToDevice(d_HiddenCopy.d_Ptr, d_Hidden.d_Ptr, d_Hidden.ByteSize);

  // Apply GELU activation (inplace on d_HiddenCopy)
  if FConfig.ActivationType = actGELU then
  begin
    if not TCUDAMath.GELUInplace(d_HiddenCopy) then
    begin
      AddToLog('[ForwardGPU_WithCache] GELU failed');
      TCUDAMath.FreeDeviceMatrix(d_HiddenCopy);
      TCUDAMath.FreeDeviceMatrix(d_Hidden);
      TCUDAMath.FreeDeviceMatrix(d_PreActivation);
      Exit;
    end;
  end;

  // Free d_Hidden
  TCUDAMath.FreeDeviceMatrix(d_Hidden);

  // Layer 2: Output = HiddenActivated * W2
  if not TCUDAMath.MatMulDeviceToDevice(d_HiddenCopy, d_W2, False, False, d_Output) then
  begin
    AddToLog('[ForwardGPU_WithCache] Layer 2 MatMul failed');
    TCUDAMath.FreeDeviceMatrix(d_HiddenCopy);
    TCUDAMath.FreeDeviceMatrix(d_PreActivation);
    Exit;
  end;

  // Scale and Bias 2
  Scale2 := 1.0; // Removed incorrect scaling 1.0 / Sqrt(FConfig.HiddenDim)
  TCUDAMath.ScaleInplaceGPU(d_Output.d_Ptr, d_Output.Width * d_Output.Height, Scale2);
  if FConfig.UseBias then
    TCUDAMath.AddBiasRowGPU(d_Output, d_B2.d_Ptr);

  // Cleanup activated hidden
  TCUDAMath.FreeDeviceMatrix(d_HiddenCopy);

  Result := True;
end;

function TPascalGPTFeedForward.ForwardGPU_WithCacheGPU(const d_Input: TDeviceMatrix; out d_Output: TDeviceMatrix): Boolean;
var
  d_Hidden, d_HiddenCopy: TDeviceMatrix;
  d_W1, d_W2, d_B1, d_B2: TDeviceMatrix;
  W1_Double, W2_Double: TDoubleMatrix;
  Scale1, Scale2: Single;
  TensorHidden: TGPUTensor;
  TensorOut: TGPUTensor;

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

  ClearGPUForwardCache;

  if not d_Input.IsValid then
    Exit;

  // Ensure weights are on GPU
  EnsureDoubleWeights;
  W1_Double := FW1_64;
  W2_Double := FW2_64;

  d_W1 := TDeviceMatrix.Empty;
  d_W2 := TDeviceMatrix.Empty;
  d_B1 := TDeviceMatrix.Empty;
  d_B2 := TDeviceMatrix.Empty;

  try
    if not TCUDAMath.MatrixToDeviceMatrix(W1_Double, d_W1) then Exit;
    if not TCUDAMath.MatrixToDeviceMatrix(W2_Double, d_W2) then Exit;
    if not TCUDAMath.MatrixToDeviceMatrix(FBias1, d_B1) then Exit;
    if not TCUDAMath.MatrixToDeviceMatrix(FBias2, d_B2) then Exit;

    // Layer 1: Hidden = Input * W1
    if not TCUDAMath.MatMulDeviceToDevice(d_Input, d_W1, False, False, d_Hidden) then
    begin
      AddToLog('[ForwardGPU_WithCacheGPU] Layer 1 MatMul failed');
      Exit;
    end;

    // Scale and Bias 1
    Scale1 := 1.0; // scaling trick (1 / Sqrt(Dimension)) belongs exclusively to the Attention mechanism, not the Feed-Forward Network.
    TCUDAMath.ScaleInplaceGPU(d_Hidden.d_Ptr, d_Hidden.Width * d_Hidden.Height, Scale1);
    TensorHidden := TGPUTensor(d_Hidden);
    if FConfig.UseBias then
      TCUDAMath.AddBiasRowGPU(TensorHidden, d_B1.d_Ptr);

    // Cache input + pre-activation + activated hidden
    Fd_InputCache := CloneDeviceMatrix(d_Input);
    Fd_PreActCache := CloneDeviceMatrix(d_Hidden);

    // Clone for activation (inplace on copy)
    d_HiddenCopy := CloneDeviceMatrix(d_Hidden);
    if FConfig.ActivationType = actGELU then
    begin
      TensorHidden := TGPUTensor(d_HiddenCopy);
      if not TCUDAMath.GELUInplace(TensorHidden) then
      begin
        AddToLog('[ForwardGPU_WithCacheGPU] GELU failed');
        TCUDAMath.FreeDeviceMatrix(d_HiddenCopy);
        TCUDAMath.FreeDeviceMatrix(d_Hidden);
        ClearGPUForwardCache;
        Exit;
      end;
    end;
    Fd_HiddenActCache := d_HiddenCopy;
    FForwardCacheGPUValid := True;

    // Free non-cached hidden
    TCUDAMath.FreeDeviceMatrix(d_Hidden);

    // Layer 2: Output = HiddenActivated * W2
    if not TCUDAMath.MatMulDeviceToDevice(Fd_HiddenActCache, d_W2, False, False, d_Output) then
    begin
      AddToLog('[ForwardGPU_WithCacheGPU] Layer 2 MatMul failed');
      ClearGPUForwardCache;
      Exit;
    end;

    // Scale and Bias 2
    Scale2 := 1.0; // 1.0 / Sqrt(FConfig.HiddenDim);
    TCUDAMath.ScaleInplaceGPU(d_Output.d_Ptr, d_Output.Width * d_Output.Height, Scale2);
    TensorOut := TGPUTensor(d_Output);
    if FConfig.UseBias then
      TCUDAMath.AddBiasRowGPU(TensorOut, d_B2.d_Ptr);

    Result := True;
  finally
    if d_W1.IsValid then
      TCUDAMath.FreeDeviceMatrix(d_W1);
    if d_W2.IsValid then
      TCUDAMath.FreeDeviceMatrix(d_W2);
    if d_B1.IsValid then
      TCUDAMath.FreeDeviceMatrix(d_B1);
    if d_B2.IsValid then
      TCUDAMath.FreeDeviceMatrix(d_B2);
  end;
end;

function TPascalGPTFeedForward.ForwardGPU(const d_Input: TDeviceMatrix; out d_Output: TDeviceMatrix): Boolean;
var
  d_PreAct: TDeviceMatrix;
begin
  // Call WithCache but discard PreActivation (useful if this layer needs to match interface)
  Result := ForwardGPU_WithCache(d_Input, d_Output, d_PreAct);
  if Result then
    TCUDAMath.FreeDeviceMatrix(d_PreAct);
end;

function TPascalGPTFeedForward.ForwardGPUOptimized(const Input: TDoubleMatrix): TDoubleMatrix;
var
	d_Input, d_Hidden, d_HiddenActivated, d_OutputDev: TDeviceMatrix;
	d_OutputTensor: TGPUTensor;
begin
	Result := nil;

	if not TCUDAContext.IsCudaAvailable then
	begin
		Result := RunForwardPass(Input);
		Exit;
	end;

	ValidateInputDimensions(Input);

	// Ensure FP64 weights exist (for GPU upload if needed)
	EnsureDoubleWeights;

	// Upload and cache weights on GPU if dirty
	if FGPUWeightsDirty then
	begin
		// Free old cached weights and biases
		if Fd_W1.IsValid then
			TCUDAMath.FreeDeviceMatrix(Fd_W1);
		if Fd_W2.IsValid then
			TCUDAMath.FreeDeviceMatrix(Fd_W2);
		if Fd_Bias1.IsValid then
			TCUDAMath.FreeDeviceMatrix(Fd_Bias1);
		if Fd_Bias2.IsValid then
			TCUDAMath.FreeDeviceMatrix(Fd_Bias2);

		// Upload new weights and biases to GPU
		if not TCUDAMath.MatrixToDeviceMatrix(FW1_64, Fd_W1) then
		begin
			AddToLog('[ForwardGPUOptimized] Failed to upload W1 to GPU, falling back to CPU');
			Result := RunForwardPass(Input);
			Exit;
		end;
		if not TCUDAMath.MatrixToDeviceMatrix(FW2_64, Fd_W2) then
		begin
			AddToLog('[ForwardGPUOptimized] Failed to upload W2 to GPU, falling back to CPU');
			TCUDAMath.FreeDeviceMatrix(Fd_W1);
			Fd_W1 := TDeviceMatrix.Empty;
			Result := RunForwardPass(Input);
			Exit;
		end;
		if not TCUDAMath.MatrixToDeviceMatrix(FBias1, Fd_Bias1) then
		begin
			AddToLog('[ForwardGPUOptimized] Failed to upload Bias1 to GPU, falling back to CPU');
			TCUDAMath.FreeDeviceMatrix(Fd_W1);
			TCUDAMath.FreeDeviceMatrix(Fd_W2);
			Fd_W1 := TDeviceMatrix.Empty;
			Fd_W2 := TDeviceMatrix.Empty;
			Result := RunForwardPass(Input);
			Exit;
		end;
		if not TCUDAMath.MatrixToDeviceMatrix(FBias2, Fd_Bias2) then
		begin
			AddToLog('[ForwardGPUOptimized] Failed to upload Bias2 to GPU, falling back to CPU');
			TCUDAMath.FreeDeviceMatrix(Fd_W1);
			TCUDAMath.FreeDeviceMatrix(Fd_W2);
			TCUDAMath.FreeDeviceMatrix(Fd_Bias1);
			Fd_W1 := TDeviceMatrix.Empty;
			Fd_W2 := TDeviceMatrix.Empty;
			Fd_Bias1 := TDeviceMatrix.Empty;
			Result := RunForwardPass(Input);
			Exit;
		end;
		FGPUWeightsDirty := False;
	end;

	// Upload Input to GPU
	if not TCUDAMath.MatrixToDeviceMatrix(Input, d_Input) then
	begin
		AddToLog('[ForwardGPUOptimized] Failed to upload Input, falling back to CPU');
		Result := RunForwardPass(Input);
		Exit;
	end;

	// Layer 1: Hidden = Input * W1 (uses cached Fd_W1)
	if not TCUDAMath.MatMulDeviceToDevice(d_Input, Fd_W1, False, False, d_Hidden) then
	begin
		AddToLog('[ForwardGPUOptimized] Layer 1 MatMul failed, falling back to CPU');
		TCUDAMath.FreeDeviceMatrix(d_Input);
		Result := RunForwardPass(Input);
		Exit;
	end;
	TCUDAMath.FreeDeviceMatrix(d_Input);

	// Clone for GELU (inplace operation)
	var TensorHidden: TGPUTensor;
	TensorHidden.d_Ptr := d_Hidden.d_Ptr;
	TensorHidden.Width := d_Hidden.Width;
	TensorHidden.Height := d_Hidden.Height;
	TensorHidden.ElementSize := d_Hidden.ElementSize;

	// Apply GELU activation on GPU (inplace)
	if FConfig.ActivationType = actGELU then
	begin
		if not TCUDAMath.GELUInplace(TensorHidden) then
		begin
			AddToLog('[ForwardGPUOptimized] GELU failed, falling back to CPU');
			TCUDAMath.FreeDeviceMatrix(d_Hidden);
			Result := RunForwardPass(Input);
			Exit;
		end;
	end;

	// Layer 2: Output = Hidden * W2 (uses cached Fd_W2)
	d_HiddenActivated := d_Hidden; // Same pointer, just renamed for clarity
	if not TCUDAMath.MatMulDeviceToDevice(d_HiddenActivated, Fd_W2, False, False, d_OutputDev) then
	begin
		AddToLog('[ForwardGPUOptimized] Layer 2 MatMul failed, falling back to CPU');
		TCUDAMath.FreeDeviceMatrix(d_HiddenActivated);
		Result := RunForwardPass(Input);
		Exit;
	end;
	TCUDAMath.FreeDeviceMatrix(d_HiddenActivated);

	// Download result to CPU
	d_OutputTensor.d_Ptr := d_OutputDev.d_Ptr;
	d_OutputTensor.Width := d_OutputDev.Width;
	d_OutputTensor.Height := d_OutputDev.Height;
	d_OutputTensor.ElementSize := d_OutputDev.ElementSize;
	Result := TCUDAMath.GPUTensorToMatrix(d_OutputTensor);
	TCUDAMath.FreeDeviceMatrix(d_OutputDev);

	// Apply bias and scaling on CPU
    // Removed incorrect scaling 1.0 / Sqrt(FConfig.HiddenDim)
	AddBroadcastInplace(Result, FBias2, baRow, FUseCUDA);
end;



{ ===============================================================================
	Activation Logic
	=============================================================================== }

function TPascalGPTFeedForward.ApplyActivation(const X: TDoubleMatrix): TDoubleMatrix;
begin
	Result := X.Clone;
	case FConfig.ActivationType of
		actReLU:
			Result.ElementWiseFuncInPlace({$IFDEF FPC}@{$ENDIF}ReLUActivation);
		actGELU:
			Result.ElementWiseFuncInPlace({$IFDEF FPC}@{$ENDIF}GELUActivation);
		actSwish:
			Result.ElementWiseFuncInPlace({$IFDEF FPC}@{$ENDIF}SwishActivation);
		actLeakyReLU:
			Result.ElementWiseFuncInPlace({$IFDEF FPC}@{$ENDIF}LeakyReLUActivation);
		actELU:
			Result.ElementWiseFuncInPlace({$IFDEF FPC}@{$ENDIF}ELUActivation);
		actSELU:
			Result.ElementWiseFuncInPlace({$IFDEF FPC}@{$ENDIF}SELUActivation);
	end;
end;

function TPascalGPTFeedForward.ApplyActivationDerivative(const Activated: TDoubleMatrix): TDoubleMatrix;
var
	i, j: Integer;
	DerivativeFunc: TFunc<Double, Double>;
begin
	Result := TDoubleMatrix.Create(Activated.Width, Activated.Height);

	case FConfig.ActivationType of
		actReLU:
			DerivativeFunc := {$IFDEF FPC}@{$ENDIF}ReLUDerivative;
		actGELU:
			DerivativeFunc := {$IFDEF FPC}@{$ENDIF}GELUDerivative;
		actSwish:
			DerivativeFunc := {$IFDEF FPC}@{$ENDIF}SwishDerivative;
		actLeakyReLU:
			DerivativeFunc := {$IFDEF FPC}@{$ENDIF}LeakyReLUDerivative;
		actELU:
			DerivativeFunc := {$IFDEF FPC}@{$ENDIF}ELUDerivative;
		actSELU:
			DerivativeFunc := {$IFDEF FPC}@{$ENDIF}SELUDerivative;
	else
		// Safe default
		DerivativeFunc := {$IFDEF FPC}@{$ENDIF}ReLUDerivative;
	end;

	for i := 0 to Activated.Width - 1 do
		for j := 0 to Activated.Height - 1 do
			Result[i, j] := DerivativeFunc(Activated[i, j]);
end;

{ ===============================================================================
	Backward Pass Implementation
	=============================================================================== }

procedure TPascalGPTFeedForward.Backward(Input, GradOutput: TDoubleMatrix; out GradInput: TDoubleMatrix);
var
	HiddenActivations, TempOutput: TDoubleMatrix;
begin
	if FForwardCacheGPUValid then
		raise EInvalidOpException.Create('CPU Backward called while GPU cache is active. Use BackwardGPU.');

	// Recompute forward pass to get hidden activations needed for backprop
	TempOutput := ForwardWithDetails(Input, HiddenActivations);
	try
		BackwardWithDetails(Input, HiddenActivations, GradOutput, GradInput);
	finally
		TempOutput.Free;
		HiddenActivations.Free;
	end;
end;

// ColumnSumToColVec: sum over Height (rows) -> returns [Width x 1], matching bias layout.
function ColumnSumToColVec(const M: TDoubleMatrix): TDoubleMatrix;
var
	X, y: Integer;
	s: Double;
begin
	Result := TDoubleMatrix.Create(M.Width, 1);
	for X := 0 to M.Width - 1 do
	begin
		s := 0.0;
		for y := 0 to M.Height - 1 do
			s := s + M[X, y];
		Result[X, 0] := s;
	end;
end;

procedure TPascalGPTFeedForward.BackwardWithDetails(const Input, HiddenActivations, GradOutput: TDoubleMatrix; out GradInput: TDoubleMatrix);
var
	GradHidden, HiddenDerivative, GradPreActivation: TDoubleMatrix;
	GradW1, GradW2: TDoubleMatrix;
	TempBiasGrad: TDoubleMatrix;
  W1_Double, W2_Double: TDoubleMatrix;
  W1_T, W2_T: TDoubleMatrix;
begin
  // Use cached double weights (avoids repeated FP16->FP64 conversion)
  EnsureDoubleWeights;
  W1_Double := FW1_64;
  W2_Double := FW2_64;

  // Pre-transpose for efficiency if used multiple times
  W1_T := W1_Double.Transpose;
  W2_T := W2_Double.Transpose;
  try
    // ===== Layer 2: output = hidden * W2 + B2 =====
    // dL/dW2 = hidden^T * grad_output
    //
    // CRITICAL: Apply persistent GPT-2 residual scaling to W2 gradient.
    // W2 projects to the residual stream, which accumulates gradients across
    // all NumLayers transformer blocks. Without this scaling, the gradient
    // norm for W2 dominates (~63% of total gradient observed).
    //
    // Scale factor = 1 / sqrt(2 * NumLayers) per GPT-2 paper (Appendix B)
    // This matches the initialization scaling and must be applied persistently.
    GradW2 := TCUDAMath.MatMul(HiddenActivations, GradOutput, True);

    if FConfig.NumLayers > 1 then
    begin
      var ResidualGradScale := 1.0 / Sqrt(2.0 * FConfig.NumLayers);
      GradW2.ScaleInPlace(ResidualGradScale);
    end;

    // dL/dB2 = sum(grad_output, axis=sequence)
    // We want shape [EmbedDim x 1] to match FGradBias2 and FBias2.
    if FConfig.UseBias then
    begin
      TempBiasGrad := ColumnSumToColVec(GradOutput); // [EmbedDim x 1]
      FGradBias2.AddInplace(TempBiasGrad);
      TempBiasGrad.Free;
    end;

    // ===== Backprop to hidden =====
    // dL/dHidden = grad_output * W2^T
    GradHidden := TCUDAMath.MatMul(GradOutput, W2_T, False);
    // Removed incorrect forward pass scaling
    // GradHidden.ScaleInPlace(1.0 / Sqrt(FConfig.HiddenDim));

		HiddenDerivative := ApplyActivationDerivative(HiddenActivations);

		GradPreActivation := GradHidden.ElementWiseMult(HiddenDerivative);
    HiddenDerivative.Free;
    GradHidden.Free;

    // ===== Layer 1: input * W1 + B1 =====
    // dL/dW1 = input^T * grad_pre_activation
    // dL/dList = sum(grad_pre_activation, axis=sequence)
    // We want shape [HiddenDim x 1] to match FGradBias1 and FBias1.
    GradW1 := TCUDAMath.MatMul(Input, GradPreActivation, True);
    // Removed incorrect forward pass scaling
    // GradW1.ScaleInPlace(1.0 / Sqrt(FConfig.HiddenDim));

    if FConfig.UseBias then
    begin
      TempBiasGrad := ColumnSumToColVec(GradPreActivation); // [HiddenDim x 1]
      FGradBias1.AddInplace(TempBiasGrad);
      TempBiasGrad.Free;
    end;

    // Accumulate gradients
    FGradients1.AddInplace(GradW1);
    FGradients2.AddInplace(GradW2);

    // ===== Backprop to Input =====
    // dL/dInput = GradPreActivation * W1^T
    GradInput := TCUDAMath.MatMul(GradPreActivation, W1_T, False);
    // Removed incorrect forward pass scaling
    // GradInput.ScaleInPlace(1.0 / Sqrt(FConfig.HiddenDim));

    GradW1.Free;
    GradW2.Free;
    GradPreActivation.Free;
  finally
    W1_T.Free;
    W2_T.Free;
    // NOTE: Do NOT free W1_Double, W2_Double - they are aliases to cached FW1_64/FW2_64
  end;

 //	AddToLog('Backward pass completed - gradients accumulated');
end;

{ ===============================================================================
	Training and Weight Updates
	=============================================================================== }
procedure TPascalGPTFeedForward.UpdateWeights(LearningRate: Double);
var
  DeltaW1, DeltaW2: TDoubleMatrix;
  DeltaB1, DeltaB2: TDoubleMatrix;
begin
  if LearningRate <= 0 then
    raise EArgumentException.Create('Learning rate must be positive');

  // --- Update Weights ---
  // W1 = W1 - lr * gradW1
  // FWeights1 is TFP16Matrix.
  FWeights1.AddScaled(FGradients1, -LearningRate);

  // W2 = W2 - lr * gradW2
  FWeights2.AddScaled(FGradients2, -LearningRate);

  // --- Update Biases ---
  // Update Biases (only if enabled)
  if FConfig.UseBias then
  begin
    // B1 = B1 - lr * gradB1
    DeltaB1 := FGradBias1.Scale(-LearningRate);
    try
      FBias1.AddInPlace(DeltaB1);
    finally
      DeltaB1.Free;
    end;

    // B2 = B2 - lr * gradB2
    DeltaB2 := FGradBias2.Scale(-LearningRate);
    try
      FBias2.AddInPlace(DeltaB2);
    finally
      DeltaB2.Free;
    end;
  end;

  Inc(FUpdateCount);
  
  // Invalidate cached weights (both CPU and GPU)
  FWeights64Dirty := True;
  FGPUWeightsDirty := True;
  
  AddToLog(Format('Weight update #%d completed with LR: %.6f', [FUpdateCount, LearningRate]));
end;

procedure TPascalGPTFeedForward.ZeroGradients;
begin
	FGradients1.SetValue(0.0);
	FGradients2.SetValue(0.0);
	FGradBias1.SetValue(0.0);
	FGradBias2.SetValue(0.0);
end;

// Refactored ApplyGradientClipping to use MrMath's ElementwiseNorm2 method.
// ElementwiseNorm2 calculates the L2 norm of the vectorized matrix (Frobenius norm for matrices)
// when doSqrt is True (the default). This is the standard norm used for gradient clipping.
procedure TPascalGPTFeedForward.ApplyGradientClipping(MaxNorm: Double);
var
  GradNorm, Scale: Double;
begin
  if MaxNorm <= 0 then
    raise EArgumentException.Create('MaxNorm must be positive');

  // Compute the global L2 norm (Frobenius) of all gradients:
  // ElementwiseNorm2 returns sqrt(sum of squares) for each matrix.
  GradNorm :=
    Sqrt(
      Sqr(FGradients1.ElementwiseNorm2) +
      Sqr(FGradients2.ElementwiseNorm2) +
      Sqr(FGradBias1.ElementwiseNorm2) +
      Sqr(FGradBias2.ElementwiseNorm2)
    );

  // Apply gradient clipping if the norm exceeds the threshold
  if GradNorm > MaxNorm then
  begin
    Scale := MaxNorm / GradNorm;

    // In-place scaling of all gradient tensors
    FGradients1.ScaleInPlace(Scale);
    FGradients2.ScaleInPlace(Scale);
    FGradBias1.ScaleInPlace(Scale);
    FGradBias2.ScaleInPlace(Scale);
  end;

  AddToLog(Format('Gradient clipping applied: norm=%.3f, max=%.3f', [GradNorm, MaxNorm]));
end;

procedure TPascalGPTFeedForward.SetDropoutRate(Value: Double);
begin
	if (Value < 0.0) or (Value >= 1.0) then
		Exit; // Safety check
	FConfig.DropoutRate := Value;
end;

procedure TPascalGPTFeedForward.ClearCache;
begin
  // FeedForward doesn't cache any forward pass data, so this is a no-op
  // Method exists for interface consistency with other components
  ClearGPUForwardCache;
end;

function TPascalGPTFeedForward.BackwardGPU(const d_GradOutput: TDeviceMatrix; out d_GradInput: TDeviceMatrix): Boolean;
var
  W1_Double, W2_Double: TDoubleMatrix;
  d_W1, d_W2: TDeviceMatrix;
  d_GradW2, d_GradHidden, d_GradW1: TDeviceMatrix;
  d_GradPreActivation: TGPUTensor;
  GradW2_CPU, GradW1_CPU: TDoubleMatrix;
  GradOutput_CPU, GradPreAct_CPU: TDoubleMatrix;
  TempBiasGrad: TDoubleMatrix;
  Scale: Single;
  GradHiddenTensor, PreActTensor: TGPUTensor;
begin
  Result := False;
  d_GradInput := TDeviceMatrix.Empty;

  if (not FForwardCacheGPUValid) or (not d_GradOutput.IsValid) then
    Exit;

  EnsureDoubleWeights;
  W1_Double := FW1_64;
  W2_Double := FW2_64;

  d_W1 := TDeviceMatrix.Empty;
  d_W2 := TDeviceMatrix.Empty;

  try
    if not TCUDAMath.MatrixToDeviceMatrix(W1_Double, d_W1) then Exit;
    if not TCUDAMath.MatrixToDeviceMatrix(W2_Double, d_W2) then Exit;

    // ===== Layer 2: dW2 = HiddenAct^T * dY =====
    // CRITICAL: Apply persistent GPT-2 residual scaling to W2 gradient.
    // See CPU BackwardWithDetails for detailed explanation.
    if not TCUDAMath.MatMulDeviceToDevice(Fd_HiddenActCache, d_GradOutput, True, False, d_GradW2) then
    begin
      AddToLog('[BackwardGPU] GradW2 matmul failed');
      Exit;
    end;
    GradW2_CPU := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_GradW2));

    // Apply GPT-2 residual gradient scaling
    if FConfig.NumLayers > 1 then
    begin
      var ResidualGradScale := 1.0 / Sqrt(2.0 * FConfig.NumLayers);
      GradW2_CPU.ScaleInPlace(ResidualGradScale);
    end;

    FGradients2.AddInplace(GradW2_CPU);
    GradW2_CPU.Free;
    TCUDAMath.FreeDeviceMatrix(d_GradW2);

    // Bias2 gradient (CPU sum)
    if FConfig.UseBias then
    begin
      GradOutput_CPU := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_GradOutput));
      TempBiasGrad := ColumnSumToColVec(GradOutput_CPU);
      FGradBias2.AddInplace(TempBiasGrad);
      TempBiasGrad.Free;
      GradOutput_CPU.Free;
    end;

    // ===== Backprop to hidden: dHidden = dY * W2^T =====
    if not TCUDAMath.MatMulDeviceToDevice(d_GradOutput, d_W2, False, True, d_GradHidden) then
    begin
      AddToLog('[BackwardGPU] GradHidden matmul failed');
      Exit;
    end;

    // Removed incorrect scaling
    Scale := 1.0; // 1.0 / Sqrt(FConfig.HiddenDim);
    TCUDAMath.ScaleInplaceGPU(d_GradHidden.d_Ptr, d_GradHidden.Width * d_GradHidden.Height, Scale);

    // GELU backward (GPU)
    if FConfig.ActivationType = actGELU then
    begin
      GradHiddenTensor := TGPUTensor(d_GradHidden);
      PreActTensor := TGPUTensor(Fd_PreActCache);
      if not TCUDAMath.GELUBackwardGPU(GradHiddenTensor, PreActTensor, d_GradPreActivation) then
      begin
        AddToLog('[BackwardGPU] GELUBackward failed');
        TCUDAMath.FreeDeviceMatrix(d_GradHidden);
        Exit;
      end;
      TCUDAMath.FreeDeviceMatrix(d_GradHidden);
    end
  else
  begin
    // CPU fallback for non-GELU
    AddToLog('[BackwardGPU] Non-GELU activation: falling back to CPU backward');
    TCUDAMath.FreeDeviceMatrix(d_GradHidden);

    var
      InputCPU: TDoubleMatrix := nil;
    var
      HiddenCPU: TDoubleMatrix := nil;
    var
      GradOutCPU: TDoubleMatrix := nil;
    var
      GradInCPU: TDoubleMatrix := nil;
    try
      InputCPU := TCUDAMath.GPUTensorToMatrix(TGPUTensor(Fd_InputCache));
      HiddenCPU := TCUDAMath.GPUTensorToMatrix(TGPUTensor(Fd_HiddenActCache));
      GradOutCPU := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_GradOutput));
      BackwardWithDetails(InputCPU, HiddenCPU, GradOutCPU, GradInCPU);

      if not TCUDAMath.MatrixToDeviceMatrix(GradInCPU, d_GradInput) then
        Exit;

      Result := True;
    finally
      if Assigned(InputCPU) then
        InputCPU.Free;
      if Assigned(HiddenCPU) then
        HiddenCPU.Free;
      if Assigned(GradOutCPU) then
        GradOutCPU.Free;
      if Assigned(GradInCPU) then
        GradInCPU.Free;
      ClearGPUForwardCache;
    end;
    Exit;
  end;

    // ===== Layer 1: dW1 = Input^T * dPreAct =====
    if not TCUDAMath.MatMulDeviceToDevice(Fd_InputCache, TDeviceMatrix(d_GradPreActivation), True, False, d_GradW1) then
    begin
      AddToLog('[BackwardGPU] GradW1 matmul failed');
      TCUDAMath.FreeGPUTensor(d_GradPreActivation);
      Exit;
    end;
    GradW1_CPU := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_GradW1));
    GradW1_CPU.ScaleInPlace(Scale);
    FGradients1.AddInplace(GradW1_CPU);
    GradW1_CPU.Free;
    TCUDAMath.FreeDeviceMatrix(d_GradW1);

    // Bias1 gradient (CPU sum)
    if FConfig.UseBias then
    begin
      GradPreAct_CPU := TCUDAMath.GPUTensorToMatrix(d_GradPreActivation);
      TempBiasGrad := ColumnSumToColVec(GradPreAct_CPU);
      FGradBias1.AddInplace(TempBiasGrad);
      TempBiasGrad.Free;
      GradPreAct_CPU.Free;
    end;

    // ===== Backprop to input: dX = dPreAct * W1^T =====
    if not TCUDAMath.MatMulDeviceToDevice(TDeviceMatrix(d_GradPreActivation), d_W1, False, True, d_GradInput) then
    begin
      AddToLog('[BackwardGPU] GradInput matmul failed');
      TCUDAMath.FreeGPUTensor(d_GradPreActivation);
      Exit;
    end;
    TCUDAMath.ScaleInplaceGPU(d_GradInput.d_Ptr, d_GradInput.Width * d_GradInput.Height, Scale);

    TCUDAMath.FreeGPUTensor(d_GradPreActivation);
    Result := True;
  finally
    if d_W1.IsValid then
      TCUDAMath.FreeDeviceMatrix(d_W1);
    if d_W2.IsValid then
      TCUDAMath.FreeDeviceMatrix(d_W2);
    ClearGPUForwardCache;
  end;
end;


{ ===============================================================================
	Utility and Analysis Methods
	=============================================================================== }
// Refactored ShowStatistics to use MrMath's Mean and Std methods correctly.
// These methods return a matrix. To get the overall scalar mean/std of the whole matrix,
// we call the method (e.g., Mean(False) or Mean(True)) and then extract the value
// from the resulting matrix (e.g., [0, 0] if RowWise=False).
procedure TPascalGPTFeedForward.ShowStatistics;
var
	Weight1Mean, Weight1Std, Weight2Mean, Weight2Std: Double;
	Bias1Mean, Bias2Mean: Double;
	TempMeanMatrix, TempStdMatrix: TDoubleMatrix;
begin
	// Calculate statistics using MrMath
	// Calculate overall mean by calling Mean(False) and getting the [0,0] element
  // FWeights1 is TFP16Matrix.
	Weight1Mean := FWeights1.Mean;
	Weight1Std := 0.0; // FWeights1.Std;

	Weight2Mean := FWeights2.Mean;
	Weight2Std := 0.0; // FWeights2.Std;

	TempMeanMatrix := FBias1.Mean(False); // Bias1 is 1 x HiddenDim
	Bias1Mean := TempMeanMatrix[0, 0];
	TempMeanMatrix.Free;

	TempMeanMatrix := FBias2.Mean(False); // Bias2 is 1 x EmbedDim
	Bias2Mean := TempMeanMatrix[0, 0];
	TempMeanMatrix.Free;

	AddToLog('=== PascalGPT FeedForward Statistics ===');
	AddToLog(Format('Configuration: EmbedDim=%d -> HiddenDim=%d -> EmbedDim=%d (%d parameters)',
		 [FConfig.EmbedDim, FConfig.HiddenDim, FConfig.EmbedDim, GetParameterCount]));
	AddToLog(Format('Layer 1 Weights: Mean=%.6f, StdDev=%.3e', [Weight1Mean, Weight1Std]));
	AddToLog(Format('Layer 2 Weights: Mean=%.6f, StdDev=%.3e', [Weight2Mean, Weight2Std]));
	AddToLog(Format('Layer 1 Bias: Mean=%.6f', [Bias1Mean]));
	AddToLog(Format('Layer 2 Bias: Mean=%.6f', [Bias2Mean]));
	AddToLog(Format('Update Count: %d', [FUpdateCount]));
	// Display activation type instead of string
	AddToLog(Format('Activation: %s', [GetEnumName(TypeInfo(TActivationType), Ord(FConfig.ActivationType))]));

end;

procedure TPascalGPTFeedForward.ShowDetailedStats;
begin
	ShowStatistics;
	Writeln;
	AddToLog('=== Sample Weights ===');
	AddToLog(Format('	Weights1 [0,0:2]: [%.3f, %.3f, %.3f]', [FWeights1[0, 0], FWeights1[0, 1], FWeights1[0, 2]]));
	AddToLog(Format('Weights2 [0,0:2]: [%.3f, %.3f, %.3f]', [FWeights2[0, 0], FWeights2[0, 1], FWeights2[0, 2]]));
	AddToLog(Format('Bias1 [0:2]: [%.3f, %.3f, %.3f]', [FBias1[0, 0], FBias1[0, 1], FBias1[0, 2]]));
	AddToLog(Format('Bias2 [0:2]: [%.3f, %.3f, %.3f]', [FBias2[0, 0], FBias2[0, 1], FBias2[0, 2]]));

end;

procedure TPascalGPTFeedForward.TestForward(const TestInput: TDoubleMatrix);
var
	Output: TDoubleMatrix;
	i: Integer;
begin
	AddToLog(Format('Testing forward pass with (Width x Height) %dx%d input', [TestInput.Width, TestInput.Height]));
	try
		Output := RunForwardPass(TestInput);
		try
			AddToLog(Format('Forward test successful (Width x Height): %dx%d -> %dx%d', [TestInput.Width, TestInput.Height,
				 Output.Width, Output.Height]));
			// Show first few values
			for i := 0 to Min(2, Output.Width - 1) do
				AddToLog(Format('Row %d: [%.3f, %.3f, %.3f, ...]', [i, Output[i, 0], Output[i, 1], Output[i, 2]]));
		finally
			Output.Free;
		end;
	except
		on E: Exception do
			AddToLog('Forward test failed: ' + E.Message);
	end;
end;

{ ===============================================================================
	Validation Methods
	=============================================================================== }
function TPascalGPTFeedForward.ValidateFeedForward: Boolean;
var
	TestInput, TestOutput: TDoubleMatrix;
	Weight1Mean, Weight2Mean: Double;
	TempMeanMatrix: TDoubleMatrix;
begin
	Result := True;
	try
		// Check matrix dimensions
		if (FWeights1.Width  <> FConfig.HiddenDim) or
       (FWeights1.Height <> FConfig.EmbedDim) then
		begin
			AddToLog('Validation failed: Weight1 matrix dimensions incorrect');
			Result := False;
		end;

    if (FWeights2.Width  <> FConfig.EmbedDim) or
			 (FWeights2.Height <> FConfig.HiddenDim) then
		begin
			AddToLog('Validation failed: Weight2 matrix dimensions incorrect');
			Result := False;
		end;

		// Check for NaN or infinite values
		Weight1Mean := FWeights1.Mean;
		Weight2Mean := FWeights2.Mean;

		if IsNaN(Weight1Mean) or IsInfinite(Weight1Mean) or IsNaN(Weight2Mean) or IsInfinite(Weight2Mean) then
		begin
			AddToLog('Validation failed: NaN or infinite values detected in weights');
			Result := False;
		end;

		// Test forward pass with small input
		TestInput := TDoubleMatrix.CreateRand(FConfig.EmbedDim, 2); // 2 sequence positions
		try
			// Replaced FillRand(-0.1, 0.1) with the custom MatrixFillRand helper
			TestOutput := RunForwardPass(TestInput);
			try
				// Check output dimensions
				if (TestOutput.Height <> 2) or (TestOutput.Width <> FConfig.EmbedDim) then
				begin
					AddToLog('Validation failed: Forward pass output dimensions incorrect');
					Result := False;
				end;

				// Check for reasonable output values
				TempMeanMatrix := TestOutput.Mean(False); // Calculate mean of TestOutput
				var
				OutputMean := TempMeanMatrix[0, 0]; // Extract the scalar overall mean
				TempMeanMatrix.Free; // Free the temporary matrix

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
			AddToLog('FeedForward validation passed');
	except
		on E: Exception do
		begin
			AddToLog('Validation failed with exception: ' + E.Message);
			Result := False;
		end;
	end;
end;

// Refactored TestRoundTrip to use MrMath's Mean method correctly.
// Mean(False) returns a 1xHeight matrix containing column means.
// We then access [0,0] of that matrix to get the overall mean of the entire matrix.
function TPascalGPTFeedForward.TestRoundTrip(const TestInput: TDoubleMatrix): Boolean;
var
  Output: TDoubleMatrix;
  InputMean, OutputMean: Double;
  TempMeanMatrix: TDoubleMatrix;
begin

  try
    // Forward pass
    Output := RunForwardPass(TestInput);
    try
      // Calculate overall mean of TestInput
      TempMeanMatrix := TestInput.Mean(False);
      try
        InputMean := TempMeanMatrix[0, 0]; // Extract the scalar overall mean
      finally
        TempMeanMatrix.Free;
      end;

      // Calculate overall mean of Output
      TempMeanMatrix := Output.Mean(False);
      try
        OutputMean := TempMeanMatrix[0, 0]; // Extract the scalar overall mean
      finally
        TempMeanMatrix.Free;
      end;

      Result := not IsNaN(OutputMean) and not IsInfinite(OutputMean);
      AddToLog(Format('Round-trip test: Input mean=%.6f, Output mean=%.6f, Success=%s',
        [InputMean, OutputMean, BoolToStr(Result, True)]));
    finally
      Output.Free;
    end;
  except
    on E: Exception do
    begin
      AddToLog('Round-trip test failed with exception: ' + E.Message);
      Result := False;
    end;
  end;
end;

{ ===============================================================================
	Private Helper Methods
	=============================================================================== }
procedure TPascalGPTFeedForward.ValidateInputDimensions(const Input: TDoubleMatrix);
begin
	if Input.Width <> FConfig.EmbedDim then
		raise EArgumentException.CreateFmt('Input dimension mismatch: expected %d, got %d',
			 [FConfig.EmbedDim, Input.Width]);
	if Input.Height <= 0 then
		raise EArgumentException.Create('Input sequence length must be positive');
end;

function TPascalGPTFeedForward.GetParameterCount: Integer;
begin
	Result := FConfig.GetParameterCount;
end;

procedure TPascalGPTFeedForward.AddToLog(const AText: string; Display: Boolean = true);
begin
	if Display then
		Writeln(AText);
	if Assigned(FLogger) then
		FLogger.Add(AText);
end;

end.
