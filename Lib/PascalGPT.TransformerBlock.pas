{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	Transformer PascalGPT

	# PascalGPT.TransformerBlock  v0.11.3  API: 2025-28-14

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(rows, cols). Source:	https://github.com/mikerabat/mrmath/wiki
	===============================================================================

	Transformer Block for PascalGPT - Sixth unit in conversion strategy
	Complete transformer block combining Attention + FeedForward + LayerNorm

	Features:
	- Multi-head self-attention layer
	- Feed-forward neural network
	- Layer normalization (pre-norm architecture)
	- Residual connections around each sub-layer
	- Forward & backward passes with MrMath optimization
	- Integration with complete PascalGPT pipeline

	Architecture (Pre-Norm):
	- Input: [seq_len, embed_dim]
	- x = x + Attention(LayerNorm(x))
	- x = x + FeedForward(LayerNorm(x))
	- Output: [seq_len, embed_dim]

	Example:
	Parameters: Attention + FeedForward + 2×LayerNorm
	With 128 embed_dim: 49K + 131K + 512 = ~180K parameters per block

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
unit PascalGPT.TransformerBlock;

interface

uses
	System.SysUtils,
	System.Classes,
	System.Math,
	System.StrUtils,
	System.Threading,
	System.SyncObjs,
	System.Generics.Collections,
	Matrix,
	RandomEng,
	PascalGPT.Types,
	PascalGPT.FP16Matrix,
	PascalGPT.Helpers,
	PascalGPT.CUDA,
  PascalGPT.CUDA.Math,
	PascalGPT.Dataset,
	PascalGPT.Vocabulary,
	PascalGPT.Embeddings,
	PascalGPT.Attention.Training,
	PascalGPT.FeedForward;

type
	// Layer normalization implementation
	TLayerNorm = class
	private
		FEmbedDim: Integer;
		FGamma: TDoubleMatrix; // Scale parameters [1, embed_dim]
		FBeta: TDoubleMatrix; // Shift parameters [1, embed_dim]
		FEpsilon: Double; // Small constant for numerical stability
		FGammaGrad: TDoubleMatrix; // Gradients for gamma
		FBetaGrad: TDoubleMatrix; // Gradients for beta
		FInput: TDoubleMatrix; // cache during Forward
		
		// GPU-cached parameters (avoid repeated uploads)
		Fd_Gamma: TDeviceMatrix;
		Fd_Beta: TDeviceMatrix;
		FGPUParamsDirty: Boolean;
	public
		constructor Create(AEmbedDim: Integer; AEpsilon: Double = 1E-5);
		destructor Destroy; override;

		function RunForwardPass(Input: TDoubleMatrix): TDoubleMatrix;
		procedure Backward(GradOutput: TDoubleMatrix; out GradInput: TDoubleMatrix);
		function BackwardGPU(const d_Input, d_GradOutput, d_MeanCache, d_RstdCache: TDeviceMatrix;
			out d_GradInput: TDeviceMatrix): Boolean;
		procedure UpdateWeights(LearningRate: Double);
		procedure ZeroGradients;
		procedure ClearCache; // Explicitly free input cache
		function GetTrainableTensors: TArray<TTrainableTensor>;
		
		// GPU parameter cache management
		procedure EnsureGPUParams;
		procedure InvalidateGPUParams;

		property Gamma: TDoubleMatrix read FGamma write FGamma;
		property Beta: TDoubleMatrix read FBeta write FBeta;
		property GammaGrad: TDoubleMatrix read FGammaGrad write FGammaGrad;
		property BetaGrad: TDoubleMatrix read FBetaGrad write FBetaGrad;
		
		// GPU-cached parameters
		property d_Gamma: TDeviceMatrix read Fd_Gamma;
		property d_Beta: TDeviceMatrix read Fd_Beta;
	end;

	// Main transformer block class
	TPascalGPTTransformerBlock = class
	private
		FTransformerConfig: TTransformerConfig;
		FFullLogLevel: Boolean;
		FAttention: TPascalGPTAttention;
		FFeedForward: TPascalGPTFeedForward;
		FLayerNorm1: TLayerNorm; // Before attention
		FLayerNorm2: TLayerNorm; // Before feed-forward
		FUpdateCount: Integer; // Training step counter

		// Cache for backward pass
		FCachedInput: TDoubleMatrix;
		FCachedAttentionWeights: TDoubleMatrix;
		FCachedIntermediateStates: TArray<TDoubleMatrix>;

		// Cached double matrices for Adam optimizer (Attention + FeedForward)
		FWQ64, FWK64, FWV64, FWO64: TDoubleMatrix;
		FFFW1_64, FFFW2_64: TDoubleMatrix;
		FWeights64Dirty: Boolean;

		// GPU acceleration flag
		FUseGPU: Boolean;
		// GPU forward cache for training
		FForwardCacheGPUValid: Boolean;
		Fd_Input: TDeviceMatrix;
		Fd_LN1: TDeviceMatrix;
		Fd_LN1_Mean: TDeviceMatrix;
		Fd_LN1_Rstd: TDeviceMatrix;
		Fd_Residual1: TDeviceMatrix;
		Fd_LN2: TDeviceMatrix;
		Fd_LN2_Mean: TDeviceMatrix;
		Fd_LN2_Rstd: TDeviceMatrix;

		procedure EnsureDoubleWeights;
		procedure ClearGPUForwardCache;

		procedure AddToLog(const AMessage: string; Display: boolean = true);
		function AddResidual(const Input, Residual: TDoubleMatrix): TDoubleMatrix;
		function GetParameterCount: Integer;
	public
		constructor Create(const AConfig: TTransformerConfig);
		destructor Destroy; override;
		procedure ClearCache;

		// Core functionality - forward and backward passes
		function RunForwardPass(Input: TDoubleMatrix; const PositionOffset: Integer = 0): TDoubleMatrix;
		function ForwardWithDetails(Input: TDoubleMatrix; out AttentionWeights: TDoubleMatrix;
			 out IntermediateStates: TArray<TDoubleMatrix>; const PositionOffset: Integer = 0): TDoubleMatrix;
		
		// End-to-end GPU pipeline: only 2 transfers (H2D at start, D2H at end)
		function ForwardGPU(const Input: TDoubleMatrix; const PositionOffset: Integer = 0): TDoubleMatrix;
		// GPU training forward: caches GPU intermediates for BackwardGPU
		function ForwardGPUForTraining(const Input: TDoubleMatrix; const PositionOffset: Integer = 0): TDoubleMatrix;
		// GPU training forward: device-to-device (keeps activations on GPU across blocks)
		function ForwardGPUForTrainingDevice(var d_Input: TDeviceMatrix; out d_Output: TDeviceMatrix;
			 const PositionOffset: Integer = 0): Boolean;

		// Backward pass for training
		procedure Backward(const UpstreamGrad: TDoubleMatrix; out DownstreamGrad: TDoubleMatrix);
		procedure BackwardGPU(const UpstreamGrad: TDoubleMatrix; out DownstreamGrad: TDoubleMatrix);
		// GPU training backward: device-to-device (keeps gradients on GPU across blocks)
		function BackwardGPUDevice(var d_UpstreamGrad: TDeviceMatrix; out d_DownstreamGrad: TDeviceMatrix): Boolean;
		procedure BackwardWithDetails(const UpstreamGrad: TDoubleMatrix; const States: TArray<TDoubleMatrix>;
			 out DownstreamGrad: TDoubleMatrix);
		function GetTrainableTensors: TArray<TTrainableTensor>;
		// F1: copy trained FP64 masters (attention, FFN) into FP16 storage before export
		procedure SyncFP16FromMaster;

		// Weight updates and training
		procedure UpdateWeights(LearningRate: Double);
		procedure ZeroGradients;
		procedure ApplyGradientClipping(MaxNorm: Double);
		procedure SetDropoutRate(Value: Double);
		procedure SetBatchIsolation(BlockSize: Integer);

		// Utility and debugging methods
		procedure ShowStatistics;
		procedure ShowDetailedStats;
		procedure TestForward(const TestInput: TDoubleMatrix);
		function AnalyzeActivations(const Input: TDoubleMatrix): string;
		procedure ShowGPUStats; // Display GPU transfer statistics

		// Validation methods
		function ValidateTransformerBlock: boolean;
		function TestRoundTrip(const TestInput: TDoubleMatrix): boolean;

		// Export and persistence
		procedure RegisterTensors(var TensorList: TArray<TTensorInfo>; var TempMatrices: TArray<TDoubleMatrix>;
			const LayerIndex: Integer; ADtype: TDType; Transpose: boolean = false);

		// Properties for integration
		property FullLog: boolean read FFullLogLevel;
		property Config: TTransformerConfig read FTransformerConfig;
		property Attention: TPascalGPTAttention read FAttention;
		property FeedForward: TPascalGPTFeedForward read FFeedForward;
		property LayerNorm1: TLayerNorm read FLayerNorm1;
		property LayerNorm2: TLayerNorm read FLayerNorm2;
		property ParameterCount: Integer read GetParameterCount;
		property UpdateCount: Integer read FUpdateCount;
		property UseGPU: Boolean read FUseGPU write FUseGPU;
		property HasGPUForwardCache: Boolean read FForwardCacheGPUValid;
	end;

	// Utility functions for transformer operations
function ComputeLayerNormStats(const Input: TDoubleMatrix): TPair<Double, Double>; // mean, variance
function ApplyResidualConnection(const Input, Transform: TDoubleMatrix): TDoubleMatrix;
procedure RegisterBias1D(var List: TArray<TTensorInfo>; const Name: string; const B: TDoubleMatrix;
	 const DType: TDType);
procedure RegisterMatrixTensor(var List: TArray<TTensorInfo>; const Name: string; const M: TFP16Matrix;
	 const DType: TDType = dtF16); overload;
procedure RegisterMatrixTensor(var List: TArray<TTensorInfo>; const Name: string; const M: TDoubleMatrix;
	 const DType: TDType); overload;

implementation

var
	NParams: Integer = 0;

	{ ===============================================================================
		TLayerNorm Implementation
		=============================================================================== }

destructor TLayerNorm.Destroy;
begin
	// Free cached input from the last forward pass
	if Assigned(FInput) then
		FInput.Free;

	FGamma.Free;
	FBeta.Free;
	FGammaGrad.Free;
	FBetaGrad.Free;
	
	// Free GPU-cached parameters
	if Fd_Gamma.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_Gamma);
	if Fd_Beta.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_Beta);
		
	inherited;
end;

function TLayerNorm.GetTrainableTensors: TArray<TTrainableTensor>;
var
	Tensor: TTrainableTensor;
begin
	SetLength(Result, 2);

	// CRITICAL: Initialize ALL fields including GPU fields to prevent memory corruption
	FillChar(Tensor, SizeOf(Tensor), 0);
	Tensor.Name := 'LayerNorm.Gamma';
	Tensor.Weight := FGamma;
	Tensor.Grad := FGammaGrad;
	Tensor.d_Weight := 0;
	Tensor.d_Grad := 0;
	Tensor.WeightSize := 0;
	Tensor.IsOnGPU := False;
	Tensor.GradIsOnGPU := False;
	Result[0] := Tensor;

	FillChar(Tensor, SizeOf(Tensor), 0);
	Tensor.Name := 'LayerNorm.Beta';
	Tensor.Weight := FBeta;
	Tensor.Grad := FBetaGrad;
	Tensor.d_Weight := 0;
	Tensor.d_Grad := 0;
	Tensor.WeightSize := 0;
	Tensor.IsOnGPU := False;
	Tensor.GradIsOnGPU := False;
	Result[1] := Tensor;

end;

constructor TLayerNorm.Create(AEmbedDim: Integer; AEpsilon: Double);
begin
	inherited Create;
	FEmbedDim := AEmbedDim;
	FEpsilon := AEpsilon;

	// Parameters should match the embedding dimension (Width of input)
	FGamma := TDoubleMatrix.Create(FEmbedDim, 1, 1.0); // Width x Height [1, embed_dim]
	FBeta := TDoubleMatrix.Create(FEmbedDim, 1, 0.0); // Width x Height [1, embed_dim]
	FGammaGrad := TDoubleMatrix.Create(FEmbedDim, 1, 0.0); // Width x Height
	FBetaGrad := TDoubleMatrix.Create(FEmbedDim, 1, 0.0); // Width x Height
	
	// Initialize GPU cache as empty
	Fd_Gamma := TDeviceMatrix.Empty;
	Fd_Beta := TDeviceMatrix.Empty;
	FGPUParamsDirty := True; // Mark as dirty initially
end;

function TLayerNorm.RunForwardPass(Input: TDoubleMatrix): TDoubleMatrix;
var
	MeanVec, VarVec, TempAdd, StdVec: TDoubleMatrix;
	Centered, Normed, Scaled: TDoubleMatrix;
begin
	if Assigned(FInput) then
		FInput.Free;
	FInput := Input.Clone;

	MeanVec := Input.Mean(true);
	VarVec := Input.Variance(true, false);

	Centered := Input.BroadcastSub(MeanVec);

	TempAdd := VarVec.Add(FEpsilon);
	try
		StdVec := TempAdd.Sqrt;
	finally
		TempAdd.Free;
	end;

	Normed := Centered.BroadcastDiv(StdVec);
	Scaled := Normed.BroadcastMulx(FGamma);
	Result := Scaled.BroadcastAdd(FBeta);

	FreeAndNil(MeanVec);
	FreeAndNil(VarVec);
	FreeAndNil(StdVec);
	FreeAndNil(Centered);
	FreeAndNil(Normed);
	FreeAndNil(Scaled);
end;

// Sequential implementation to avoid heap corruption from parallel thread buffers
{$POINTERMATH ON}
procedure TLayerNorm.Backward(GradOutput: TDoubleMatrix; out GradInput: TDoubleMatrix);
var
	NumRows, Width: Integer;
	RowIdx, j: Integer;
	PIn, PGradOut, POut, PGamma: PDouble;
	PGammaGrad, PBetaGrad: PDouble;
	Mean, Variance, StdDev, InvStd, InvN: Double;
	SumGradNorm, SumGradNormTimeNorm: Double;
	Mean1, Mean2, Val, GradVal, GammaVal, NormVal: Double;
begin
	if not Assigned(FInput) then
		raise Exception.Create('LayerNorm.Backward: Forward must be called before Backward');
	if (GradOutput.Width <> FInput.Width) or (GradOutput.Height <> FInput.Height) then
		raise Exception.Create('LayerNorm.Backward: GradOutput shape mismatch');

	NumRows := FInput.Height;
	Width := FInput.Width;

	// Create output gradient matrix
	GradInput := TDoubleMatrix.Create(Width, NumRows);

	// Initialize gradient accumulators
	if not Assigned(FGammaGrad) then
	begin
		FGammaGrad := TDoubleMatrix.Create(Width, 1, 0);
		FBetaGrad := TDoubleMatrix.Create(Width, 1, 0);
	end
	else if (FGammaGrad.Width <> Width) or (FGammaGrad.Height <> 1) then
	begin
		FGammaGrad.ReshapeInPlace(Width, 1);
		FBetaGrad.ReshapeInPlace(Width, 1);
		FGammaGrad.SetValue(0);
		FBetaGrad.SetValue(0);
	end;
	// F23: accumulate like every other gradient (and like BackwardGPU). The reset that was here
	// kept only the last backward's gamma/beta gradient when a step runs several backwards
	// (UseTrueBatch per-sequence/micro-batches, GradientAccumulationSteps > 1). ZeroGrad clears them.

	PGammaGrad := FGammaGrad.ScanRow(0);
	PBetaGrad := FBetaGrad.ScanRow(0);

	// Sequential processing - no parallel, no GetMem/FreeMem issues
	for RowIdx := 0 to NumRows - 1 do
	begin
		PIn := FInput.ScanRow(RowIdx);
		PGradOut := GradOutput.ScanRow(RowIdx);
		POut := GradInput.ScanRow(RowIdx);
		PGamma := FGamma.ScanRow(0);

		InvN := 1.0 / Width;

		// Calculate Mean
		Mean := 0;
		for j := 0 to Width - 1 do
			Mean := Mean + PIn[j];
		Mean := Mean * InvN;

		// Calculate Variance
		Variance := 0;
		for j := 0 to Width - 1 do
		begin
			Val := PIn[j] - Mean;
			Variance := Variance + (Val * Val);
		end;
		Variance := Variance * InvN;
		StdDev := Sqrt(Variance + FEpsilon);
		InvStd := 1.0 / StdDev;

		// Reduction terms
		SumGradNorm := 0;
		SumGradNormTimeNorm := 0;

		for j := 0 to Width - 1 do
		begin
			GradVal := PGradOut[j];
			GammaVal := PGamma[j];
			Val := PIn[j];
			NormVal := (Val - Mean) * InvStd;

			SumGradNorm := SumGradNorm + (GradVal * GammaVal);
			SumGradNormTimeNorm := SumGradNormTimeNorm + (GradVal * GammaVal * NormVal);

			// Accumulate parameter gradients directly (no thread buffers needed)
			PBetaGrad[j] := PBetaGrad[j] + GradVal;
			PGammaGrad[j] := PGammaGrad[j] + (GradVal * NormVal);
		end;

		// Calculate GradInput
		Mean1 := SumGradNorm * InvN;
		Mean2 := SumGradNormTimeNorm * InvN;

		for j := 0 to Width - 1 do
		begin
			Val := PIn[j];
			NormVal := (Val - Mean) * InvStd;
			GammaVal := PGamma[j];
			GradVal := PGradOut[j];

			POut[j] := InvStd * ((GradVal * GammaVal) - Mean1 - (NormVal * Mean2));
		end;
	end;
end;
{$POINTERMATH OFF}

function TLayerNorm.BackwardGPU(const d_Input, d_GradOutput, d_MeanCache, d_RstdCache: TDeviceMatrix;
	out d_GradInput: TDeviceMatrix): Boolean;
var
	d_GammaGrad, d_BetaGrad: TDeviceMatrix;
	GammaGradCPU, BetaGradCPU: TDoubleMatrix;
begin
	Result := False;
	d_GradInput := TDeviceMatrix.Empty;
	d_GammaGrad := TDeviceMatrix.Empty;
	d_BetaGrad := TDeviceMatrix.Empty;

	if not TCUDAContext.IsCudaAvailable then
		Exit;
	if (not d_Input.IsValid) or (not d_GradOutput.IsValid) then
		Exit;
	if (not d_MeanCache.IsValid) or (not d_RstdCache.IsValid) then
		Exit;

	EnsureGPUParams;
	if (not Fd_Gamma.IsValid) or (not Fd_Beta.IsValid) then
		Exit;

	try
		if not TCUDAMath.LayerNormBackwardGPU(d_GradOutput, d_Input, Fd_Gamma, d_MeanCache,
			d_RstdCache, d_GradInput, d_GammaGrad, d_BetaGrad) then
			Exit;

		// Accumulate parameter gradients on CPU
		GammaGradCPU := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_GammaGrad));
		BetaGradCPU := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_BetaGrad));
		try
			if not Assigned(FGammaGrad) then
				FGammaGrad := TDoubleMatrix.Create(GammaGradCPU.Width, GammaGradCPU.Height, 0);
			if not Assigned(FBetaGrad) then
				FBetaGrad := TDoubleMatrix.Create(BetaGradCPU.Width, BetaGradCPU.Height, 0);

			FGammaGrad.AddInplace(GammaGradCPU);
			FBetaGrad.AddInplace(BetaGradCPU);
		finally
			GammaGradCPU.Free;
			BetaGradCPU.Free;
		end;

		Result := True;
	finally
		TCUDAMath.FreeDeviceMatrix(d_GammaGrad);
		TCUDAMath.FreeDeviceMatrix(d_BetaGrad);
	end;
end;

procedure TLayerNorm.UpdateWeights(LearningRate: Double);
begin
	// FGamma := FGamma + (FGammaGrad * -LearningRate)
	FGamma.AddScaledInPlace(FGammaGrad, -LearningRate);

	// FBeta := FBeta + (FBetaGrad * -LearningRate)
	FBeta.AddScaledInPlace(FBetaGrad, -LearningRate);
	
	// Invalidate GPU cache since parameters changed
	InvalidateGPUParams;
end;

procedure TLayerNorm.ZeroGradients;
begin
	FGammaGrad.SetValue(0.0);
	FBetaGrad.SetValue(0.0);
end;

procedure TLayerNorm.ClearCache;
begin
  if Assigned(FInput) then
    FreeAndNil(FInput);
end;

procedure TLayerNorm.EnsureGPUParams;
begin
	if not TCUDAContext.IsCudaAvailable then
		Exit;
		
	// If cache exists and is not dirty, nothing to do
	if (not FGPUParamsDirty) and Fd_Gamma.IsValid then
		Exit;
		
	// Free old GPU cache
	if Fd_Gamma.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_Gamma);
	if Fd_Beta.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_Beta);
		
	// Upload parameters to GPU
	if not TCUDAMath.MatrixToDeviceMatrix(FGamma, Fd_Gamma) then
		Exit;
	if not TCUDAMath.MatrixToDeviceMatrix(FBeta, Fd_Beta) then
	begin
		TCUDAMath.FreeDeviceMatrix(Fd_Gamma);
		Fd_Gamma := TDeviceMatrix.Empty;
		Exit;
	end;
		
	FGPUParamsDirty := False;
end;

procedure TLayerNorm.InvalidateGPUParams;
begin
	FGPUParamsDirty := True;
end;

{ ===============================================================================
	TPascalGPTTransformerBlock Implementation
	=============================================================================== }
constructor TPascalGPTTransformerBlock.Create(const AConfig: TTransformerConfig);
var
	AttentionConfig: TAttentionConfig;
	LFeedForwardConfig: TFeedForwardConfig;
begin
	inherited Create;
	FTransformerConfig := AConfig;
	FTransformerConfig.Validate;

	FUpdateCount := 0;

	// Initialize attention layer
	AttentionConfig := TAttentionConfig.Create(FTransformerConfig.EmbedDim,
	FTransformerConfig.NumHeads, FTransformerConfig.MaxSeqLength,
	FTransformerConfig.DropoutRate, FTransformerConfig.FFInitScale, FTransformerConfig.UseCausalMask,
	FTransformerConfig.UseRoPE, FTransformerConfig.IsCudaAvailable, FTransformerConfig.NumLayers,
	FTransformerConfig.UseBias);
	FAttention := TPascalGPTAttention.Create(AttentionConfig);

	// Initialize feed-forward layer
	// FeedForward layer uses explicit settings from transformer config (defaults: GELU, 0.0, 0.02)
	LFeedForwardConfig := TFeedForwardConfig.Create(FTransformerConfig.EmbedDim,
	FTransformerConfig.HiddenDim,
	FTransformerConfig.FFActivation,
	FTransformerConfig.FFDropoutRate,
	FTransformerConfig.FFInitScale,
	FTransformerConfig.IsCudaAvailable,
	FTransformerConfig.NumLayers,
	FTransformerConfig.UseBias
		 );
	LFeedForwardConfig.Logger := FTransformerConfig.Logger;
	FFeedForward := TPascalGPTFeedForward.Create(LFeedForwardConfig);

	// Initialize layer normalization
	FLayerNorm1 := TLayerNorm.Create(FTransformerConfig.EmbedDim);
	FLayerNorm2 := TLayerNorm.Create(FTransformerConfig.EmbedDim);

	//if FullLog then
	//	AddToLog(Format('TransformerBlock initialized: %d params (%s architecture)',
	//	 [GetParameterCount, IfThen(FTransformerConfig.UsePreNorm, 'Pre-Norm', 'Post-Norm')]));

	// Initialize weight cache
	FWQ64 := nil;
	FWK64 := nil;
	FWV64 := nil;
	FWO64 := nil;
	FFFW1_64 := nil;
	FFFW2_64 := nil;
	FWeights64Dirty := True;

	// GPU acceleration: enable by default if CUDA is available
	FUseGPU := TCUDAContext.IsCudaAvailable;
	FForwardCacheGPUValid := False;
	Fd_LN1 := TDeviceMatrix.Empty;
	Fd_Residual1 := TDeviceMatrix.Empty;
	Fd_LN2 := TDeviceMatrix.Empty;
end;

destructor TPascalGPTTransformerBlock.Destroy;
begin
	// Free cached input / states used for backward
	ClearCache;
	FAttention.Free;
	FFeedForward.Free;
	FLayerNorm1.Free;
	FLayerNorm2.Free;

	// Free cached double weights
	if Assigned(FWQ64) then FWQ64.Free;
	if Assigned(FWK64) then FWK64.Free;
	if Assigned(FWV64) then FWV64.Free;
	if Assigned(FWO64) then FWO64.Free;
	if Assigned(FFFW1_64) then FFFW1_64.Free;
	if Assigned(FFFW2_64) then FFFW2_64.Free;

	inherited;
end;

procedure TPascalGPTTransformerBlock.ClearCache;
begin
	ClearGPUForwardCache;
  if Assigned(FCachedInput) then
    FreeAndNil(FCachedInput);

	// Clear Attention cache (it manages its own memory internally now)
	if Assigned(FAttention) then
		FAttention.ClearCache;

	// Invalidate cached double weights just in case
	// (Note: we don't necessarily free them here, they are persistent until Destroy or Dirty)
	// But actually, ClearCache is often called at end of epoch? No, mostly for forward/backward.
	// We keep the weights as they are expensive to convert.


	// Clear FeedForward cache (no-op, but for consistency)
	if Assigned(FFeedForward) then FFeedForward.ClearCache;

	// Clear LayerNorm caches
	if Assigned(FLayerNorm1) then FLayerNorm1.ClearCache;
	if Assigned(FLayerNorm2) then FLayerNorm2.ClearCache;

	// Do NOT free FCachedAttentionWeights.
	// It is owned by FAttention (via FForwardCache).
	FCachedAttentionWeights := nil;

  for var State in FCachedIntermediateStates do
    if Assigned(State) then
      State.Free;
  SetLength(FCachedIntermediateStates, 0);
end;

procedure TPascalGPTTransformerBlock.ClearGPUForwardCache;
begin
	if Fd_LN1.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_LN1);
	if Fd_LN1_Mean.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_LN1_Mean);
	if Fd_LN1_Rstd.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_LN1_Rstd);
	if Fd_Residual1.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_Residual1);
	if Fd_LN2.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_LN2);
	if Fd_LN2_Mean.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_LN2_Mean);
	if Fd_LN2_Rstd.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_LN2_Rstd);
	if Fd_Input.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_Input);
	Fd_LN1 := TDeviceMatrix.Empty;
	Fd_LN1_Mean := TDeviceMatrix.Empty;
	Fd_LN1_Rstd := TDeviceMatrix.Empty;
	Fd_Residual1 := TDeviceMatrix.Empty;
	Fd_LN2 := TDeviceMatrix.Empty;
	Fd_LN2_Mean := TDeviceMatrix.Empty;
	Fd_LN2_Rstd := TDeviceMatrix.Empty;
	Fd_Input := TDeviceMatrix.Empty;
	FForwardCacheGPUValid := False;
end;

{ ===============================================================================
	Forward Pass Implementation
	=============================================================================== }
function TPascalGPTTransformerBlock.RunForwardPass(Input: TDoubleMatrix; const PositionOffset: Integer = 0): TDoubleMatrix;
begin
	// Clear previous cache
	ClearCache;

	// Cache input for backward pass
	FCachedInput := Input.Clone;

	// Run forward with details and cache results
	Result := ForwardWithDetails(Input, FCachedAttentionWeights, FCachedIntermediateStates, PositionOffset);
end;

function TPascalGPTTransformerBlock.ForwardWithDetails(Input: TDoubleMatrix; out AttentionWeights: TDoubleMatrix;
out IntermediateStates: TArray<TDoubleMatrix>; const PositionOffset: Integer = 0): TDoubleMatrix;
var
	Normalized1, AttentionOut, Residual1: TDoubleMatrix;
	Normalized2, FFOut, Residual2: TDoubleMatrix;
begin

	SetLength(IntermediateStates, 4); // Store intermediate states for backprop

	if FTransformerConfig.UsePreNorm then
	begin
		// Pre-Norm Architecture: LayerNorm → Attention → Residual

		// First sub-layer: Self-Attention
		Normalized1 := FLayerNorm1.RunForwardPass(Input);
		IntermediateStates[0] := Normalized1.Clone;
		// GPU acceleration for Attention
		if FUseGPU then
			AttentionOut := FAttention.ForwardGPUOptimized(Normalized1, PositionOffset)
		else
			AttentionOut := FAttention.ForwardWithDetails(Normalized1, AttentionWeights, PositionOffset);

		Residual1 := AddResidual(Input, AttentionOut);
		IntermediateStates[1] := Residual1.Clone;
		// Second sub-layer: Feed-Forward
		Normalized2 := FLayerNorm2.RunForwardPass(Residual1);

		IntermediateStates[2] := Normalized2.Clone;
		// GPU acceleration for FeedForward
		if FUseGPU then
			FFOut := FFeedForward.ForwardGPUOptimized(Normalized2)
		else
			FFOut := FFeedForward.RunForwardPass(Normalized2);

		Result := AddResidual(Residual1, FFOut);
		IntermediateStates[3] := Result.Clone;

		// Cleanup
		FreeAndNil(Normalized1);
		FreeAndNil(AttentionOut);
		FreeAndNil(Residual1);
		FreeAndNil(Normalized2);
		FreeAndNil(FFOut);
	end
	else
	begin
		// Post-Norm Architecture: Attention → Residual → LayerNorm

		// GPU acceleration for Attention
		if FUseGPU then
			AttentionOut := FAttention.ForwardGPUOptimized(Input, PositionOffset)
		else
			AttentionOut := FAttention.ForwardWithDetails(Input, AttentionWeights, PositionOffset);
		Residual1 := AddResidual(Input, AttentionOut);
		Normalized1 := FLayerNorm1.RunForwardPass(Residual1);

		IntermediateStates[0] := AttentionOut.Clone;
		IntermediateStates[1] := Normalized1.Clone;

		// GPU acceleration for FeedForward
		if FUseGPU then
			FFOut := FFeedForward.ForwardGPUOptimized(Normalized1)
		else
			FFOut := FFeedForward.RunForwardPass(Normalized1);
		Residual2 := AddResidual(Normalized1, FFOut);
		Result := FLayerNorm2.RunForwardPass(Residual2);

		IntermediateStates[2] := FFOut.Clone;
		IntermediateStates[3] := Result.Clone;

		// Cleanup
		FreeAndNil(Normalized1);
		FreeAndNil(AttentionOut);
		FreeAndNil(Residual1);
		FreeAndNil(Residual2);
		FreeAndNil(FFOut);
	end;
end;

function TPascalGPTTransformerBlock.ForwardGPU(const Input: TDoubleMatrix; const PositionOffset: Integer = 0): TDoubleMatrix;
var
	d_Input, d_LN1, d_AttOut, d_Residual1: TDeviceMatrix;
	d_LN2, d_FFOut: TDeviceMatrix;
	d_Gamma1, d_Beta1, d_Gamma2, d_Beta2: TDeviceMatrix;
	d_Mean1, d_Rstd1, d_Mean2, d_Rstd2: TDeviceMatrix;
	Epsilon: Single;
	ResultTensor: TGPUTensor;
begin
	Result := nil;
	
	// Validate GPU availability
	if not TCUDAContext.IsCudaAvailable then
	begin
		// Fallback to CPU path
		Result := RunForwardPass(Input);
		Exit;
	end;

	Epsilon := 1e-5;

	// ========== SINGLE H2D TRANSFER ==========
	if not TCUDAMath.MatrixToDeviceMatrix(Input, d_Input) then
	begin
		Result := RunForwardPass(Input);
		Exit;
	end;

	try
		// Get LayerNorm1 parameters from GPU cache (uploads only if dirty)
		FLayerNorm1.EnsureGPUParams;
		d_Gamma1 := FLayerNorm1.d_Gamma;
		d_Beta1 := FLayerNorm1.d_Beta;
		
		if not d_Gamma1.IsValid then
		begin
			TCUDAMath.FreeDeviceMatrix(d_Input);
			Result := RunForwardPass(Input);
			Exit;
		end;

		// === Pre-Norm Path (most common) ===
		if FTransformerConfig.UsePreNorm then
		begin
			// Step 1: LayerNorm1 on GPU
			if not TCUDAMath.LayerNormForwardGPU(d_Input, d_Gamma1, d_Beta1, Epsilon,
				d_LN1, d_Mean1, d_Rstd1) then
			begin
				TCUDAMath.FreeDeviceMatrix(d_Input);
				Result := RunForwardPass(Input);
				Exit;
			end;
			TCUDAMath.FreeDeviceMatrix(d_Mean1);
			TCUDAMath.FreeDeviceMatrix(d_Rstd1);

			// Step 2: Attention on GPU (NOW FULLY RESIDENT)
			if not FAttention.ForwardGPU(d_LN1, d_AttOut, PositionOffset, False) then
			begin
				TCUDAMath.FreeDeviceMatrix(d_LN1);
				TCUDAMath.FreeDeviceMatrix(d_Input);
				Result := RunForwardPass(Input);
				Exit;
			end;
			TCUDAMath.FreeDeviceMatrix(d_LN1);

			// Step 3: Residual1 = Input + AttOut (GPU, in-place on d_Input)
			if not TCUDAMath.AddInplaceDeviceGPU(d_Input, d_AttOut) then
			begin
				TCUDAMath.FreeDeviceMatrix(d_AttOut);
				TCUDAMath.FreeDeviceMatrix(d_Input);
				Result := RunForwardPass(Input);
				Exit;
			end;
			TCUDAMath.FreeDeviceMatrix(d_AttOut);

			// Step 4: LayerNorm2 on GPU
			FLayerNorm2.EnsureGPUParams;
			d_Gamma2 := FLayerNorm2.d_Gamma;
			d_Beta2 := FLayerNorm2.d_Beta;
			
			if not d_Gamma2.IsValid then
			begin
				TCUDAMath.FreeDeviceMatrix(d_Input);
				Result := RunForwardPass(Input);
				Exit;
			end;

			if not TCUDAMath.LayerNormForwardGPU(d_Input, d_Gamma2, d_Beta2, Epsilon,
				d_LN2, d_Mean2, d_Rstd2) then
			begin
				TCUDAMath.FreeDeviceMatrix(d_Input);
				Result := RunForwardPass(Input);
				Exit;
			end;
			TCUDAMath.FreeDeviceMatrix(d_Mean2);
			TCUDAMath.FreeDeviceMatrix(d_Rstd2);

			// Step 5: FeedForward on GPU (FULLY RESIDENT)
			if not FFeedForward.ForwardGPU(d_LN2, d_FFOut) then
			begin
				TCUDAMath.FreeDeviceMatrix(d_LN2);
				TCUDAMath.FreeDeviceMatrix(d_Input);
				Result := RunForwardPass(Input);
				Exit;
			end;
			TCUDAMath.FreeDeviceMatrix(d_LN2);

			// Step 6: Residual2 = Input + FFOut (GPU, in-place on d_Input)
			if not TCUDAMath.AddInplaceDeviceGPU(d_Input, d_FFOut) then
			begin
				TCUDAMath.FreeDeviceMatrix(d_FFOut);
				TCUDAMath.FreeDeviceMatrix(d_Input);
				Result := RunForwardPass(Input);
				Exit;
			end;
			TCUDAMath.FreeDeviceMatrix(d_FFOut);

			// ========== SINGLE D2H TRANSFER ==========
			Result := TCUDAMath.GPUTensorToMatrix(d_Input);
			TCUDAMath.FreeDeviceMatrix(d_Input);
		end
		else
		begin
			// Post-Norm path - fallback to CPU for now
			TCUDAMath.FreeDeviceMatrix(d_Gamma1);
			TCUDAMath.FreeDeviceMatrix(d_Beta1);
			TCUDAMath.FreeDeviceMatrix(d_Input);
			Result := RunForwardPass(Input);
		end;
	except
		on E: Exception do
		begin
			// Cleanup on error and fallback
			TCUDAMath.FreeDeviceMatrix(d_Input);
			Result := RunForwardPass(Input);
		end;
	end;
end;

function TPascalGPTTransformerBlock.ForwardGPUForTraining(const Input: TDoubleMatrix; const PositionOffset: Integer = 0): TDoubleMatrix;
var
	d_Input, d_LN1, d_AttOut, d_Residual1, d_LN2, d_FFOut, d_Output: TDeviceMatrix;
	d_Gamma1, d_Beta1, d_Gamma2, d_Beta2: TDeviceMatrix;
	d_Mean1, d_Rstd1, d_Mean2, d_Rstd2: TDeviceMatrix;
	Epsilon: Single;
	Success: Boolean;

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
	Result := nil;
	ClearCache;
	FCachedInput := Input.Clone;

	// Validate GPU availability
	if not TCUDAContext.IsCudaAvailable then
	begin
		Result := RunForwardPass(Input);
		Exit;
	end;
	if not FTransformerConfig.UsePreNorm then
	begin
		Result := RunForwardPass(Input);
		Exit;
	end;

	Epsilon := 1e-5;
	Success := False;

	// Ensure GPU cache is clean before new forward
	ClearGPUForwardCache;

	if not TCUDAMath.MatrixToDeviceMatrix(Input, d_Input) then
	begin
		Result := RunForwardPass(Input);
		Exit;
	end;

	d_LN1 := TDeviceMatrix.Empty;
	d_AttOut := TDeviceMatrix.Empty;
	d_Residual1 := TDeviceMatrix.Empty;
	d_LN2 := TDeviceMatrix.Empty;
	d_FFOut := TDeviceMatrix.Empty;
	d_Output := TDeviceMatrix.Empty;
	d_Mean1 := TDeviceMatrix.Empty;
	d_Rstd1 := TDeviceMatrix.Empty;
	d_Mean2 := TDeviceMatrix.Empty;
	d_Rstd2 := TDeviceMatrix.Empty;

	try
		// LayerNorm1 on GPU
		FLayerNorm1.EnsureGPUParams;
		d_Gamma1 := FLayerNorm1.d_Gamma;
		d_Beta1 := FLayerNorm1.d_Beta;
		if not d_Gamma1.IsValid then
			Exit;
		if not TCUDAMath.LayerNormForwardGPU(d_Input, d_Gamma1, d_Beta1, Epsilon,
			d_LN1, d_Mean1, d_Rstd1) then
			Exit;

		// Attention on GPU (cache enabled)
		if not FAttention.ForwardGPU(d_LN1, d_AttOut, PositionOffset, True) then
			Exit;

		// Residual1 = Input + AttOut (preserve for backward)
		d_Residual1 := CloneDeviceMatrix(d_Input);
		if not d_Residual1.IsValid then
			Exit;
		if not TCUDAMath.AddInplaceDeviceGPU(d_Residual1, d_AttOut) then
			Exit;
		TCUDAMath.FreeDeviceMatrix(d_AttOut);

		// LayerNorm2 on GPU
		FLayerNorm2.EnsureGPUParams;
		d_Gamma2 := FLayerNorm2.d_Gamma;
		d_Beta2 := FLayerNorm2.d_Beta;
		if not d_Gamma2.IsValid then
			Exit;
		if not TCUDAMath.LayerNormForwardGPU(d_Residual1, d_Gamma2, d_Beta2, Epsilon,
			d_LN2, d_Mean2, d_Rstd2) then
			Exit;

		// FeedForward on GPU (cache enabled)
		if not FFeedForward.ForwardGPU_WithCacheGPU(d_LN2, d_FFOut) then
			Exit;

		// Output = Residual1 + FFOut (keep Residual1 for backward)
		d_Output := CloneDeviceMatrix(d_Residual1);
		if not d_Output.IsValid then
			Exit;
		if not TCUDAMath.AddInplaceDeviceGPU(d_Output, d_FFOut) then
			Exit;

		Result := TCUDAMath.GPUTensorToMatrix(d_Output);
		Success := Assigned(Result);

		// Commit GPU caches to the block
		if Success then
		begin
			Fd_Input := d_Input;
			Fd_LN1 := d_LN1;
			Fd_LN1_Mean := d_Mean1;
			Fd_LN1_Rstd := d_Rstd1;
			Fd_Residual1 := d_Residual1;
			Fd_LN2 := d_LN2;
			Fd_LN2_Mean := d_Mean2;
			Fd_LN2_Rstd := d_Rstd2;
			FForwardCacheGPUValid := True;

			d_Input := TDeviceMatrix.Empty;
			d_LN1 := TDeviceMatrix.Empty;
			d_Mean1 := TDeviceMatrix.Empty;
			d_Rstd1 := TDeviceMatrix.Empty;
			d_Residual1 := TDeviceMatrix.Empty;
			d_LN2 := TDeviceMatrix.Empty;
			d_Mean2 := TDeviceMatrix.Empty;
			d_Rstd2 := TDeviceMatrix.Empty;
		end;
	finally
		if d_Input.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Input);
		if d_AttOut.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_AttOut);
		if d_FFOut.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_FFOut);
		if d_Output.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Output);
		if d_LN1.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_LN1);
		if d_Residual1.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Residual1);
		if d_LN2.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_LN2);
		if d_Mean1.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Mean1);
		if d_Rstd1.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Rstd1);
		if d_Mean2.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Mean2);
		if d_Rstd2.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Rstd2);

		if not Success then
		begin
			ClearGPUForwardCache;
			AddToLog('[ForwardGPUForTraining] GPU path failed, falling back to CPU');
			Result := RunForwardPass(Input);
		end;
	end;
end;

function TPascalGPTTransformerBlock.ForwardGPUForTrainingDevice(var d_Input: TDeviceMatrix; out d_Output: TDeviceMatrix;
	 const PositionOffset: Integer = 0): Boolean;
var
	d_LN1, d_AttOut, d_Residual1, d_LN2, d_FFOut: TDeviceMatrix;
	d_Gamma1, d_Beta1, d_Gamma2, d_Beta2: TDeviceMatrix;
	d_Mean1, d_Rstd1, d_Mean2, d_Rstd2: TDeviceMatrix;
	Epsilon: Single;
	Success: Boolean;
	Stage: string;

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

	ClearCache;

	// Validate GPU availability
	if not TCUDAContext.IsCudaAvailable then
		Exit;
	if not FTransformerConfig.UsePreNorm then
		Exit;
	if not d_Input.IsValid then
		Exit;

	Epsilon := 1e-5;
	Success := False;

	// Ensure GPU cache is clean before new forward
	ClearGPUForwardCache;

	d_LN1 := TDeviceMatrix.Empty;
	d_AttOut := TDeviceMatrix.Empty;
	d_Residual1 := TDeviceMatrix.Empty;
	d_LN2 := TDeviceMatrix.Empty;
	d_FFOut := TDeviceMatrix.Empty;
	d_Mean1 := TDeviceMatrix.Empty;
	d_Rstd1 := TDeviceMatrix.Empty;
	d_Mean2 := TDeviceMatrix.Empty;
	d_Rstd2 := TDeviceMatrix.Empty;

	try
		Stage := 'layernorm1';
		// LayerNorm1 on GPU
		FLayerNorm1.EnsureGPUParams;
		d_Gamma1 := FLayerNorm1.d_Gamma;
		d_Beta1 := FLayerNorm1.d_Beta;
		if not d_Gamma1.IsValid then
			Exit;
		if not TCUDAMath.LayerNormForwardGPU(d_Input, d_Gamma1, d_Beta1, Epsilon,
			d_LN1, d_Mean1, d_Rstd1) then
			Exit;

		Stage := 'attention';
		// Attention on GPU (cache enabled)
		if not FAttention.ForwardGPU(d_LN1, d_AttOut, PositionOffset, True) then
			Exit;

		Stage := 'residual1';
		// Residual1 = Input + AttOut (preserve for backward)
		d_Residual1 := CloneDeviceMatrix(d_Input);
		if not d_Residual1.IsValid then
			Exit;
		if not TCUDAMath.AddInplaceDeviceGPU(d_Residual1, d_AttOut) then
			Exit;
		TCUDAMath.FreeDeviceMatrix(d_AttOut);

		Stage := 'layernorm2';
		// LayerNorm2 on GPU
		FLayerNorm2.EnsureGPUParams;
		d_Gamma2 := FLayerNorm2.d_Gamma;
		d_Beta2 := FLayerNorm2.d_Beta;
		if not d_Gamma2.IsValid then
			Exit;
		if not TCUDAMath.LayerNormForwardGPU(d_Residual1, d_Gamma2, d_Beta2, Epsilon,
			d_LN2, d_Mean2, d_Rstd2) then
			Exit;

		Stage := 'feedforward';
		// FeedForward on GPU (cache enabled)
		if not FFeedForward.ForwardGPU_WithCacheGPU(d_LN2, d_FFOut) then
			Exit;

		Stage := 'output residual';
		// Output = Residual1 + FFOut (keep Residual1 for backward)
		d_Output := CloneDeviceMatrix(d_Residual1);
		if not d_Output.IsValid then
			Exit;
		if not TCUDAMath.AddInplaceDeviceGPU(d_Output, d_FFOut) then
			Exit;
		TCUDAMath.FreeDeviceMatrix(d_FFOut);

		// Commit GPU caches to the block (take ownership of d_Input)
		Fd_Input := d_Input;
		Fd_LN1 := d_LN1;
		Fd_LN1_Mean := d_Mean1;
		Fd_LN1_Rstd := d_Rstd1;
		Fd_Residual1 := d_Residual1;
		Fd_LN2 := d_LN2;
		Fd_LN2_Mean := d_Mean2;
		Fd_LN2_Rstd := d_Rstd2;
		FForwardCacheGPUValid := True;

		d_Input := TDeviceMatrix.Empty;
		d_LN1 := TDeviceMatrix.Empty;
		d_Mean1 := TDeviceMatrix.Empty;
		d_Rstd1 := TDeviceMatrix.Empty;
		d_Residual1 := TDeviceMatrix.Empty;
		d_LN2 := TDeviceMatrix.Empty;
		d_Mean2 := TDeviceMatrix.Empty;
		d_Rstd2 := TDeviceMatrix.Empty;

		Success := True;
		Result := True;
	except
		on E: Exception do
			raise Exception.CreateFmt('ForwardGPUForTrainingDevice[%s]: %s', [Stage, E.Message]);
	end;

	if d_AttOut.IsValid then
		TCUDAMath.FreeDeviceMatrix(d_AttOut);
	if d_FFOut.IsValid then
		TCUDAMath.FreeDeviceMatrix(d_FFOut);

	if not Success then
	begin
		ClearGPUForwardCache;
		d_Output := TDeviceMatrix.Empty;
	end;

end;

{ ===============================================================================
	Backward Pass Implementation
	=============================================================================== }
procedure TPascalGPTTransformerBlock.Backward(const UpstreamGrad: TDoubleMatrix; out DownstreamGrad: TDoubleMatrix);
begin
	if FForwardCacheGPUValid then
		raise EInvalidOpException.Create('CPU Backward called while GPU cache is active. Use BackwardGPU.');
	if not Assigned(FCachedInput) then
		raise Exception.Create('Forward pass must be called before Backward');

	try
		BackwardWithDetails(UpstreamGrad, FCachedIntermediateStates, DownstreamGrad);
	finally
		// For now, to be safe against leaks if Forward isn't called again soon:
		ClearCache;
	end;
end;

procedure TPascalGPTTransformerBlock.BackwardGPU(const UpstreamGrad: TDoubleMatrix; out DownstreamGrad: TDoubleMatrix);
var
	d_GradOutput, d_GradLN2, d_GradResidual1_LN, d_GradLN1, d_GradInputLN1: TDeviceMatrix;
begin
	DownstreamGrad := nil;

	if not FForwardCacheGPUValid then
		raise EInvalidOpException.Create('BackwardGPU called without a valid GPU forward cache');
	if not Assigned(FCachedInput) then
		raise Exception.Create('Forward pass must be called before BackwardGPU');
	if not FTransformerConfig.UsePreNorm then
		raise EInvalidOpException.Create('BackwardGPU currently supports Pre-Norm only');

	d_GradOutput := TDeviceMatrix.Empty;
	d_GradLN2 := TDeviceMatrix.Empty;
	d_GradLN1 := TDeviceMatrix.Empty;
	d_GradResidual1_LN := TDeviceMatrix.Empty;
	d_GradInputLN1 := TDeviceMatrix.Empty;

	try
		// === FFN Backward on GPU ===
		if not TCUDAMath.MatrixToDeviceMatrix(UpstreamGrad, d_GradOutput) then
			raise EInvalidOpException.Create('BackwardGPU: failed to upload upstream grad');
		if not FFeedForward.BackwardGPU(d_GradOutput, d_GradLN2) then
			raise EInvalidOpException.Create('BackwardGPU: FeedForward.BackwardGPU failed');
		// === LayerNorm2 Backward on GPU ===
		if not FLayerNorm2.BackwardGPU(Fd_Residual1, d_GradLN2, Fd_LN2_Mean, Fd_LN2_Rstd, d_GradResidual1_LN) then
			raise EInvalidOpException.Create('BackwardGPU: LayerNorm2.BackwardGPU failed');
		TCUDAMath.FreeDeviceMatrix(d_GradLN2);

		// === Residual1 Gradient (GPU): dResidual1 = dUpstream + dLN2 ===
		if not TCUDAMath.AddInplaceDeviceGPU(d_GradOutput, d_GradResidual1_LN) then
			raise EInvalidOpException.Create('BackwardGPU: failed to accumulate residual1 grad');
		TCUDAMath.FreeDeviceMatrix(d_GradResidual1_LN);

		// === Attention Backward on GPU ===
		if not FAttention.BackwardGPU(Fd_LN1, d_GradOutput, d_GradLN1) then
			raise EInvalidOpException.Create('BackwardGPU: Attention.BackwardGPU failed');
		// === LayerNorm1 Backward on GPU ===
		if not FLayerNorm1.BackwardGPU(Fd_Input, d_GradLN1, Fd_LN1_Mean, Fd_LN1_Rstd, d_GradInputLN1) then
			raise EInvalidOpException.Create('BackwardGPU: LayerNorm1.BackwardGPU failed');
		TCUDAMath.FreeDeviceMatrix(d_GradLN1);

		// === Downstream Gradient (GPU): dInput = dResidual1 + dLN1 ===
		if not TCUDAMath.AddInplaceDeviceGPU(d_GradOutput, d_GradInputLN1) then
			raise EInvalidOpException.Create('BackwardGPU: failed to accumulate input grad');
		TCUDAMath.FreeDeviceMatrix(d_GradInputLN1);

		DownstreamGrad := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_GradOutput));
	finally
		if d_GradOutput.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_GradOutput);
		if d_GradLN2.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_GradLN2);
		if d_GradLN1.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_GradLN1);
		if d_GradResidual1_LN.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_GradResidual1_LN);
		if d_GradInputLN1.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_GradInputLN1);

		ClearCache;
	end;
end;

function TPascalGPTTransformerBlock.BackwardGPUDevice(var d_UpstreamGrad: TDeviceMatrix; out d_DownstreamGrad: TDeviceMatrix): Boolean;
var
	d_GradOutput, d_GradLN2, d_GradResidual1_LN, d_GradLN1, d_GradInputLN1: TDeviceMatrix;
begin
	Result := False;
	d_DownstreamGrad := TDeviceMatrix.Empty;

	if not FForwardCacheGPUValid then
		Exit;
	if not FTransformerConfig.UsePreNorm then
		Exit;
	if not d_UpstreamGrad.IsValid then
		Exit;

	d_GradOutput := d_UpstreamGrad;
	d_GradLN2 := TDeviceMatrix.Empty;
	d_GradLN1 := TDeviceMatrix.Empty;
	d_GradResidual1_LN := TDeviceMatrix.Empty;
	d_GradInputLN1 := TDeviceMatrix.Empty;

	try
		// === FFN Backward on GPU ===
		if not FFeedForward.BackwardGPU(d_GradOutput, d_GradLN2) then Exit;
		// === LayerNorm2 Backward on GPU ===
		if not FLayerNorm2.BackwardGPU(Fd_Residual1, d_GradLN2, Fd_LN2_Mean, Fd_LN2_Rstd, d_GradResidual1_LN) then Exit;
		TCUDAMath.FreeDeviceMatrix(d_GradLN2);

		// === Residual1 Gradient (GPU): dResidual1 = dUpstream + dLN2 ===
		if not TCUDAMath.AddInplaceDeviceGPU(d_GradOutput, d_GradResidual1_LN) then Exit;
		TCUDAMath.FreeDeviceMatrix(d_GradResidual1_LN);

		// === Attention Backward on GPU ===
		if not FAttention.BackwardGPU(Fd_LN1, d_GradOutput, d_GradLN1) then Exit;
		// === LayerNorm1 Backward on GPU ===
		if not FLayerNorm1.BackwardGPU(Fd_Input, d_GradLN1, Fd_LN1_Mean, Fd_LN1_Rstd, d_GradInputLN1) then Exit;
		TCUDAMath.FreeDeviceMatrix(d_GradLN1);

		// === Downstream Gradient (GPU): dInput = dResidual1 + dLN1 ===
		if not TCUDAMath.AddInplaceDeviceGPU(d_GradOutput, d_GradInputLN1) then Exit;
		TCUDAMath.FreeDeviceMatrix(d_GradInputLN1);

		d_DownstreamGrad := d_GradOutput;
		d_UpstreamGrad := TDeviceMatrix.Empty;
		d_GradOutput := TDeviceMatrix.Empty;
		Result := True;
	finally
		if d_GradOutput.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_GradOutput);
		if d_GradLN2.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_GradLN2);
		if d_GradLN1.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_GradLN1);
		if d_GradResidual1_LN.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_GradResidual1_LN);
		if d_GradInputLN1.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_GradInputLN1);

		ClearCache;
	end;
end;

procedure TPascalGPTTransformerBlock.BackwardWithDetails(const UpstreamGrad: TDoubleMatrix;
const States: TArray<TDoubleMatrix>; out DownstreamGrad: TDoubleMatrix);
var
	GradFromLN2, GradFromFF, GradFromResidual1: TDoubleMatrix;
	GradFromAttention, GradFromLN1: TDoubleMatrix;
	GradResidual1: TDoubleMatrix;
	GradNormalized1: TDoubleMatrix;
begin
	// Simplified backward pass implementation.
	// Note: this is not a mathematically perfect transformer backward,
	// but it avoids using uninitialized gradients and will accumulate
	// reasonable parameter gradients for Attention, FFN and LayerNorms.

	GradFromLN2 := nil;
	GradFromFF := nil;
	GradFromResidual1 := nil;
	GradFromAttention := nil;
	GradFromLN1 := nil;
	GradResidual1 := nil;
	GradNormalized1 := nil;
	DownstreamGrad := nil;

	if FTransformerConfig.UsePreNorm then
	begin
		// Pre-norm:
		// States[0] = Normalized1
		// States[1] = Residual1
		// States[2] = Normalized2
		// States[3] = Result

		// Output = Residual1 + FF(Normalized2)
		// dL/dOutput = UpstreamGrad

		// 1) FFN parameters: input = States[2] (Normalized2), grad_output = UpstreamGrad
		// dL/d(Normalized2) comes from FF.Backward
		FFeedForward.Backward(States[2], UpstreamGrad, GradFromFF);

		// 2) LayerNorm2: grad_output = GradFromFF
		// Normalized2 = LN2(Residual1)
		// dL/d(Residual1)_via_LN2 = LN2.Backward(GradFromFF)
		try
			FLayerNorm2.Backward(GradFromFF, GradFromLN2);

			// 3) Residual1 Gradient
			// Residual1 affects Output directly (skip) AND via LN2->FF path
			// dL/dResidual1 = UpstreamGrad + dL/d(Residual1)_via_LN2
			GradResidual1 := UpstreamGrad.Add(GradFromLN2);

			// 4) Attention parameters: input = States[0] (Normalized1)
			// Residual1 = Input + Attention(Normalized1)
			// dL/dAttention = dL/dResidual1
			// dL/d(Normalized1) comes from Attention.Backward
			FAttention.Backward(States[0], GradResidual1, GradFromAttention);

			// 5) LayerNorm1 Gradient
			// Normalized1 = LN1(Input)
			// dL/dInput = LN1.Backward(GradFromAttention)
			FLayerNorm1.Backward(GradFromAttention, GradFromLN1);

			// 6) Downstream Gradient
			// Input affects Residual1 directly (skip) AND via LN1->Attention path
			// dL/dInput = dL/dResidual1 (skip) + dL/dInput_via_LN1
			// Note: dL/dResidual1 is GradResidual1
			DownstreamGrad := GradResidual1.Add(GradFromLN1);

		finally
			if Assigned(GradFromFF) then
				GradFromFF.Free;
			if Assigned(GradFromLN2) then
				GradFromLN2.Free;
			if Assigned(GradResidual1) then
				GradResidual1.Free;
			if Assigned(GradFromAttention) then
				GradFromAttention.Free;
			if Assigned(GradFromLN1) then
				GradFromLN1.Free;
		end;
	end
	else
	begin
		// Post-norm (simplified):
		// States[0] = AttentionOut
		// States[1] = Normalized1
		// States[2] = FFOut
		// States[3] = Result (via FLayerNorm2)

		try
			// 1) Top LayerNorm2: use UpstreamGrad as dL/d(output of LN2)
			FLayerNorm2.Backward(UpstreamGrad, GradFromLN2);

			// 2) FFN parameters: input = States[1] (Normalized1),
			// grad_output = GradFromLN2
			// Post-Norm: Residual2 = Normalized1 + FF(Normalized1).
			// Result = LN2(Residual2).
			// dL/dResidual2 = GradFromLN2.
			// dL/dFF = GradFromLN2.
			// dL/dNormalized1 (via FF) = FF.Backward(States[1], GradFromLN2).
			FFeedForward.Backward(States[1], GradFromLN2, GradFromFF);

			// dL/dNormalized1 (total) = GradFromLN2 (skip) + GradFromFF.
			GradNormalized1 := GradFromLN2.Add(GradFromFF);

			// 3) LayerNorm1 backward
			// Normalized1 = LN1(Residual1).
			// dL/dResidual1 = LN1.Backward(GradNormalized1, GradFromLN1).
			FLayerNorm1.Backward(GradNormalized1, GradFromLN1);

			// 4) Attention
			// Residual1 = Input + Attention(Input).
			// dL/dAttention = GradFromLN1.
			// dL/dInput (via Attention) = Attention.Backward(Input, GradFromLN1).
			// dL/dInput (via skip) = GradFromLN1.
			// Total dL/dInput = GradFromLN1 + dL/dInput_via_Attn.

			FAttention.Backward(States[0], GradFromLN1, GradFromAttention);
			DownstreamGrad := GradFromLN1.Add(GradFromAttention);

		finally
			if Assigned(GradFromLN2) then
				GradFromLN2.Free;
			if Assigned(GradNormalized1) then
				GradNormalized1.Free;
			if Assigned(GradFromFF) then
				GradFromFF.Free;
			if Assigned(GradFromLN1) then
				GradFromLN1.Free;
			if Assigned(GradFromAttention) then
				GradFromAttention.Free;
		end;
	end;
end;

{ ===============================================================================
	Training and Weight Updates
	=============================================================================== }
procedure TPascalGPTTransformerBlock.UpdateWeights(LearningRate: Double);
begin
	if LearningRate <= 0 then
		raise EArgumentException.Create('Learning rate must be positive');

	// Update all sub-components
	FAttention.UpdateWeights(LearningRate);
	FFeedForward.UpdateWeights(LearningRate);
	FLayerNorm1.UpdateWeights(LearningRate);
	FLayerNorm2.UpdateWeights(LearningRate);

	Inc(FUpdateCount);
	
	// Mark cached double weights as dirty so they are refreshed next time they are needed
	FWeights64Dirty := True;
	
	AddToLog(Format('TransformerBlock weight update #%d completed with LR: %.6f', [FUpdateCount, LearningRate]));
end;

procedure TPascalGPTTransformerBlock.ZeroGradients;
begin
	FAttention.ZeroGradients;
	FFeedForward.ZeroGradients;
	FLayerNorm1.ZeroGradients;
	FLayerNorm2.ZeroGradients;
end;

procedure TPascalGPTTransformerBlock.ApplyGradientClipping(MaxNorm: Double);
begin
	if MaxNorm <= 0 then
		raise EArgumentException.Create('MaxNorm must be positive');
	// LayerNorm gradients are typically small, no clipping needed
	FFeedForward.ApplyGradientClipping(MaxNorm);
end;

procedure TPascalGPTTransformerBlock.SetDropoutRate(Value: Double);
begin
	if (Value < 0.0) or (Value >= 1.0) then
		Exit; // Safety check

	FTransformerConfig.DropoutRate := Value;
	FAttention.SetDropoutRate(Value);
	FFeedForward.SetDropoutRate(Value);
end;

procedure TPascalGPTTransformerBlock.SetBatchIsolation(BlockSize: Integer);
begin
	FAttention.SetBatchIsolation(BlockSize);
end;

{ ===============================================================================
	Utility and Analysis Methods
	=============================================================================== }
procedure TPascalGPTTransformerBlock.ShowStatistics;
var
	AttentionParams, FFParams, LayerNormParams: Integer;
begin
	AttentionParams := FAttention.ParameterCount;
	FFParams := FFeedForward.ParameterCount;
	LayerNormParams := 4 * FTransformerConfig.EmbedDim; // 2 * (gamma + beta) for both layer norms

	AddToLog(Format('EmbedDim: %d, Heads: %d, HeadDim: %d, HiddenDim: %d', [FTransformerConfig.EmbedDim, FTransformerConfig.NumHeads,
		 FTransformerConfig.EmbedDim div FTransformerConfig.NumHeads, FTransformerConfig.HiddenDim]));
	AddToLog(Format('Architecture: %s', [IfThen(FTransformerConfig.UsePreNorm, 'Pre-Norm', 'Post-Norm')]));
	AddToLog(Format('Parameters -> Attention: %d, FeedForward: %d, LayerNorm: %d', [AttentionParams, FFParams, LayerNormParams]));
	AddToLog(Format('Total Parameters: %d', [GetParameterCount]));
	AddToLog(Format('Update Count: %d', [FUpdateCount]));
	AddToLog(Format('Causal Mask: %s', [BoolToStr(FTransformerConfig.UseCausalMask, true)]));
	AddToLog('');
end;

procedure TPascalGPTTransformerBlock.ShowGPUStats;
begin
	AddToLog('--- GPU Statistics ---');
	AddToLog(Format('UseGPU: %s', [BoolToStr(FUseGPU, True)]));
	AddToLog(Format('CUDA Available: %s', [BoolToStr(TCUDAContext.IsCudaAvailable, True)]));
	if TCUDAContext.IsCudaAvailable then
		AddToLog(TCUDAMath.GetDiagnosticReport);
	AddToLog('');
end;

procedure TPascalGPTTransformerBlock.ShowDetailedStats;
begin
	ShowStatistics;
	AddToLog('');
	AddToLog('--- Sub-Component Details ---');

	AddToLog(' >> Attention Layer:');
	FAttention.ShowStatistics;
	AddToLog('');

	AddToLog(' >> FeedForward Layer:');
	FFeedForward.ShowStatistics;
	AddToLog('');

	AddToLog(' >> Layer Normalization:');
	AddToLog(Format('  LayerNorm1 - Gamma[0:2]: [%.3f, %.3f, %.3f]', [FLayerNorm1.Gamma[0, 0], FLayerNorm1.Gamma[1, 0],
		 FLayerNorm1.Gamma[2, 0]]));
	AddToLog(Format('  LayerNorm1 - Beta[0:2]: [%.3f, %.3f, %.3f]', [FLayerNorm1.Beta[0, 0], FLayerNorm1.Beta[1, 0],
		 FLayerNorm1.Beta[2, 0]]));
	AddToLog(Format('  LayerNorm2 - Gamma[0:2]: [%.3f, %.3f, %.3f]', [FLayerNorm2.Gamma[0, 0], FLayerNorm2.Gamma[1, 0],
		 FLayerNorm2.Gamma[2, 0]]));
	AddToLog(Format('  LayerNorm2 - Beta[0:2]: [%.3f, %.3f, %.3f]', [FLayerNorm2.Beta[0, 0], FLayerNorm2.Beta[1, 0],
		 FLayerNorm2.Beta[2, 0]]));
	AddToLog('');
end;

procedure TPascalGPTTransformerBlock.TestForward(const TestInput: TDoubleMatrix);
var
	Output: TDoubleMatrix;
	AttentionWeights: TDoubleMatrix;
	IntermediateStates: TArray<TDoubleMatrix>;
	i: Integer;
begin
	try
		Output := ForwardWithDetails(TestInput, AttentionWeights, IntermediateStates);
		try
			AddToLog(Format('TransformerBlock forward test successful: %dx%d → %dx%d', [TestInput.Width, TestInput.Height,
				 Output.Width, Output.Height]));

			// Show first few values
			for i := 0 to Min(2, Output.Width - 1) do
				AddToLog(Format('Output Row %d: [%.3f, %.3f, %.3f, ...]', [i, Output[i, 0], Output[i, 1], Output[i, 2]]));

			// Show attention pattern
			if Assigned(AttentionWeights) then
			begin
				AddToLog('Attention pattern (first row):');
				for i := 0 to Min(4, AttentionWeights.Height - 1) do
					Write(Format('%.3f ', [AttentionWeights[0, i]]));
				AddToLog('...');
			end;

		finally
			Output.Free;
			if Assigned(AttentionWeights) then
				AttentionWeights.Free;
			for var State in IntermediateStates do
				if Assigned(State) then
					State.Free;
		end;
	except
		on E: Exception do
			AddToLog('TransformerBlock forward test failed: ' + E.Message);
	end;
end;

function TPascalGPTTransformerBlock.AnalyzeActivations(const Input: TDoubleMatrix): string;
var
	Output, AttentionWeights: TDoubleMatrix;
	IntermediateStates: TArray<TDoubleMatrix>;
	InputMean, OutputMean, AttentionEntropy: Double;
	i, j: Integer;
	Sum, Weight: Double;
begin
	Output := ForwardWithDetails(Input, AttentionWeights, IntermediateStates);
	try
		// Basic statistics
		InputMean := Input.GetMeanValue(false);
		OutputMean := Output.GetMeanValue(false);

		AttentionEntropy := 0.0;

		if Assigned(AttentionWeights) then
		begin
			// small epsilon to avoid log(0)
			// iterate over each row (or column, depending on how you treat sequences)
			for i := 0 to AttentionWeights.Width - 1 do
			begin
				Sum := 0.0;
				for j := 0 to AttentionWeights.Height - 1 do
				begin
					Weight := AttentionWeights[i, j];

					// skip zeros or very small values to avoid log(0)
					if Weight <= EPSILON then
						Continue;

					// Optional safety: clamp to [0, 1] without extra matrices
					if Weight > 1.0 then
						Weight := 1.0;

					// Shannon entropy contribution: -p * ln(p)
					Sum := Sum - Weight * Ln(Weight);
				end;

				// accumulate entropy per row
				AttentionEntropy := AttentionEntropy + Sum;
			end;

			// average over rows
			AttentionEntropy := AttentionEntropy / AttentionWeights.Width;
		end;

		Result := Format('Activation Analysis: Input=%.3f, Output=%.3f, AttentionEntropy=%.3f',
			 [InputMean, OutputMean, AttentionEntropy]);

	finally
		Output.Free;
		if Assigned(AttentionWeights) then
			AttentionWeights.Free;
		for var State in IntermediateStates do
			if Assigned(State) then
				State.Free;
	end;
end;

{ ===============================================================================
	Validation Methods
	=============================================================================== }
function TPascalGPTTransformerBlock.ValidateTransformerBlock: boolean;
var
	TestInput, TestOutput: TDoubleMatrix;
begin
	Result := true;

	try
		// Validate individual components
		if not FAttention.ValidateAttention then
		begin
			AddToLog('Validation failed: Attention layer validation failed');
			Result := false;
		end;

		if not FFeedForward.ValidateFeedForward then
		begin
			AddToLog('Validation failed: FeedForward layer validation failed');
			Result := false;
		end;

		// Test forward pass with small input
		TestInput := TDoubleMatrix.CreateRand(FTransformerConfig.EmbedDim, 3, TRandomAlgorithm.raSystem, 1234);
		try
			// x' = -0.1 + 0.2 * x  -> map [0..1] para [-0.1..+0.1]
			TestInput.ScaleAndAddInPlace(-0.1, 0.2);
			TestOutput := RunForwardPass(TestInput);
			try
				// Check output dimensions
				if (TestOutput.Height <> 3) or (TestOutput.Width <> FTransformerConfig.EmbedDim) then
				begin
					AddToLog('Validation failed: Forward pass output dimensions incorrect');
					Result := false;
				end;

				// Check for reasonable output values
				var
				OutputMean := TestOutput.GetMeanValue(false);
				if IsNaN(OutputMean) or IsInfinite(OutputMean) then
				begin
					AddToLog('Validation failed: Forward pass produced NaN or infinite outputs');
					Result := false;
				end;

			finally
				TestOutput.Free;
			end;
		finally
			TestInput.Free;
		end;

		if Result then
			AddToLog('TransformerBlock validation passed');

	except
		on E: Exception do
		begin
			AddToLog('Validation failed with exception: ' + E.Message);
			Result := false;
		end;
	end;
end;

function TPascalGPTTransformerBlock.TestRoundTrip(const TestInput: TDoubleMatrix): boolean;
var
	Output: TDoubleMatrix;
	InputMean, OutputMean: Double;
begin
	try
		// Forward pass
		Output := RunForwardPass(TestInput);
		try
			// Check that we get reasonable transformation
			InputMean := TestInput.GetMeanValue(false);
			OutputMean := Output.GetMeanValue(false);

			// Result is valid if we don't crash and get finite outputs
			Result := not IsNaN(OutputMean) and not IsInfinite(OutputMean);

			AddToLog(Format('TransformerBlock round-trip test: Input mean=%.6f, Output mean=%.6f, Success=%s',
				 [InputMean, OutputMean, BoolToStr(Result, true)]));

		finally
			Output.Free;
		end;
	except
		on E: Exception do
		begin
			AddToLog('TransformerBlock round-trip test failed with exception: ' + E.Message);
			Result := false;
		end;
	end;
end;

{ ===============================================================================
	Private Helper Methods
	=============================================================================== }
function TPascalGPTTransformerBlock.AddResidual(const Input, Residual: TDoubleMatrix): TDoubleMatrix;
begin
	// Strict shape check before addition
	if (Input.Width = Residual.Width) and (Input.Height = Residual.Height) then
		Result := Input.Add(Residual)
	else
		raise EArgumentException.CreateFmt('Residual dimension mismatch: Input=%dx%d, Residual=%dx%d',
			 [Input.Width, Input.Height, Residual.Width, Residual.Height]);
end;

function TPascalGPTTransformerBlock.GetParameterCount: Integer;
begin
	Result := FTransformerConfig.GetParameterCount;
end;

procedure RegisterMatrixTensor(var List: TArray<TTensorInfo>; const Name: string; const M: TFP16Matrix;
const DType: TDType = dtF16);
var
	Info: TTensorInfo;
begin
	if M = nil then
		Exit;

	Info.Name := Name;
	Info.DType := DType;
	Info.Shape := TArray<Integer>.Create(M.Height, M.Width);
	Info.Data := M.GetDataPtr; // ← PWord (FP16)
	Info.MatrixAddr := Pointer(M);
	Info.LineWidth := M.Width * SizeOf(THalf); // pitch em bytes (row-major assumido)
	FillDataSize(Info);
	List := List + [Info];

end;

procedure RegisterMatrixTensor(var List: TArray<TTensorInfo>; const Name: string; const M: TDoubleMatrix;
const DType: TDType);
var
	Info: TTensorInfo;
begin
	if M = nil then
		Exit;

	// Basic metadata
	Info.Name := Name;
	Info.DType := DType;

	// Shape taken directly from the matrix (no guessing)
	Info.Shape := TArray<Integer>.Create(M.Height, M.Width);

	// Pointer to the first visible element
	Info.Data := M.StartElement;

	// Matrix address, so we can inspect it later if needed
	Info.MatrixAddr := M; // Pointer(M);

	// Pitch (in bytes) between rows
	Info.LineWidth := M.LineWidth;

	FillDataSize(Info); // uses Shape and DType to fill DataSize

	List := List + [Info];
end;

procedure TPascalGPTTransformerBlock.AddToLog(const AMessage: string; Display: boolean = true);
begin
	if Display then
		Writeln(AMessage);
	if Assigned(FTransformerConfig.Logger) then
		FTransformerConfig.Logger.Add(AMessage);
end;

procedure RegisterBias1D(var List: TArray<TTensorInfo>; const Name: string; const B: TDoubleMatrix;
const DType: TDType);
var
	Info: TTensorInfo;
	Dim: Integer;
begin
	if B = nil then
		Exit;

	// We assume bias is stored as [Dim x 1] or [1 x Dim]
	if (B.Height = 1) then
		Dim := B.Width
	else if (B.Width = 1) then
		Dim := B.Height
	else
		raise Exception.CreateFmt('Bias %s is not 1D compatible (H=%d, W=%d)', [Name, B.Height, B.Width]);

	Info.Name := Name;
	Info.DType := DType;
	Info.Shape := TArray<Integer>.Create(Dim); // true 1D shape

	Info.Data := B.StartElement;
	Info.MatrixAddr := Pointer(B);
	Info.LineWidth := B.LineWidth;

	FillDataSize(Info);
	List := List + [Info];
end;

procedure TPascalGPTTransformerBlock.RegisterTensors(var TensorList: TArray<TTensorInfo>;
	var TempMatrices: TArray<TDoubleMatrix>; const LayerIndex: Integer;
	ADtype: TDType; Transpose: boolean = false);
const
	AttentionPrefix = 'self_attn';
	MLPPath = 'mlp';
	InputNorm = 'input_layernorm';
	PostAttentionNorm = 'post_attention_layernorm';
var
	Prefix: string;

	function ConvertAndTrack(FP16Mat: TFP16Matrix; DoTranspose: Boolean): TDoubleMatrix;
	begin
		Result := FP16Mat.ToDoubleMatrix;
		if DoTranspose then
			Result.TransposeInPlace;
		TempMatrices := TempMatrices + [Result];
	end;

	// F1: export the FP64 master the model trains and runs with (no FP16 rounding)
	function CloneAndTrack(Master: TDoubleMatrix; DoTranspose: Boolean): TDoubleMatrix;
	begin
		Result := Master.Clone;
		if DoTranspose then
			Result.TransposeInPlace;
		TempMatrices := TempMatrices + [Result];
	end;

	procedure SafeRegisterMatrix(const NameSuffix: string; Matrix: TDoubleMatrix);
	begin
		if Assigned(Matrix) then
			RegisterMatrixTensor(TensorList, Prefix + NameSuffix, Matrix, ADtype);
	end;

	procedure SafeRegister1D(const NameSuffix: string; Vec: TDoubleMatrix);
	begin
		if Assigned(Vec) then
			RegisterBias1D(TensorList, Prefix + NameSuffix, Vec, ADtype);
	end;

	// Helper: create a zero-filled bias vector and track it for cleanup
	function CreateZeroBiasAndTrack(Dim: Integer): TDoubleMatrix;
	begin
		Result := TDoubleMatrix.Create(Dim, 1, 0.0);
		TempMatrices := TempMatrices + [Result];
	end;

	// Helper to conditionally prepare bias vectors
	function PrepareBias(BiasVec: TDoubleMatrix): TDoubleMatrix;
	begin
		if Transpose then
		begin
			Result := BiasVec.Clone;
			Result.TransposeInPlace;
			TempMatrices := TempMatrices + [Result];
		end
		else
			Result := BiasVec;  // Use directly without cloning
	end;

begin
	if not Assigned(FAttention) then
		raise Exception.CreateFmt('Attention layer not assigned in block %d', [LayerIndex]);
	if not Assigned(FFeedForward) then
		raise Exception.CreateFmt('FeedForward layer not assigned in block %d', [LayerIndex]);
	if not Assigned(FLayerNorm1) or not Assigned(FLayerNorm2) then
		raise Exception.CreateFmt('LayerNorm not assigned in block %d', [LayerIndex]);

	Prefix := Format('model.layers.%d.', [LayerIndex]);

	// Register all tensors (works for both Transpose true and false)
	SafeRegisterMatrix(AttentionPrefix + '.q_proj.weight', CloneAndTrack(FAttention.GetCachedQueryWeights, Transpose));
	SafeRegisterMatrix(AttentionPrefix + '.k_proj.weight', CloneAndTrack(FAttention.GetCachedKeyWeights, Transpose));
	SafeRegisterMatrix(AttentionPrefix + '.v_proj.weight', CloneAndTrack(FAttention.GetCachedValueWeights, Transpose));
	SafeRegisterMatrix(AttentionPrefix + '.o_proj.weight', CloneAndTrack(FAttention.GetCachedOutputWeights, Transpose));
	
	// Attention projection biases (zero-filled for HuggingFace compatibility)
	if FTransformerConfig.UseBias then
	begin
		SafeRegister1D(AttentionPrefix + '.q_proj.bias', CreateZeroBiasAndTrack(FTransformerConfig.EmbedDim));
		SafeRegister1D(AttentionPrefix + '.k_proj.bias', CreateZeroBiasAndTrack(FTransformerConfig.EmbedDim));
		SafeRegister1D(AttentionPrefix + '.v_proj.bias', CreateZeroBiasAndTrack(FTransformerConfig.EmbedDim));
		SafeRegister1D(AttentionPrefix + '.o_proj.bias', CreateZeroBiasAndTrack(FTransformerConfig.EmbedDim));
	end;
	
	SafeRegisterMatrix(MLPPath + '.w1.weight', CloneAndTrack(FFeedForward.GetCachedWeights1, Transpose));
	SafeRegister1D(MLPPath + '.w1.bias', PrepareBias(FFeedForward.Bias1));
	SafeRegisterMatrix(MLPPath + '.w2.weight', CloneAndTrack(FFeedForward.GetCachedWeights2, Transpose));
	SafeRegister1D(MLPPath + '.w2.bias', PrepareBias(FFeedForward.Bias2));
	SafeRegister1D(InputNorm + '.weight', PrepareBias(FLayerNorm1.Gamma));
	SafeRegister1D(InputNorm + '.bias', PrepareBias(FLayerNorm1.Beta));
	SafeRegister1D(PostAttentionNorm + '.weight', PrepareBias(FLayerNorm2.Gamma));
	SafeRegister1D(PostAttentionNorm + '.bias', PrepareBias(FLayerNorm2.Beta));
end;

procedure TPascalGPTTransformerBlock.EnsureDoubleWeights;
begin
	if not FWeights64Dirty then
		Exit;

	// --- Attention Weights ---
	// Query
	if FWQ64 = nil then
		FWQ64 := FAttention.QueryWeights.ToDoubleMatrix
	else
		FAttention.QueryWeights.ToDoubleMatrixInPlace(FWQ64);

	// Key
	if FWK64 = nil then
		FWK64 := FAttention.KeyWeights.ToDoubleMatrix
	else
		FAttention.KeyWeights.ToDoubleMatrixInPlace(FWK64);

	// Value
	if FWV64 = nil then
		FWV64 := FAttention.ValueWeights.ToDoubleMatrix
	else
		FAttention.ValueWeights.ToDoubleMatrixInPlace(FWV64);

	// Output
	if FWO64 = nil then
		FWO64 := FAttention.OutputWeights.ToDoubleMatrix
	else
		FAttention.OutputWeights.ToDoubleMatrixInPlace(FWO64);

	// --- FeedForward Weights ---
	// Ensure FeedForward cached double weights exist (shared identity)
	FFeedForward.GetCachedWeights1;
	FFeedForward.GetCachedWeights2;

	FWeights64Dirty := False;
end;

procedure TPascalGPTTransformerBlock.SyncFP16FromMaster;
begin
	FAttention.SyncFP16FromMaster;
	FFeedForward.SyncFP16FromMaster;
end;

function TPascalGPTTransformerBlock.GetTrainableTensors: TArray<TTrainableTensor>;

// ---  Helper to safely add if both weight and grad exist ---
	procedure AddIfTrainable(const Name: string; Weight, Grad: TDoubleMatrix);
	var
		Tensor: TTrainableTensor;
	begin
		if Assigned(Weight) and Assigned(Grad) then
		begin
			// CRITICAL: Initialize ALL fields including GPU fields
			FillChar(Tensor, SizeOf(Tensor), 0);
			Tensor.Name := Name;
			Tensor.Weight := Weight;
			Tensor.Grad := Grad;
			Tensor.d_Weight := 0;
			Tensor.d_Grad := 0;
			Tensor.WeightSize := 0;
			Tensor.IsOnGPU := False;
			Tensor.GradIsOnGPU := False;
			Result := Result + [Tensor];
		end;
	end;

begin
	Result := [];

	// === Self-Attention ===
	// CRITICAL: Use attention layer's cached weights getters to ensure
	// GPU cache registers the SAME pointers used in forward pass
	AddIfTrainable('Attention.QueryWeights', FAttention.GetCachedQueryWeights, FAttention.QueryGradients);
	AddIfTrainable('Attention.KeyWeights', FAttention.GetCachedKeyWeights, FAttention.KeyGradients);
	AddIfTrainable('Attention.ValueWeights', FAttention.GetCachedValueWeights, FAttention.ValueGradients);
	AddIfTrainable('Attention.OutputWeights', FAttention.GetCachedOutputWeights, FAttention.OutputGradients);

	// === FeedForward ===
	AddIfTrainable('FeedForward.Weights1', FFeedForward.GetCachedWeights1, FFeedForward.Gradients1);
	AddIfTrainable('FeedForward.Weights2', FFeedForward.GetCachedWeights2, FFeedForward.Gradients2);
	if FTransformerConfig.UseBias then
	begin
		AddIfTrainable('FeedForward.Bias1', FFeedForward.Bias1, FFeedForward.GradBias1);
		AddIfTrainable('FeedForward.Bias2', FFeedForward.Bias2, FFeedForward.GradBias2);
	end;

	// === LayerNorms ===
	AddIfTrainable('LayerNorm1.Gamma', FLayerNorm1.Gamma, FLayerNorm1.GammaGrad);
	AddIfTrainable('LayerNorm1.Beta', FLayerNorm1.Beta, FLayerNorm1.BetaGrad);
	AddIfTrainable('LayerNorm2.Gamma', FLayerNorm2.Gamma, FLayerNorm2.GammaGrad);
	AddIfTrainable('LayerNorm2.Beta', FLayerNorm2.Beta, FLayerNorm2.BetaGrad);
end;

{ ===============================================================================
	Utility Functions
	=============================================================================== }
function ComputeLayerNormStats(const Input: TDoubleMatrix): TPair<Double, Double>;
var
	MeanVec, Diff, Squared, VarVec: TDoubleMatrix;
	MeanValue, VarValue: Double;
begin
	MeanVec := Input.Mean(false);
	try
		// Subtract mean per element: (X - mean)
		Diff := Input.Sub(MeanVec);
		try
			// (X - mean)^2
			Squared := Diff.ElementWiseMult(Diff);
			try
				//
				VarVec := Squared.Mean(false);
				try
					MeanValue := MeanVec.Vec[0];
					VarValue := VarVec.Vec[0];
					Result := TPair<Double, Double>.Create(MeanValue, VarValue);
				finally
					VarVec.Free;
				end;
			finally
				Squared.Free;
			end;
		finally
			Diff.Free;
		end;
	finally
		MeanVec.Free;
	end;
end;

function ApplyResidualConnection(const Input, Transform: TDoubleMatrix): TDoubleMatrix;
var
	i, j: Integer;
begin
	if (Input.Width <> Transform.Width) or (Input.Height <> Transform.Height) then
		raise EArgumentException.Create('Input and transform dimensions must match for residual connection');
	Result := Input.Clone;
	Result.AddInplace(Transform);
end;

end.
