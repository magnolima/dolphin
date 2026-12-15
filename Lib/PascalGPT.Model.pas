{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal. 😊

	Modeler unit for PascalGPT

	# PascalGPT.Model  v0.11.3  API: 2025-11-14

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(rows, cols). Source:	https://github.com/mikerabat/mrmath/wiki
	=============================================================================== }
{$R-}
unit PascalGPT.Model;

interface

uses
	System.SysUtils,
	System.StrUtils,
	System.Classes,
	System.TypInfo,
	System.Generics.Collections,
	System.IOUtils, System.Diagnostics,
	Matrix,
	Math,
	System.JSON,
	PascalGPT.Helpers,
	PascalGPT.Types,
	PascalGPT.Vocabulary,
	PascalGPT.TransformerBlock,
	PascalGPT.Embeddings,
	PascalGPT.FeedForward,
	PascalGPT.Attention.Training,
	PascalGPT.Linear,
	PascalGPT.FP16Matrix,
	PascalGPT.CUDA.Math,
	PascalGPT.CUDA,
	PascalGPT.IO.SafeTensors, // Added
	PascalGPT.Optimizer
	{$IFDEF DEBUGLOG}
	, Winapi.Windows
	, Winapi.PsAPI
	{$ENDIF}
	;

type
	PDoubleArray = ^TDoubleArray;
	TDoubleArray = array [0 .. 0] of Double;
	PSingleArray = ^TSingleArray;
	TSingleArray = array [0 .. 0] of Single;

	// Gradient statistics for tracking gradient distribution by parameter type
	PGradientStats = ^TGradientStats;
	TGradientStats = record
		Name: string;
		Count: Integer;
		TotalNorm: Double;
		MaxNorm: Double;
		MinNorm: Double;
	end;

	TGradientStatEntry = record
		Name: string;
		Count: Integer;
		AvgNorm: Double;
		MaxNorm: Double;
		MinNorm: Double;
		TotalNorm: Double;
	end;

type
	TPascalGPTModel = class
	private
		FTotalParams: integer;
		FConfig: TTransformerConfig;
		FFullLogLevel: Boolean;
		FLastForwardWasGPU: Boolean;
		FBatchIsolationEnabled: Boolean;
		FAttention: TPascalGPTAttention;
		FFeedForward: TPascalGPTFeedForward;
		FLayerNorm1: TLayerNorm; // Before attention
		FLayerNorm2: TLayerNorm; // Before feed-forward
		FTransformerBlocks: TArray<TPascalGPTTransformerBlock>;
		FEmbeddingLayer: TPascalGPTEmbeddings;
		FFinalLayerNorm: TLayerNorm;
		FFinalLinearLayer: TLinearLayer;
		// Final head GPU caches
		Fd_FinalLN_Input: TDeviceMatrix;
		Fd_FinalLN_Mean: TDeviceMatrix;
		Fd_FinalLN_Rstd: TDeviceMatrix;
		FFinalGPUCacheValid: Boolean;
		FVocabSize: integer;
		FOptimizer: TAdamOptimizer;
		FTrainableTensors: TArray<TTrainableTensor>;
		FLastInputTokens: TArray<integer>;
		FLastInputBatch: TArray<TArray<integer>>;  // Batch tokens for backward
		FBatchSeqLengths: TArray<Integer>;         // Original sequence lengths
		FLogger: TStringList;
		FModelPath: string;
		procedure SetBatchIsolationOnBlocks(BlockSize: Integer);
		procedure ApplyBatchIsolation(const BatchTokenIds: TArray<TArray<Integer>>);
		procedure CollectTrainableTensors;
	public
		constructor Create(out ATransformerConfig: TTransformerConfig; const AEmbedConfig: TEmbeddingConfig;
			 const AVocabulary: TPascalGPTVocabulary; AEmbedding: TPascalGPTEmbeddings = nil);
		destructor Destroy; override;
		procedure AddToLog(const AMessage: string; Display: Boolean = true);
		function RunForwardPass(Input: TDoubleMatrix): TDoubleMatrix;
		function ForwardWithTokens(TokenIds: TArray<integer>): TDoubleMatrix;
		procedure Backward(Grad: TDoubleMatrix);
		procedure BackwardBatch(Grad: TDoubleMatrix);
		// Sentence Embeddings: Backward pass that skips final linear layer (mirrors ForwardBatchForEmbeddings)
		procedure BackwardBatchForEmbeddings(Grad: TDoubleMatrix);
		procedure BackwardBatchGPU(Grad: TDoubleMatrix);
		procedure BackwardBatchGPUDevice(var d_Grad: TDeviceMatrix);
		procedure UpdateWeights;
		procedure ZeroGradients;
		procedure ShowStatistics;
		//
		function SaveSafetensors(const FileName: string; ADtype: TDType = TDType.dtF32): String;
		procedure LoadSafetensors(const FileName: string);
		// S9 resume checkpoint: every trainable tensor (the FP64 masters) as float32, in
		// CollectTrainableTensors order, behind a JSON header (resume position, run identity).
		// Written to FileName.tmp and renamed, so a crash mid-save keeps the previous checkpoint.
		procedure SaveCheckpoint(const FileName, MetaJSON: string);
		function LoadCheckpoint(const FileName: string): Boolean;
		class function ReadCheckpointMeta(const FileName: string; out MetaJSON: string): Boolean;
		function ForwardBatch(const BatchTokenIds: TArray < TArray < integer >> ): TDoubleMatrix;
		// New methods for training support
		function ForwardBatchForTraining(const BatchTokenIds: TArray<TArray<integer>>): TDoubleMatrix;
		function ForwardBatchForTrainingGPU(const BatchTokenIds: TArray<TArray<integer>>): TDoubleMatrix;
		// Sentence Embeddings: Forward pass that stops at LayerNorm (skips final linear)
		function ForwardBatchForEmbeddings(const BatchTokenIds: TArray<TArray<integer>>): TDoubleMatrix;
		function ForwardBatchForEmbeddingsGPU(const BatchTokenIds: TArray<TArray<integer>>): TDoubleMatrix;
		function ForwardBatchForTrainingGPUDevice(const BatchTokenIds: TArray<TArray<integer>>;
			 out d_Logits: TDeviceMatrix): Boolean;
		function GetGlobalGradL2Norm: Double;
		procedure ClipGradientsL2(MaxNorm: Double);
		procedure ScaleGradients(ScaleFactor: Double);
		// UseCUDA: float32 AdamW kernel (needed for GPU-resident weights); otherwise FP64 AdamW on the CPU.
		// Weight decay is always decoupled (AdamW) and skips 1-D tensors (biases, LayerNorm).
		procedure InitializeOptimizer(LearningRate, WeightDecay: Double; UseCUDA: Boolean);
		procedure SetLearningRate(LearningRate: Double);
		procedure SetWeightDecay(WeightDecay: Double);
		procedure SetDropoutRate(DropoutRate: Double);
		//
		procedure TempClearAllCaches;
		procedure ClearTrainingBatch; // Clear only batch training data (FLastInputBatch, FBatchSeqLengths)
		procedure SetBatchIsolationEnabled(Value: Boolean);
		procedure SetUseGPU(Value: Boolean);
		function GetTotalParameterCount: Int64;
		property TotalParams: Int64 read GetTotalParameterCount;
		//
		procedure DiagnoseGradientsByLayer;
		procedure LogGradientDistributionSummary(const Epoch: Integer; const StepInEpoch: Integer);
		function GetVocabulary: TPascalGPTVocabulary;

		// GPU-Resident Weights Management
		function CanFitWeightsInGPU(SafetyMargin: Single = 0.2): Boolean;
		procedure UploadWeightsToGPU;
		procedure DownloadWeightsFromGPU;
		procedure SyncDirtyWeightsFromGPU;
		procedure FreeGPUWeights;
		// F1: training updates the FP64 master copies; the FP16 matrices (exported, cached) are
		// only refreshed here. Call after training and before any export.
		procedure SyncFP16FromMaster;

		property ModelPath: string read FModelPath write FModelPath;
		property FullLog: Boolean read FFullLogLevel write FFullLogLevel;
		property TrainableTensors: TArray<TTrainableTensor> read FTrainableTensors;
		property Vocabulary: TPascalGPTVocabulary read GetVocabulary;
		property Config: TTransformerConfig read FConfig;
		// Read-only access to the layers, for diagnostics (parity probe layer dumps)
		property EmbeddingLayer: TPascalGPTEmbeddings read FEmbeddingLayer;
		property TransformerBlocks: TArray<TPascalGPTTransformerBlock> read FTransformerBlocks;
		property FinalLayerNorm: TLayerNorm read FFinalLayerNorm;
		property FinalLinearLayer: TLinearLayer read FFinalLinearLayer;
		property BatchIsolationEnabled: Boolean read FBatchIsolationEnabled;
	end;

implementation

{ TPascalGPTModel }

constructor TPascalGPTModel.Create(out ATransformerConfig: TTransformerConfig; const AEmbedConfig: TEmbeddingConfig;
	 const AVocabulary: TPascalGPTVocabulary; AEmbedding: TPascalGPTEmbeddings = nil);
var
	i: integer;
begin
	inherited Create;
	FTotalParams := 0;
	FFullLogLevel := False;
	FLastForwardWasGPU := False;
	FBatchIsolationEnabled := False;
	Fd_FinalLN_Input := TDeviceMatrix.Empty;
	Fd_FinalLN_Mean := TDeviceMatrix.Empty;
	Fd_FinalLN_Rstd := TDeviceMatrix.Empty;
	FFinalGPUCacheValid := False;
	FConfig := ATransformerConfig;
	FLogger := FConfig.Logger;
	// Create/set embedding layer with provided vocab (no local var needed)
	if AEmbedConfig.LoadFromCache then
	begin
		AddToLog('Loading from cache database...');
		if not assigned(AEmbedding) then
			 FEmbeddingLayer := TPascalGPTEmbeddings.Create(AEmbedConfig)
		else
			FEmbeddingLayer := AEmbedding;
		FVocabSize := FEmbeddingLayer.Vocabulary.Size;

		// CRITICAL: Sync transformer config with loaded embedding config BEFORE creating blocks
		// This prevents MaxSeqLength mismatch between embeddings and transformer
		// ATransformerConfig.EmbedDim := FEmbeddingLayer.Config.EmbedDim;
		// ATransformerConfig.MaxSeqLength := FEmbeddingLayer.Config.MaxSeqLength;
		FConfig := ATransformerConfig;
	end
	else
	begin
		FEmbeddingLayer := TPascalGPTEmbeddings.Create(AEmbedConfig, AVocabulary);
		FConfig := ATransformerConfig;
		if Assigned(AVocabulary) then
			FVocabSize := AVocabulary.Size;
	end;

	AddToLog('Embedding layer created.');
	AddToLog(Format('Initializing TPascalGPTModel with %d layers...', [ATransformerConfig.NumLayers]));

	// Create and initialize the specified number of TransformerBlocks
	SetLength(FTransformerBlocks, ATransformerConfig.NumLayers);
	AddToLog(Format('TransformerBlock initialized: %d params (%s architecture)', [ATransformerConfig.GetParameterCount,
		 IfThen(ATransformerConfig.UsePreNorm, 'Pre-Norm', 'Post-Norm')]));
	for i := 0 to ATransformerConfig.NumLayers - 1 do
	begin
		FTransformerBlocks[i] := TPascalGPTTransformerBlock.Create(ATransformerConfig);
	end;
	AddToLog(Format('%d TransformerBlock instances created.', [ATransformerConfig.NumLayers]));

	// Create final layer normalization
	FFinalLayerNorm := TLayerNorm.Create(FConfig.EmbedDim);
	AddToLog('Final layer normalization created.');

	// Create final linear layer (projects to vocabulary size)
	// if AEmbedConfig.LoadDictionary then... well
	FFinalLinearLayer := TLinearLayer.Create(FConfig.EmbedDim, FVocabSize, AEmbedConfig.Logger, FConfig.UseBias, wimXavier);
	AddToLog('Final linear layer created.');

	// Collect all trainable tensors after components are initialized
	CollectTrainableTensors;
end;

destructor TPascalGPTModel.Destroy;
var
	i: integer;
begin
	// CRITICAL: Free GPU buffers before freeing optimizer
	// This prevents memory leak of GPU-resident weight/gradient buffers
	FreeGPUWeights;
	if Fd_FinalLN_Input.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Input);
	if Fd_FinalLN_Mean.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Mean);
	if Fd_FinalLN_Rstd.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Rstd);

	// Free embedding layer
	FEmbeddingLayer.Free;

	// Free all transformer blocks
	for i := 0 to Length(FTransformerBlocks) - 1 do
		FTransformerBlocks[i].Free;

	// Free final layers
	FFinalLayerNorm.Free;
	FFinalLinearLayer.Free;

	// Free optimizer
	FOptimizer.Free;

	inherited;
end;

procedure TPascalGPTModel.CollectTrainableTensors;
var
	i: integer;
begin
	SetLength(FTrainableTensors, 0);

	// Collect from embeddings
	FTrainableTensors := FTrainableTensors + FEmbeddingLayer.GetTrainableTensors;

	// Collect from each transformer block
	for i := 0 to High(FTransformerBlocks) do
		FTrainableTensors := FTrainableTensors + FTransformerBlocks[i].GetTrainableTensors;

	// Collect from final layer norm
	FTrainableTensors := FTrainableTensors + FFinalLayerNorm.GetTrainableTensors;

	// Collect from final linear layer
	if Assigned(FFinalLinearLayer) then
		FTrainableTensors := FTrainableTensors + FFinalLinearLayer.GetTrainableTensors;
end;

function TPascalGPTModel.GetVocabulary: TPascalGPTVocabulary;
begin
	if Assigned(FEmbeddingLayer) then
		Result := FEmbeddingLayer.Vocabulary
	else
		Result := nil;
end;

procedure TPascalGPTModel.InitializeOptimizer(LearningRate, WeightDecay: Double; UseCUDA: Boolean);
begin
	FreeAndNil(FOptimizer); // a second trainer on the same model used to leak the first optimizer (and its GPU moments)
	// S17: this used to pick the float32 CUDA optimizer whenever CUDA existed, so CPU runs rounded the FP64
	// masters to float32 every step and moved every weight and gradient over PCIe twice per step.
	if UseCUDA and TCUDAContext.IsCUDAAvailable then
		FOptimizer := TAdamOptimizerCUDA.Create(LearningRate, 0.9, 0.999, EPSILON, WeightDecay)
	else
		FOptimizer := TAdamOptimizer.Create(LearningRate, 0.9, 0.999, EPSILON, WeightDecay);
end;

procedure TPascalGPTModel.SetWeightDecay(WeightDecay: Double);
begin
	if (WeightDecay < 0.0) then
		Exit; // Safety check

	if Assigned(FOptimizer) then
		FOptimizer.WeightDecay := WeightDecay;
end;

procedure TPascalGPTModel.SetDropoutRate(DropoutRate: Double);
var
	i: integer;
begin
	if (DropoutRate < 0.0) or (DropoutRate >= 1.0) then
		Exit; // Safety check

	FConfig.DropoutRate := DropoutRate;

	for i := 0 to High(FTransformerBlocks) do
		FTransformerBlocks[i].SetDropoutRate(DropoutRate);
end;

procedure TPascalGPTModel.SetLearningRate(LearningRate: Double);
begin
	if Assigned(FOptimizer) then
		FOptimizer.LearningRate := LearningRate;
end;

function TPascalGPTModel.RunForwardPass(Input: TDoubleMatrix): TDoubleMatrix;
var
	i: integer;
	TempIn, TempOut: TDoubleMatrix;
begin
	TempIn := Input.Clone;
	try
		for i := 0 to FConfig.NumLayers - 1 do
		begin
			TempOut := FTransformerBlocks[i].RunForwardPass(TempIn);
			FreeAndNil(TempIn);
			TempIn := TempOut;
		end;

		TempOut := FFinalLayerNorm.RunForwardPass(TempIn);
		FreeAndNil(TempIn);
		TempIn := TempOut;

		Result := FFinalLinearLayer.RunForwardPass(TempIn);
		FreeAndNil(TempIn);
	except
		TempIn.Free;
		raise;
	end;
end;

function TPascalGPTModel.ForwardBatch(const BatchTokenIds: TArray < TArray < integer >> ): TDoubleMatrix;
var
	Embeddings: TDoubleMatrix;
	Hidden, TempHidden: TDoubleMatrix;
	i: integer;
begin
	// Embedding with single batch (it's fast as we already have it)
	Embeddings := FEmbeddingLayer.ForwardBatch(BatchTokenIds);

	Hidden := Embeddings;
	for i := 0 to High(FTransformerBlocks) do
	begin
		TempHidden := FTransformerBlocks[i].RunForwardPass(Hidden);
		if Hidden <> Embeddings then
			Hidden.Free;
		Hidden := TempHidden;
	end;

	// Final layer norm
	TempHidden := FFinalLayerNorm.RunForwardPass(Hidden);
	if Hidden <> Embeddings then
		Hidden.Free;
	Hidden := TempHidden;

	// Final linear layer
	Result := FFinalLinearLayer.RunForwardPass(Hidden);

	// Cleanup
	Hidden.Free;
	Embeddings.Free;
end;

function TPascalGPTModel.ForwardBatchForTraining(const BatchTokenIds: TArray<TArray<integer>>): TDoubleMatrix;
var
	i: Integer;
begin
	ApplyBatchIsolation(BatchTokenIds);
	// Store batch for backward pass
	SetLength(FLastInputBatch, Length(BatchTokenIds));
	SetLength(FBatchSeqLengths, Length(BatchTokenIds));
	for i := 0 to High(BatchTokenIds) do
	begin
		FLastInputBatch[i] := Copy(BatchTokenIds[i]);
		FBatchSeqLengths[i] := Length(BatchTokenIds[i]);
	end;
	// Use existing ForwardBatch implementation
	Result := ForwardBatch(BatchTokenIds);
end;

// Sentence Embeddings: Forward pass that stops at LayerNorm
function TPascalGPTModel.ForwardBatchForEmbeddings(const BatchTokenIds: TArray<TArray<integer>>): TDoubleMatrix;
var
	Embeddings: TDoubleMatrix;
	Hidden, TempHidden: TDoubleMatrix;
	i: integer;
begin
	ApplyBatchIsolation(BatchTokenIds);
	// Store batch for backward pass
	SetLength(FLastInputBatch, Length(BatchTokenIds));
	SetLength(FBatchSeqLengths, Length(BatchTokenIds));
	for i := 0 to High(BatchTokenIds) do
	begin
		FLastInputBatch[i] := Copy(BatchTokenIds[i]);
		FBatchSeqLengths[i] := Length(BatchTokenIds[i]);
	end;
	
	// Embedding with single batch
	Embeddings := FEmbeddingLayer.ForwardBatch(BatchTokenIds);
	
	Hidden := Embeddings;
	for i := 0 to High(FTransformerBlocks) do
	begin
		TempHidden := FTransformerBlocks[i].RunForwardPass(Hidden);
		if Hidden <> Embeddings then
			Hidden.Free;
		Hidden := TempHidden;
	end;
	
	// Final layer norm
	TempHidden := FFinalLayerNorm.RunForwardPass(Hidden);
	if Hidden <> Embeddings then
		Hidden.Free;
	Result := TempHidden; // Return hidden states after LayerNorm
	
	// Cleanup
	Embeddings.Free;
end;

function TPascalGPTModel.ForwardBatchForEmbeddingsGPU(const BatchTokenIds: TArray<TArray<integer>>): TDoubleMatrix;
var
	Embeddings: TDoubleMatrix;
	Hidden, TempHidden: TDoubleMatrix;
	d_Hidden, d_Next: TDeviceMatrix;
	i: Integer;
	{$IFDEF DEBUGLOG}
	PMC: PROCESS_MEMORY_COUNTERS;
	MemBefore, MemAfterEmbed, MemAfterBlock, MemAfterLN: NativeUInt;
	BlockDeltas: string;
	{$ENDIF}
begin
	d_Hidden := TDeviceMatrix.Empty;
	d_Next := TDeviceMatrix.Empty;
	FLastForwardWasGPU := False;

	{$IFDEF DEBUGLOG}
	FillChar(PMC, SizeOf(PMC), 0);
	PMC.cb := SizeOf(PMC);
	GetProcessMemoryInfo(GetCurrentProcess, @PMC, SizeOf(PMC));
	MemBefore := PMC.WorkingSetSize;
	BlockDeltas := '';
	{$ENDIF}

	ApplyBatchIsolation(BatchTokenIds);
	// Store batch for backward pass
	SetLength(FLastInputBatch, Length(BatchTokenIds));
	SetLength(FBatchSeqLengths, Length(BatchTokenIds));
	for i := 0 to High(BatchTokenIds) do
	begin
		FLastInputBatch[i] := Copy(BatchTokenIds[i]);
		FBatchSeqLengths[i] := Length(BatchTokenIds[i]);
	end;

	// Embedding with single batch
	Embeddings := FEmbeddingLayer.ForwardBatch(BatchTokenIds);

	// Upload embeddings once
	if not TCUDAMath.MatrixToDeviceMatrix(Embeddings, d_Hidden) then
	begin
		if FFullLogLevel then
			AddToLog('[GPU] ForwardBatchForEmbeddingsGPU: embedding upload failed, falling back to CPU.');
		Embeddings.Free;
		Result := ForwardBatchForEmbeddings(BatchTokenIds);
		Exit;
	end;
	Embeddings.Free;

	{$IFDEF DEBUGLOG}
	GetProcessMemoryInfo(GetCurrentProcess, @PMC, SizeOf(PMC));
	MemAfterEmbed := PMC.WorkingSetSize;
	{$ENDIF}

	// Transformer blocks on GPU (device-to-device)
	for i := 0 to High(FTransformerBlocks) do
	begin
		d_Next := TDeviceMatrix.Empty;
		if not FTransformerBlocks[i].ForwardGPUForTrainingDevice(d_Hidden, d_Next) then
		begin
			if FFullLogLevel then
				AddToLog(Format('[GPU] ForwardBatchForEmbeddingsGPU: block %d device forward failed, falling back to CPU.', [i]));
			if d_Hidden.IsValid then
				TCUDAMath.FreeDeviceMatrix(d_Hidden);
			if d_Next.IsValid then
				TCUDAMath.FreeDeviceMatrix(d_Next);
			for var b := 0 to High(FTransformerBlocks) do
				FTransformerBlocks[b].ClearCache;
			Result := ForwardBatchForEmbeddings(BatchTokenIds);
			Exit;
		end;

		if d_Hidden.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Hidden);
		d_Hidden := d_Next;

		{$IFDEF DEBUGLOG}
		GetProcessMemoryInfo(GetCurrentProcess, @PMC, SizeOf(PMC));
		MemAfterBlock := PMC.WorkingSetSize;
		BlockDeltas := BlockDeltas + Format(' b%d=+%.1f', [i, (Int64(MemAfterBlock) - Int64(MemAfterEmbed)) / 1048576.0]);
		MemAfterEmbed := MemAfterBlock; // reset baseline for next delta
		{$ENDIF}
	end;

	// Final layer norm on GPU (keeps activations on GPU, reducing transfer overhead)
	var d_LNOut, d_Mean, d_Rstd: TDeviceMatrix;
	d_LNOut := TDeviceMatrix.Empty;
	d_Mean := TDeviceMatrix.Empty;
	d_Rstd := TDeviceMatrix.Empty;

	var Epsilon: Single;
	Epsilon := 1e-5;
	FFinalLayerNorm.EnsureGPUParams;
	if not TCUDAMath.LayerNormForwardGPU(d_Hidden, FFinalLayerNorm.d_Gamma, FFinalLayerNorm.d_Beta, Epsilon,
		d_LNOut, d_Mean, d_Rstd) then
	begin
		if FFullLogLevel then
			AddToLog('[GPU] ForwardBatchForEmbeddingsGPU: LayerNorm GPU failed, falling back to CPU.');
		// Cleanup: LayerNormForwardGPU may have partially allocated d_LNOut/d_Mean/d_Rstd
		if d_Hidden.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Hidden);
		if d_LNOut.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_LNOut);
		if d_Mean.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Mean);
		if d_Rstd.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Rstd);
		Result := ForwardBatchForEmbeddings(BatchTokenIds);
		Exit;
	end;

	// Cache LN input and stats for backward pass
	// First, free any previously cached tensors
	if Fd_FinalLN_Input.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Input);
	if Fd_FinalLN_Mean.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Mean);
	if Fd_FinalLN_Rstd.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Rstd);

	Fd_FinalLN_Input := d_Hidden;
	Fd_FinalLN_Mean := d_Mean;
	Fd_FinalLN_Rstd := d_Rstd;
	d_Hidden := TDeviceMatrix.Empty;
	d_Mean := TDeviceMatrix.Empty;
	d_Rstd := TDeviceMatrix.Empty;
	FFinalGPUCacheValid := True;

	// Download final result (after pooling, this will be needed on CPU)
	Hidden := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_LNOut));
	TCUDAMath.FreeDeviceMatrix(d_LNOut);

	Result := Hidden; // Return hidden states after LayerNorm
	FLastForwardWasGPU := True;

	{$IFDEF DEBUGLOG}
	GetProcessMemoryInfo(GetCurrentProcess, @PMC, SizeOf(PMC));
	MemAfterLN := PMC.WorkingSetSize;
	AddToLog(Format('[DIAG-FWD] embed=+%.1f%s LN=+%.1f | total=+%.1f',
		[(Int64(MemAfterEmbed) - Int64(MemBefore)) / 1048576.0, // note: MemAfterEmbed was overwritten by last block
		 BlockDeltas,
		 (Int64(MemAfterLN) - Int64(MemAfterEmbed)) / 1048576.0, // MemAfterEmbed = last block baseline
		 (Int64(MemAfterLN) - Int64(MemBefore)) / 1048576.0]));
	{$ENDIF}
end;


function TPascalGPTModel.ForwardBatchForTrainingGPU(const BatchTokenIds: TArray<TArray<integer>>): TDoubleMatrix;
var
	Embeddings: TDoubleMatrix;
	Hidden, TempHidden: TDoubleMatrix;
	d_Hidden, d_Next: TDeviceMatrix;
	i: Integer;
begin
	d_Hidden := TDeviceMatrix.Empty;
	d_Next := TDeviceMatrix.Empty;
	FLastForwardWasGPU := False;

	ApplyBatchIsolation(BatchTokenIds);
	// Store batch for backward pass
	SetLength(FLastInputBatch, Length(BatchTokenIds));
	SetLength(FBatchSeqLengths, Length(BatchTokenIds));
	for i := 0 to High(BatchTokenIds) do
	begin
		FLastInputBatch[i] := Copy(BatchTokenIds[i]);
		FBatchSeqLengths[i] := Length(BatchTokenIds[i]);
	end;

	// Embedding with single batch
	Embeddings := FEmbeddingLayer.ForwardBatch(BatchTokenIds);

	// Upload embeddings once
	if not TCUDAMath.MatrixToDeviceMatrix(Embeddings, d_Hidden) then
	begin
		if FFullLogLevel then
			AddToLog('[GPU] ForwardBatchForTrainingGPU: embedding upload failed, falling back to CPU.');
		Embeddings.Free;
		Result := ForwardBatchForTraining(BatchTokenIds);
		Exit;
	end;
	Embeddings.Free;

	// Transformer blocks on GPU (device-to-device)
	for i := 0 to High(FTransformerBlocks) do
	begin
		d_Next := TDeviceMatrix.Empty;
		if not FTransformerBlocks[i].ForwardGPUForTrainingDevice(d_Hidden, d_Next) then
		begin
			if FFullLogLevel then
				AddToLog(Format('[GPU] ForwardBatchForTrainingGPU: block %d device forward failed, falling back to CPU.', [i]));
			if d_Hidden.IsValid then
				TCUDAMath.FreeDeviceMatrix(d_Hidden);
			if d_Next.IsValid then
				TCUDAMath.FreeDeviceMatrix(d_Next);
			// Clear any partial GPU caches before falling back
			for var b := 0 to High(FTransformerBlocks) do
				FTransformerBlocks[b].ClearCache;
			Result := ForwardBatchForTraining(BatchTokenIds);
			Exit;
		end;

		if d_Hidden.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Hidden);
		d_Hidden := d_Next;
	end;

	// Download once for CPU final LN + Linear
	Hidden := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_Hidden));
	TCUDAMath.FreeDeviceMatrix(d_Hidden);

	// Final layer norm
	TempHidden := FFinalLayerNorm.RunForwardPass(Hidden);
	Hidden.Free;
	Hidden := TempHidden;

	// Final linear layer
	Result := FFinalLinearLayer.RunForwardPass(Hidden);
	FLastForwardWasGPU := True;

	// Cleanup
	Hidden.Free;
end;

function TPascalGPTModel.ForwardBatchForTrainingGPUDevice(const BatchTokenIds: TArray<TArray<integer>>;
	 out d_Logits: TDeviceMatrix): Boolean;
var
	Embeddings: TDoubleMatrix;
	d_Hidden, d_Next, d_LNOut, d_Mean, d_Rstd: TDeviceMatrix;
	i: Integer;
	Epsilon: Single;
	procedure RaiseStage(const Stage: string; const E: Exception);
	begin
		raise Exception.CreateFmt('ForwardBatchForTrainingGPUDevice[%s]: %s', [Stage, E.Message]);
	end;
begin
	Result := False;
	d_Logits := TDeviceMatrix.Empty;
	d_Hidden := TDeviceMatrix.Empty;
	d_Next := TDeviceMatrix.Empty;
	d_LNOut := TDeviceMatrix.Empty;
	d_Mean := TDeviceMatrix.Empty;
	d_Rstd := TDeviceMatrix.Empty;
	FLastForwardWasGPU := False;
	FFinalGPUCacheValid := False;

	try
	if Fd_FinalLN_Input.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Input);
	if Fd_FinalLN_Mean.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Mean);
	if Fd_FinalLN_Rstd.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Rstd);
	Fd_FinalLN_Input := TDeviceMatrix.Empty;
	Fd_FinalLN_Mean := TDeviceMatrix.Empty;
	Fd_FinalLN_Rstd := TDeviceMatrix.Empty;

	ApplyBatchIsolation(BatchTokenIds);
	// Store batch for backward pass
	SetLength(FLastInputBatch, Length(BatchTokenIds));
	SetLength(FBatchSeqLengths, Length(BatchTokenIds));
	for i := 0 to High(BatchTokenIds) do
	begin
		FLastInputBatch[i] := Copy(BatchTokenIds[i]);
		FBatchSeqLengths[i] := Length(BatchTokenIds[i]);
	end;

	Embeddings := FEmbeddingLayer.ForwardBatch(BatchTokenIds);
	try
		try
			if not TCUDAMath.MatrixToDeviceMatrix(Embeddings, d_Hidden) then
			begin
				if FFullLogLevel then
					AddToLog('[GPU] ForwardBatchForTrainingGPUDevice: embedding upload failed.');
				Exit;
			end;
		except
			on E: Exception do
				RaiseStage('embedding upload', E);
		end;
	finally
		Embeddings.Free;
	end;

	// Transformer blocks on GPU (device-to-device)
	for i := 0 to High(FTransformerBlocks) do
	begin
		d_Next := TDeviceMatrix.Empty;
		try
			if not FTransformerBlocks[i].ForwardGPUForTrainingDevice(d_Hidden, d_Next) then
			begin
				if FFullLogLevel then
					AddToLog(Format('[GPU] ForwardBatchForTrainingGPUDevice: block %d device forward failed.', [i]));
				if d_Hidden.IsValid then
					TCUDAMath.FreeDeviceMatrix(d_Hidden);
				if d_Next.IsValid then
					TCUDAMath.FreeDeviceMatrix(d_Next);
				for var b := 0 to High(FTransformerBlocks) do
					FTransformerBlocks[b].ClearCache;
				Exit;
			end;
		except
			on E: Exception do
			begin
				if d_Hidden.IsValid then
					TCUDAMath.FreeDeviceMatrix(d_Hidden);
				if d_Next.IsValid then
					TCUDAMath.FreeDeviceMatrix(d_Next);
				for var b := 0 to High(FTransformerBlocks) do
					FTransformerBlocks[b].ClearCache;
				RaiseStage(Format('block %d forward', [i]), E);
			end;
		end;

		if d_Hidden.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Hidden);
		d_Hidden := d_Next;
	end;

	// Final layer norm on GPU
	Epsilon := 1e-5;
	FFinalLayerNorm.EnsureGPUParams;
	try
		if not TCUDAMath.LayerNormForwardGPU(d_Hidden, FFinalLayerNorm.d_Gamma, FFinalLayerNorm.d_Beta, Epsilon,
			d_LNOut, d_Mean, d_Rstd) then
		begin
			if d_Hidden.IsValid then
				TCUDAMath.FreeDeviceMatrix(d_Hidden);
			Exit;
		end;
	except
		on E: Exception do
		begin
			if d_Hidden.IsValid then
				TCUDAMath.FreeDeviceMatrix(d_Hidden);
			RaiseStage('final layernorm', E);
		end;
	end;

	// Cache LN input and stats for backward
	Fd_FinalLN_Input := d_Hidden;
	Fd_FinalLN_Mean := d_Mean;
	Fd_FinalLN_Rstd := d_Rstd;
	d_Hidden := TDeviceMatrix.Empty;
	d_Mean := TDeviceMatrix.Empty;
	d_Rstd := TDeviceMatrix.Empty;
	FFinalGPUCacheValid := True;

	// Final linear layer on GPU (d_LNOut -> d_Logits)
	try
		if not FFinalLinearLayer.ForwardGPUDevice(d_LNOut, d_Logits) then
			Exit;
	except
		on E: Exception do
			RaiseStage('final linear', E);
	end;

	FLastForwardWasGPU := True;
	Result := True;
finally
	if not Result then
	begin
		if d_Logits.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Logits);
		d_Logits := TDeviceMatrix.Empty;
		if d_LNOut.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_LNOut);
		if d_Hidden.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Hidden);
		if d_Mean.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Mean);
		if d_Rstd.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Rstd);
		FFinalGPUCacheValid := False;
	end;
	end;
end;

// Sentence Embeddings backward: skips FFinalLinearLayer since ForwardBatchForEmbeddings also skips it.
// Supports both CPU and GPU paths depending on which forward was used.
procedure TPascalGPTModel.BackwardBatchForEmbeddings(Grad: TDoubleMatrix);
var
	i, j, Offset, SeqLen, MaxLength, BatchSize: Integer;
	TempGrad, NextGrad, SeqGrad: TDoubleMatrix;
	d_Grad, d_NextGrad: TDeviceMatrix;
	{$IFDEF DEBUGLOG}
	PMC: PROCESS_MEMORY_COUNTERS;
	MemBefore, MemCur, MemPrev: NativeUInt;
	BlockDeltas: string;
	{$ENDIF}
begin
	TempGrad := nil;
	NextGrad := nil;
	d_Grad := TDeviceMatrix.Empty;
	d_NextGrad := TDeviceMatrix.Empty;

	{$IFDEF DEBUGLOG}
	FillChar(PMC, SizeOf(PMC), 0);
	PMC.cb := SizeOf(PMC);
	GetProcessMemoryInfo(GetCurrentProcess, @PMC, SizeOf(PMC));
	MemBefore := PMC.WorkingSetSize;
	MemPrev := MemBefore;
	BlockDeltas := '';
	{$ENDIF}

	try
		// 1. Final LayerNorm Backward (no final linear layer in sentence embeddings forward)
		if FLastForwardWasGPU and FFinalGPUCacheValid then
		begin
			// GPU path: upload grad, run LN backward on GPU, keep result on GPU
			var d_GradLNOut: TDeviceMatrix;
			var LNBackwardSuccess: Boolean;
			LNBackwardSuccess := False;
			d_GradLNOut := TDeviceMatrix.Empty;

			try
				if not TCUDAMath.MatrixToDeviceMatrix(Grad, d_GradLNOut) then
					raise EInvalidOpException.Create('BackwardBatchForEmbeddings: failed to upload grad to GPU for LN backward');

				// Run LayerNorm backward on GPU
				if not FFinalLayerNorm.BackwardGPU(Fd_FinalLN_Input, d_GradLNOut, Fd_FinalLN_Mean, Fd_FinalLN_Rstd, d_Grad) then
					raise EInvalidOpException.Create('BackwardBatchForEmbeddings: LayerNorm GPU backward failed');

				LNBackwardSuccess := True;
			finally
				// Always clean up, even on exception
				if d_GradLNOut.IsValid then
					TCUDAMath.FreeDeviceMatrix(d_GradLNOut);

				// Free cached final-LN tensors
				if Fd_FinalLN_Input.IsValid then
					TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Input);
				if Fd_FinalLN_Mean.IsValid then
					TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Mean);
				if Fd_FinalLN_Rstd.IsValid then
					TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Rstd);
				Fd_FinalLN_Input := TDeviceMatrix.Empty;
				Fd_FinalLN_Mean := TDeviceMatrix.Empty;
				Fd_FinalLN_Rstd := TDeviceMatrix.Empty;
				FFinalGPUCacheValid := False;
			end;

			if not LNBackwardSuccess then
				raise EInvalidOpException.Create('BackwardBatchForEmbeddings: LayerNorm GPU backward failed');
			// Note: d_Grad now contains gradients ready for transformer blocks backward, all on GPU
		end
		else
		begin
			// CPU path or GPU cache invalid
			FFinalLayerNorm.Backward(Grad, NextGrad);
			TempGrad := NextGrad;
			NextGrad := nil;
		end;

		{$IFDEF DEBUGLOG}
		GetProcessMemoryInfo(GetCurrentProcess, @PMC, SizeOf(PMC));
		MemCur := PMC.WorkingSetSize;
		BlockDeltas := BlockDeltas + Format(' LN=+%.1f', [(Int64(MemCur) - Int64(MemPrev)) / 1048576.0]);
		MemPrev := MemCur;
		{$ENDIF}

		// 2. Transformer Blocks Backward (Reverse Order)
		if FLastForwardWasGPU then
		begin
			// GPU path: d_Grad is already on GPU (from LN backward above), or needs upload
			if not d_Grad.IsValid then
			begin
				if not TCUDAMath.MatrixToDeviceMatrix(TempGrad, d_Grad) then
					raise EInvalidOpException.Create('BackwardBatchForEmbeddings: failed to upload grad to GPU');
				FreeAndNil(TempGrad);
			end;

			for i := FConfig.NumLayers - 1 downto 0 do
			begin
				d_NextGrad := TDeviceMatrix.Empty;
				if not FTransformerBlocks[i].BackwardGPUDevice(d_Grad, d_NextGrad) then
					raise EInvalidOpException.CreateFmt('BackwardBatchForEmbeddings: Block %d BackwardGPUDevice failed', [i]);
				d_Grad := d_NextGrad;
				d_NextGrad := TDeviceMatrix.Empty;

				{$IFDEF DEBUGLOG}
				GetProcessMemoryInfo(GetCurrentProcess, @PMC, SizeOf(PMC));
				MemCur := PMC.WorkingSetSize;
				BlockDeltas := BlockDeltas + Format(' b%d=+%.1f', [i, (Int64(MemCur) - Int64(MemPrev)) / 1048576.0]);
				MemPrev := MemCur;
				{$ENDIF}
			end;

			// Download to CPU for embedding backward
			TempGrad := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_Grad));
			TCUDAMath.FreeDeviceMatrix(d_Grad);

			{$IFDEF DEBUGLOG}
			GetProcessMemoryInfo(GetCurrentProcess, @PMC, SizeOf(PMC));
			MemCur := PMC.WorkingSetSize;
			BlockDeltas := BlockDeltas + Format(' dl=+%.1f', [(Int64(MemCur) - Int64(MemPrev)) / 1048576.0]);
			MemPrev := MemCur;
			{$ENDIF}
		end
		else
		begin
			// CPU path
			for i := FConfig.NumLayers - 1 downto 0 do
			begin
				FTransformerBlocks[i].Backward(TempGrad, NextGrad);
				FreeAndNil(TempGrad);
				TempGrad := NextGrad;
				NextGrad := nil;

				{$IFDEF DEBUGLOG}
				GetProcessMemoryInfo(GetCurrentProcess, @PMC, SizeOf(PMC));
				MemCur := PMC.WorkingSetSize;
				BlockDeltas := BlockDeltas + Format(' b%d=+%.1f', [i, (Int64(MemCur) - Int64(MemPrev)) / 1048576.0]);
				MemPrev := MemCur;
				{$ENDIF}
			end;
		end;

		// 3. Embedding Backward for each sequence in batch
		if Assigned(FEmbeddingLayer) and (Length(FLastInputBatch) > 0) then
		begin
			BatchSize := Length(FLastInputBatch);

			MaxLength := 0;
			for i := 0 to BatchSize - 1 do
				if FBatchSeqLengths[i] > MaxLength then
					MaxLength := FBatchSeqLengths[i];

			for i := 0 to High(FLastInputBatch) do
			begin
				SeqLen := FBatchSeqLengths[i];
				Offset := i * MaxLength;
				if SeqLen > 0 then
				begin
					SeqGrad := TDoubleMatrix.Create(TempGrad.Width, SeqLen);
					try
						for j := 0 to SeqLen - 1 do
							SeqGrad.SetRow(j, TempGrad, Offset + j);
						FEmbeddingLayer.BackwardSequence(FLastInputBatch[i], SeqGrad);
					finally
						SeqGrad.Free;
					end;
				end;
			end;
		end;

		{$IFDEF DEBUGLOG}
		GetProcessMemoryInfo(GetCurrentProcess, @PMC, SizeOf(PMC));
		MemCur := PMC.WorkingSetSize;
		BlockDeltas := BlockDeltas + Format(' emb=+%.1f', [(Int64(MemCur) - Int64(MemPrev)) / 1048576.0]);
		AddToLog(Format('[DIAG-BWD]%s | total=+%.1f',
			[BlockDeltas, (Int64(MemCur) - Int64(MemBefore)) / 1048576.0]));
		{$ENDIF}

	finally
		if Assigned(TempGrad) then
			TempGrad.Free;
		if Assigned(NextGrad) then
			NextGrad.Free;
		if d_Grad.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Grad);
		if d_NextGrad.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_NextGrad);
		FLastForwardWasGPU := False;
	end;
end;

procedure TPascalGPTModel.BackwardBatch(Grad: TDoubleMatrix);
var
	i, j, Offset, SeqLen, MaxLength, BatchSize: Integer;
	TempGrad, NextGrad, SeqGrad: TDoubleMatrix;
	ExpectedHeight: Integer;
begin
	TempGrad := nil;
	NextGrad := nil;

	try
		// 1. Final Linear Layer Backward
		TempGrad := FFinalLinearLayer.Backward(Grad);

		// 2. Final LayerNorm Backward
		FFinalLayerNorm.Backward(TempGrad, NextGrad);
		FreeAndNil(TempGrad);
		TempGrad := NextGrad;
		NextGrad := nil;

		// 3. Transformer Blocks Backward (Reverse Order)
		for i := FConfig.NumLayers - 1 downto 0 do
		begin
			FTransformerBlocks[i].Backward(TempGrad, NextGrad);
			FreeAndNil(TempGrad);
			TempGrad := NextGrad;
			NextGrad := nil;
		end;

		// 4. Embedding Backward for each sequence in batch
		// ForwardBatch pads all sequences to MaxLength, so TempGrad has BatchSize * MaxLength columns.
		// We must use MaxLength-based offsets, not original sequence lengths.
		if Assigned(FEmbeddingLayer) and (Length(FLastInputBatch) > 0) then
		begin
			BatchSize := Length(FLastInputBatch);

			// Calculate MaxLength = max of all original sequence lengths (same logic as ForwardBatch)
			MaxLength := 0;
			for i := 0 to BatchSize - 1 do
				if FBatchSeqLengths[i] > MaxLength then
					MaxLength := FBatchSeqLengths[i];

			// DIAGNOSTIC: Check expected dimensions
			ExpectedHeight := BatchSize * MaxLength;

			// CRITICAL: Validate dimensions before proceeding
			{if TempGrad.Width <> FConfig.EmbedDim then
				Writeln(Format('[BackwardBatch] WARNING: TempGrad.Width=%d but EmbedDim=%d!',
					[TempGrad.Width, FConfig.EmbedDim]));
			if TempGrad.Height <> ExpectedHeight then
				Writeln(Format('[BackwardBatch] WARNING: TempGrad.Height=%d but expected %d!',
					[TempGrad.Height, ExpectedHeight]));}

			// Each sequence occupies MaxLength columns in the gradient matrix
			for i := 0 to High(FLastInputBatch) do
			begin
				SeqLen := FBatchSeqLengths[i];
				Offset := i * MaxLength;  // Offset based on padded structure
				if SeqLen > 0 then
				begin
					// Extract gradient slice for real tokens only [EmbedDim x SeqLen]
					// TempGrad has shape [EmbedDim(Width) x TotalSeqLen(Height)]
					// Sequence positions are in the Height dimension (rows), not columns
					SeqGrad := TDoubleMatrix.Create(TempGrad.Width, SeqLen);
					try
						for j := 0 to SeqLen - 1 do
							SeqGrad.SetRow(j, TempGrad, Offset + j);
						FEmbeddingLayer.BackwardSequence(FLastInputBatch[i], SeqGrad);
					finally
						SeqGrad.Free;
					end;
				end;
			end;
		end;

	finally
		if Assigned(TempGrad) then
			TempGrad.Free;
		if Assigned(NextGrad) then
			NextGrad.Free;
	end;
end;

procedure TPascalGPTModel.BackwardBatchGPU(Grad: TDoubleMatrix);
var
	i, j, Offset, SeqLen, MaxLength, BatchSize: Integer;
	TempGrad, NextGrad, SeqGrad: TDoubleMatrix;
	d_Grad, d_NextGrad: TDeviceMatrix;
begin
	if not FLastForwardWasGPU then
	begin
		if FFullLogLevel then
			AddToLog('[GPU] BackwardBatchGPU: last forward used CPU, running CPU backward.');
		BackwardBatch(Grad);
		Exit;
	end;

	TempGrad := nil;
	NextGrad := nil;
	d_Grad := TDeviceMatrix.Empty;
	d_NextGrad := TDeviceMatrix.Empty;

	try
		// 1. Final Linear Layer Backward (CPU)
		TempGrad := FFinalLinearLayer.Backward(Grad);

		// 2. Final LayerNorm Backward (CPU)
		FFinalLayerNorm.Backward(TempGrad, NextGrad);
		FreeAndNil(TempGrad);
		TempGrad := NextGrad;
		NextGrad := nil;

		// Upload once to GPU
		if not TCUDAMath.MatrixToDeviceMatrix(TempGrad, d_Grad) then
		begin
			if FFullLogLevel then
				AddToLog('[GPU] BackwardBatchGPU: failed to upload upstream grad.');
			raise EInvalidOpException.Create('BackwardBatchGPU: failed to upload upstream grad');
		end;
		FreeAndNil(TempGrad);

		// 3. Transformer Blocks Backward (GPU device-to-device)
		for i := FConfig.NumLayers - 1 downto 0 do
		begin
			d_NextGrad := TDeviceMatrix.Empty;
			if not FTransformerBlocks[i].BackwardGPUDevice(d_Grad, d_NextGrad) then
			begin
				if FFullLogLevel then
					AddToLog(Format('[GPU] BackwardBatchGPU: block %d device backward failed.', [i]));
				raise EInvalidOpException.CreateFmt('BackwardBatchGPU: Block %d BackwardGPUDevice failed', [i]);
			end;
			d_Grad := d_NextGrad;
			d_NextGrad := TDeviceMatrix.Empty;
		end;

		// Download once for CPU embedding backward
		TempGrad := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_Grad));
		TCUDAMath.FreeDeviceMatrix(d_Grad);

		// 4. Embedding Backward for each sequence in batch (CPU)
		if Assigned(FEmbeddingLayer) and (Length(FLastInputBatch) > 0) then
		begin
			BatchSize := Length(FLastInputBatch);

			// Calculate MaxLength = max of all original sequence lengths
			MaxLength := 0;
			for i := 0 to BatchSize - 1 do
				if FBatchSeqLengths[i] > MaxLength then
					MaxLength := FBatchSeqLengths[i];

			for i := 0 to High(FLastInputBatch) do
			begin
				SeqLen := FBatchSeqLengths[i];
				Offset := i * MaxLength;
				if SeqLen > 0 then
				begin
					SeqGrad := TDoubleMatrix.Create(TempGrad.Width, SeqLen);
					try
						for j := 0 to SeqLen - 1 do
							SeqGrad.SetRow(j, TempGrad, Offset + j);
						FEmbeddingLayer.BackwardSequence(FLastInputBatch[i], SeqGrad);
					finally
						SeqGrad.Free;
					end;
				end;
			end;
		end;

	finally
		if Assigned(TempGrad) then
			TempGrad.Free;
		if Assigned(NextGrad) then
			NextGrad.Free;
		if d_Grad.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Grad);
		if d_NextGrad.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_NextGrad);
		FLastForwardWasGPU := False;
	end;
end;

procedure TPascalGPTModel.BackwardBatchGPUDevice(var d_Grad: TDeviceMatrix);
var
	i, j, Offset, SeqLen, MaxLength, BatchSize: Integer;
	TempGrad, SeqGrad: TDoubleMatrix;
	d_GradLNOut, d_GradHidden, d_NextGrad: TDeviceMatrix;
begin
	if not FFinalGPUCacheValid then
	begin
		if d_Grad.IsValid then
		begin
			TempGrad := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_Grad));
			TCUDAMath.FreeDeviceMatrix(d_Grad);
			d_Grad := TDeviceMatrix.Empty;
			try
				BackwardBatch(TempGrad);
			finally
				TempGrad.Free;
			end;
		end;
		Exit;
	end;

	TempGrad := nil;
	d_GradLNOut := TDeviceMatrix.Empty;
	d_GradHidden := TDeviceMatrix.Empty;
	d_NextGrad := TDeviceMatrix.Empty;

	try
		// Final Linear backward (GPU)
		if not FFinalLinearLayer.BackwardGPUDevice(d_Grad, d_GradLNOut) then
			raise EInvalidOpException.Create('BackwardBatchGPUDevice: final linear backward failed');
		d_Grad := TDeviceMatrix.Empty;

		// Final LayerNorm backward (GPU)
		if not FFinalLayerNorm.BackwardGPU(Fd_FinalLN_Input, d_GradLNOut, Fd_FinalLN_Mean, Fd_FinalLN_Rstd,
			d_GradHidden) then
			raise EInvalidOpException.Create('BackwardBatchGPUDevice: final layer norm backward failed');

		// Release final LN caches
		if Fd_FinalLN_Input.IsValid then
			TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Input);
		if Fd_FinalLN_Mean.IsValid then
			TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Mean);
		if Fd_FinalLN_Rstd.IsValid then
			TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Rstd);
		Fd_FinalLN_Input := TDeviceMatrix.Empty;
		Fd_FinalLN_Mean := TDeviceMatrix.Empty;
		Fd_FinalLN_Rstd := TDeviceMatrix.Empty;
		FFinalGPUCacheValid := False;

		// Transformer Blocks Backward (GPU device-to-device)
		for i := FConfig.NumLayers - 1 downto 0 do
		begin
			d_NextGrad := TDeviceMatrix.Empty;
			if not FTransformerBlocks[i].BackwardGPUDevice(d_GradHidden, d_NextGrad) then
				raise EInvalidOpException.CreateFmt('BackwardBatchGPUDevice: Block %d BackwardGPUDevice failed', [i]);
			d_GradHidden := d_NextGrad;
			d_NextGrad := TDeviceMatrix.Empty;
		end;

		// Download once for CPU embedding backward
		TempGrad := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_GradHidden));
		TCUDAMath.FreeDeviceMatrix(d_GradHidden);

		// Embedding Backward for each sequence in batch (CPU)
		if Assigned(FEmbeddingLayer) and (Length(FLastInputBatch) > 0) then
		begin
			BatchSize := Length(FLastInputBatch);

			// Calculate MaxLength = max of all original sequence lengths
			MaxLength := 0;
			for i := 0 to BatchSize - 1 do
				if FBatchSeqLengths[i] > MaxLength then
					MaxLength := FBatchSeqLengths[i];

			for i := 0 to High(FLastInputBatch) do
			begin
				SeqLen := FBatchSeqLengths[i];
				Offset := i * MaxLength;
				if SeqLen > 0 then
				begin
					SeqGrad := TDoubleMatrix.Create(TempGrad.Width, SeqLen);
					try
						for j := 0 to SeqLen - 1 do
							SeqGrad.SetRow(j, TempGrad, Offset + j);
						FEmbeddingLayer.BackwardSequence(FLastInputBatch[i], SeqGrad);
					finally
						SeqGrad.Free;
					end;
				end;
			end;
		end;

	finally
		if Assigned(TempGrad) then
			TempGrad.Free;
		if d_GradLNOut.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_GradLNOut);
		if d_GradHidden.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_GradHidden);
		if d_NextGrad.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_NextGrad);
		if FFinalGPUCacheValid then
		begin
			if Fd_FinalLN_Input.IsValid then
				TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Input);
			if Fd_FinalLN_Mean.IsValid then
				TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Mean);
			if Fd_FinalLN_Rstd.IsValid then
				TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Rstd);
			Fd_FinalLN_Input := TDeviceMatrix.Empty;
			Fd_FinalLN_Mean := TDeviceMatrix.Empty;
			Fd_FinalLN_Rstd := TDeviceMatrix.Empty;
			FFinalGPUCacheValid := False;
		end;
		FLastForwardWasGPU := False;
	end;
end;


function TPascalGPTModel.ForwardWithTokens(TokenIds: TArray<integer>): TDoubleMatrix;
var
	Embeddings: TDoubleMatrix;
begin
	FLastInputTokens := Copy(TokenIds);
	// Convert token IDs to embeddings.
	// F14: must go through ForwardBatch, which adds the absolute positional encoding the model is
	// trained with. RunForwardSequence is the bare lookup: validation and generation ran a
	// different network (no APE), so val loss was meaningless (4.5 .. 10.6 for the same model).
	Embeddings := FEmbeddingLayer.ForwardBatch(TArray<TArray<integer>>.Create(TokenIds));

	// Pass embeddings through the model
	Result := RunForwardPass(Embeddings);

	// Free embeddings matrix
	Embeddings.Free;
end;

procedure TPascalGPTModel.Backward(Grad: TDoubleMatrix);
var
	i: integer;
	TempGrad, NextGrad: TDoubleMatrix;
begin
	TempGrad := nil;
	NextGrad := nil;

	try
		// 1. Final Linear Layer Backward
		// Input Grad: [VocabSize x SeqLen] (e.g. 766 x 50)
		// Output TempGrad: [EmbedDim x SeqLen]
		TempGrad := FFinalLinearLayer.Backward(Grad);

		// 2. Final LayerNorm Backward
		FFinalLayerNorm.Backward(TempGrad, NextGrad);

		// SWAP LOGIC:
		FreeAndNil(TempGrad); // Free the input to LayerNorm (we are done with it)
		TempGrad := NextGrad; // TempGrad now holds the result
		NextGrad := nil; // Just disconnect this pointer, DO NOT Free the object!

		// 3. Transformer Blocks Backward (Reverse Order)
		for i := FConfig.NumLayers - 1 downto 0 do
		begin
			// Diagnostic: Trace gradient norm before block

			// This is a trusted boundary, uncomment for check/debug
			// Assert(Assigned(TempGrad), 'TempGrad is nil before block backward');
			// Check dimensions. Note: Ensure your matrix orientation (Width vs Height) matches EmbedDim
			// if (TempGrad.Width <> FConfig.EmbedDim) and (TempGrad.Height <> FConfig.EmbedDim) then
			// raise Exception.CreateFmt('Shape mismatch at layer %d. Got [%dx%d], expected one dim to be %d',
			// [i, TempGrad.Width, TempGrad.Height, FConfig.EmbedDim]);

			// Calculate gradients for this block
			// Input: TempGrad (from previous layer/future)
			// Output: NextGrad (to pass to next layer/past)
			FTransformerBlocks[i].Backward(TempGrad, NextGrad);

			// SWAP LOGIC:
			FreeAndNil(TempGrad); // Free the matrix we just consumed
			TempGrad := NextGrad; // Move the pointer to the new result
			NextGrad := nil; // Reset aux pointer, keeping object alive in TempGrad
		end;

		// 4. Embedding Backward
		if Assigned(FEmbeddingLayer) and (Length(FLastInputTokens) > 0) then
		begin
			FEmbeddingLayer.BackwardSequence(FLastInputTokens, TempGrad);
		end;

	finally
		// Cleanup whatever is left holding memory
		if Assigned(TempGrad) then
			TempGrad.Free;
		if Assigned(NextGrad) then
			NextGrad.Free;
	end;
end;

procedure TPascalGPTModel.UpdateWeights;
begin
	if Assigned(FOptimizer) then
	begin
		FOptimizer.Step(FTrainableTensors);
		// S13: in GPU-resident mode the AdamW kernel updates only the GPU copies. Embedding lookup,
		// LayerNorm, biases and every CPU-side op read the FP64 masters, so bring them up to date.
		SyncDirtyWeightsFromGPU;
		// NOTE: With GPU as source of truth, we skip FP16 sync during training.
		// Weights stay on GPU. Sync happens only at checkpoints or end of training.
		// LEGACY:
		// if Assigned(FFinalLinearLayer) then
		//     FFinalLinearLayer.SyncFromDoubleWeights;
	end;
end;

procedure TPascalGPTModel.ZeroGradients;
begin
	if Assigned(FOptimizer) then
		FOptimizer.ZeroGrad(FTrainableTensors);
end;

procedure TPascalGPTModel.ShowStatistics;
var
	i: integer;
begin
	// Show embedding layer statistics
	FEmbeddingLayer.ShowStatistics;

	// Show statistics for each transformer block
	// for i := 0 to FConfig.NumLayers - 1 do
	// FTransformerBlocks[i].ShowStatistics;

	// All blocks having the same parameters
	AddToLog('=== TransformerBlock Statistics ===');
	AddToLog('Transformer Layers: ' + FConfig.NumLayers.ToString);
	FTransformerBlocks[0].ShowStatistics;

	AddToLog('');
	FFinalLinearLayer.ShowStatistics;
end;

// ====== Safetensors data type exporting model =======

function BuildTensorInfoFromMatrix(const Name: string; AMatrix: TDoubleMatrix; // matriz de origem
	 Dtype: TDType; const Shape: TArray<integer>; // shape "externo" desejado (ex.: [Rows, Cols])
	 EnsureContiguousCopy: Boolean // true = faz cópia linearizada
	 ): TTensorInfo;
var
	CopyBuf: Pointer;
begin
	Result.Name := Name;
	Result.Dtype := Dtype;
	Result.Shape := Copy(Shape);
	CopyBuf := AMatrix.StartElement;
	Result.Data := CopyBuf;
	FillDataSize(Result);
end;

function ArrayToString(const Arr: TArray<integer>): string;
var
	i: integer;
begin
	Result := '[';
	for i := 0 to High(Arr) do
	begin
		if i > 0 then
			Result := Result + ', ';
		Result := Result + IntToStr(Arr[i]);
	end;
	Result := Result + ']';
end;

// handle endianness for cross-platform compatibility:
function IsLittleEndian: Boolean;
var
	TestValue: Word;
begin
	TestValue := $1234;
	Result := PByte(@TestValue)^ = $34;
end;

function SwapEndianDouble(const Value: Double): Double;
var
	Bytes: array [0 .. 7] of Byte absolute Result;
	Temp: Byte;
begin
	Result := Value;
	// Swap bytes
	Temp := Bytes[0];
	Bytes[0] := Bytes[7];
	Bytes[7] := Temp;
	Temp := Bytes[1];
	Bytes[1] := Bytes[6];
	Bytes[6] := Temp;
	Temp := Bytes[2];
	Bytes[2] := Bytes[5];
	Bytes[5] := Temp;
	Temp := Bytes[3];
	Bytes[3] := Bytes[4];
	Bytes[4] := Temp;
end;

function SwapEndianSingle(const Value: Single): Single;
var
	Bytes: array [0 .. 3] of Byte absolute Result;
	Temp: Byte;
begin
	Result := Value;
	// Swap bytes
	Temp := Bytes[0];
	Bytes[0] := Bytes[3];
	Bytes[3] := Temp;
	Temp := Bytes[1];
	Bytes[1] := Bytes[2];
	Bytes[2] := Temp;
end;

/// Pack a [Width×Height] Double tensor into a byte buffer as F64 or F32.
// - T.Data: pointer to contiguous doubles in X-fast order (x + y*Width)
// - T.Shape = [Height, Width] for 2D; [dim] for 1D (treated as [1, dim])
// - Returns a TBytes sized exactly to T.DataSize
function CastToDTypeBytes(const T: TTensorInfo; ADtype: TDType; SwapEndian: Boolean = False): TBytes;
var
	H, W, totalElements: integer;
	row, col, idx: integer;
	srcValue: Double;
	tempF64: array of Double;
	tempF32: array of Single;
	Matrix: TDoubleMatrix;
begin
	// Check if shape is 1D or 2D
	if (Length(T.Shape) <> 1) and (Length(T.Shape) <> 2) then
		raise Exception.Create('CastToDTypeBytes: expected 1D or 2D shape');

	// Handle 1D case by treating as [1, dim]
	if Length(T.Shape) = 1 then
	begin
		H := 1;
		W := T.Shape[0];
	end
	else
	begin
		// Safetensors convention: Shape = [Height, Width]
		H := T.Shape[0];
		W := T.Shape[1];
	end;

	totalElements := H * W;
	// if (totalElements <= 0) or (T.Data = nil) or (T.OwnerRef = nil) then
	if (totalElements <= 0) or (T.MatrixAddr = nil) then
		raise Exception.Create('CastToDTypeBytes: invalid tensor');

	// Get the original TDoubleMatrix reference to use Items property
	Matrix := TDoubleMatrix(T.MatrixAddr);

	case ADtype of
		dtF64:
			begin
				SetLength(tempF64, totalElements);
				idx := 0;

				// MrMath convention: Items[x, y] where x=column, y=row
				// We need row-major output for Safetensors
				for row := 0 to H - 1 do
					for col := 0 to W - 1 do
					begin
						srcValue := Matrix.Items[col, row]; // Note: [col, row] not [row, col]
						if SwapEndian then
							tempF64[idx] := SwapEndianDouble(srcValue)
						else
							tempF64[idx] := srcValue;
						Inc(idx);
					end;

				SetLength(Result, totalElements * SizeOf(Double));
				Move(tempF64[0], Result[0], totalElements * SizeOf(Double));
				SetLength(tempF64, 0);
			end;

		dtF32:
			begin
				SetLength(tempF32, totalElements);
				idx := 0;
				// Fast path: contiguous memory
				var
					srcPtr: PDouble;
				srcPtr := PDouble(T.Data);
				SetLength(tempF32, totalElements);
				// Convert Double -> Single
				try
					for var i := 0 to totalElements - 1 do
					begin
						srcValue := srcPtr^;
						if SwapEndian then
							tempF32[i] := SwapEndianSingle(Single(srcValue))
						else
							tempF32[i] := Single(srcValue);
						Inc(srcPtr);
					end;
				except
					// on e:exception do e.Message := t.Name +' = '+ Matrix.Width.ToString+','+matrix.Height.ToString;
					writeln('Erro! ' + T.Name + ' = ' + Matrix.Width.ToString + ',' + Matrix.Height.ToString);
				end;

				SetLength(Result, totalElements * SizeOf(Single));
				Move(tempF32[0], Result[0], totalElements * SizeOf(Single));
				SetLength(tempF32, 0);
			end;
	else
		raise Exception.Create('CastToDTypeBytes: unsupported dtype');
	end;
end;

// SafeTensors are saved with transpose for PyTorch compatibility
function TPascalGPTModel.SaveSafetensors(const FileName: string; ADtype: TDType = TDType.dtF32): String;
const
	ALIGNMENT = 8;
var
	AllTensors: TArray<TTensorInfo>;
	TempMatrices: TArray<TDoubleMatrix>;
	JSONRoot, TensorObj, Meta: TJSONObject;
	DataOffsets, ShapeArr: TJSONArray;
	HeaderJSON: string;
	HeaderBytes: TBytes;
	HeaderLen, CurrentOffset: Int64;
	Padding: integer;
	FS: TFileStream;
	i, j: integer;
	DataStartPos: Int64;
	Buf: TBytes;
	VocabSize: integer;
	Tensor: TTensorInfo;
	TempMat: TDoubleMatrix;

	function AlignTo(N: UInt64): UInt64; inline;
	begin
		Result := (N + ALIGNMENT - 1) and not(ALIGNMENT - 1);
	end;

	procedure WriteU64LE(Stream: TStream; V: UInt64);
	var
		L: array [0 .. 7] of Byte;
	begin
		L[0] := Byte(V and $FF);
		L[1] := Byte((V shr 8) and $FF);
		L[2] := Byte((V shr 16) and $FF);
		L[3] := Byte((V shr 24) and $FF);
		L[4] := Byte((V shr 32) and $FF);
		L[5] := Byte((V shr 40) and $FF);
		L[6] := Byte((V shr 48) and $FF);
		L[7] := Byte((V shr 56) and $FF);
		Stream.WriteBuffer(L, SizeOf(L));
	end;

	function FloatToStrUS(const V: Double): string;
	var
		FS: TFormatSettings;
	begin
		FS := TFormatSettings.Create('en-US');
		Result := FloatToStr(V, FS);
	end;

	function InferVocabSize: integer;
	var
		W, H: integer;
	begin
		Result := 0;
		if Assigned(FEmbeddingLayer) then
		begin
			W := FEmbeddingLayer.Weights.Width;
			H := FEmbeddingLayer.Weights.Height;
			if (W = FConfig.EmbedDim) then
				Exit(H)
			else if (H = FConfig.EmbedDim) then
				Exit(W);
		end;
		W := FFinalLinearLayer.Weights.Width;
		H := FFinalLinearLayer.Weights.Height;
		if (W = FConfig.EmbedDim) then
			Exit(H)
		else if (H = FConfig.EmbedDim) then
			Exit(W);
	end;

// Helper to track temporary matrix for cleanup
	function TrackTemp(Mat: TDoubleMatrix): TDoubleMatrix;
	begin
		TempMatrices := TempMatrices + [Mat];
		Result := Mat;
	end;

// Helper to convert FP16 to Double with optional transpose, tracking for cleanup
	function ConvertAndTrack(FP16Mat: TFP16Matrix; DoTranspose: Boolean): TDoubleMatrix;
	begin
		Result := FP16Mat.ToDoubleMatrix;
		if DoTranspose then
			Result.TransposeInPlace;
		TempMatrices := TempMatrices + [Result];
	end;

// Helper to clone and transpose TDoubleMatrix, tracking for cleanup
	function CloneTransposeAndTrack(Mat: TDoubleMatrix): TDoubleMatrix;
	begin
		Result := Mat.Clone;
		Result.TransposeInPlace;
		TempMatrices := TempMatrices + [Result];
	end;

begin
	SetLength(AllTensors, 0);
	SetLength(TempMatrices, 0);

	// F1: the matrices below are read from FP16 storage; bring it up to date with the trained FP64 masters
	SyncFP16FromMaster;

	try
		// Register embedding layer
		if Assigned(FEmbeddingLayer) then
			if Assigned(FEmbeddingLayer.MasterWeights) then
				RegisterMatrixTensor(AllTensors, 'model.embed_tokens.weight',
					CloneTransposeAndTrack(FEmbeddingLayer.MasterWeights), ADtype)
			else
				RegisterMatrixTensor(AllTensors, 'model.embed_tokens.weight', ConvertAndTrack(FEmbeddingLayer.Weights,
					 true), ADtype);

		// Transformer layers
		for i := 0 to High(FTransformerBlocks) do
			FTransformerBlocks[i].RegisterTensors(AllTensors, TempMatrices, i, ADtype, true);

		// Final layers
		RegisterBias1D(AllTensors, 'model.final_layer_norm.weight', CloneTransposeAndTrack(FFinalLayerNorm.Gamma), ADtype);
		RegisterBias1D(AllTensors, 'model.final_layer_norm.bias', CloneTransposeAndTrack(FFinalLayerNorm.Beta), ADtype);
		RegisterMatrixTensor(AllTensors, 'model.lm_head.weight', CloneTransposeAndTrack(FFinalLinearLayer.GetMasterWeights), ADtype);
		RegisterBias1D(AllTensors, 'model.lm_head.bias', TrackTemp(FFinalLinearLayer.Bias.Transpose), ADtype);

		// Build header JSON
		JSONRoot := TJSONObject.Create;
		try
			CurrentOffset := 0;
			for i := 0 to High(AllTensors) do
			begin
				Tensor := AllTensors[i];
				DataOffsets := TJSONArray.Create;
				DataOffsets.AddElement(TJSONNumber.Create(CurrentOffset));
				DataOffsets.AddElement(TJSONNumber.Create(CurrentOffset + Tensor.DataSize));

				ShapeArr := TJSONArray.Create;
				for j := Low(Tensor.Shape) to High(Tensor.Shape) do
					ShapeArr.AddElement(TJSONNumber.Create(Tensor.Shape[j]));

				TensorObj := TJSONObject.Create;
				try
					TensorObj.AddPair('dtype', TJSONString.Create(DTypeToToken(Tensor.Dtype)));
					TensorObj.AddPair('shape', ShapeArr);
					TensorObj.AddPair('data_offsets', DataOffsets);
					JSONRoot.AddPair(Tensor.Name, TensorObj);
				except
					TensorObj.Free;
					raise;
				end;
				Inc(CurrentOffset, Tensor.DataSize);
			end;

			Meta := TJSONObject.Create;
			try
				VocabSize := InferVocabSize;
				if VocabSize <= 0 then
					raise Exception.Create('Could not infer vocab_size from model layers');
				Meta.AddPair('format', TJSONString.Create('pt'));
				Meta.AddPair('num_layers', TJSONString.Create(IntToStr(FConfig.NumLayers)));
				Meta.AddPair('embed_dim', TJSONString.Create(IntToStr(FConfig.EmbedDim)));
				Meta.AddPair('hidden_dim', TJSONString.Create(IntToStr(FConfig.HiddenDim)));
				Meta.AddPair('vocab_size', TJSONString.Create(IntToStr(VocabSize)));
				Meta.AddPair('max_seq_length', TJSONString.Create(IntToStr(FConfig.MaxSeqLength)));
				Meta.AddPair('num_heads', TJSONString.Create(IntToStr(FConfig.NumHeads)));
				Meta.AddPair('use_causal_mask', TJSONString.Create(BoolToStr(FConfig.UseCausalMask, true)));
				Meta.AddPair('dropout_rate', TJSONString.Create(FloatToStrUS(FConfig.DropoutRate)));
				Meta.AddPair('dtype', TJSONString.Create(DTypeToToken(ADtype)));
				JSONRoot.AddPair('__metadata__', Meta);
			except
				Meta.Free;
				raise;
			end;

			HeaderJSON := JSONRoot.ToJSON;
		finally
			JSONRoot.Free;
		end;

		// Write file
		HeaderBytes := TEncoding.UTF8.GetBytes(HeaderJSON);
		HeaderLen := Length(HeaderBytes);

		Padding := (ALIGNMENT - (HeaderLen mod ALIGNMENT)) mod ALIGNMENT;
		if Padding > 0 then
		begin
			var
			OldLen := HeaderLen;
			SetLength(HeaderBytes, OldLen + Padding);
			for var k := OldLen to OldLen + Padding - 1 do
				HeaderBytes[k] := $20;
			HeaderLen := Length(HeaderBytes);
		end;

		if FileExists(FileName) then
		begin
			try
				DeleteFile(FileName);
			except
			end;
		end;

		FS := TFileStream.Create(FileName, fmCreate or fmShareDenyWrite);
		try
			WriteU64LE(FS, HeaderLen);
			if HeaderLen > 0 then
				FS.WriteBuffer(HeaderBytes[0], HeaderLen);

			DataStartPos := FS.Position;

			for i := 0 to High(AllTensors) do
			begin
				Tensor := AllTensors[i];
				if Tensor.MatrixAddr = nil then
					raise Exception.Create('Null tensor data: ' + Tensor.Name);

				Buf := CastToDTypeBytes(Tensor, ADtype);
				try
					if UInt64(Length(Buf)) <> UInt64(Tensor.DataSize) then
						raise Exception.Create('DataSize mismatch for ' + Tensor.Name);
					FS.WriteBuffer(Buf[0], Length(Buf));
				finally
					SetLength(Buf, 0);
				end;
			end;

			Result := FileName;
		finally
			FS.Free;
		end;
	finally
		// Cleanup all temporary matrices
		for TempMat in TempMatrices do
			TempMat.Free;
	end;
end;

function TPascalGPTModel.GetGlobalGradL2Norm: Double;
var
	SumSq: Double;
	Tensor: TTrainableTensor;
begin
	SumSq := 0.0;
	for Tensor in FTrainableTensors do
	begin
		if Assigned(Tensor.Grad) then
		begin
			// Sum of squares of all elements in the gradient matrix
			SumSq := SumSq + Tensor.Grad.SumOfSquares; // Helper for SumOfSquares method (sum of elem^2)
		end;

	end;
	if SumSq > 0 then
		Result := Sqrt(SumSq)
	else
		Result := 0.0;
end;

procedure TPascalGPTModel.ClipGradientsL2(MaxNorm: Double);
var
	Norm: Double;
	Scale: Double;
	Tensor: TTrainableTensor;
	Y, X: Integer;
	P: PDouble;
	TensorNorm: Double;
begin
	if MaxNorm <= 0 then
		Exit;

	Norm := GetGlobalGradL2Norm;
	if IsNan(Norm) or (Norm <= MaxNorm) then
		Exit;

	Scale := MaxNorm / Norm;

 {	// Log PRE-clip summary
	AddToLog(Format('[ClipGradients] PRE-clip norm=%.3f, target=%.3f, scale=%.4f', [Norm, MaxNorm, Scale]));
	for Tensor in FTrainableTensors do
	begin
		if Assigned(Tensor.Grad) then
		begin
			TensorNorm := Sqrt(Tensor.Grad.SumOfSquares);
			if TensorNorm > 5.0 then  // Only log tensors significantly above threshold
				AddToLog(Format('  [GradDebug] %-40s norm=%8.2f  (%.1f%% of total)',
					[Tensor.Name, TensorNorm, (TensorNorm / Norm) * 100.0]));
		end;
	end;
 }

	// Apply clipping via explicit pointer loop (bypasses MrMath ScaleInPlace)
	for Tensor in FTrainableTensors do
	begin
		if Assigned(Tensor.Grad) then
		begin
			for Y := 0 to Tensor.Grad.Height - 1 do
			begin
				P := Tensor.Grad.ScanRow(Y);
				for X := 0 to Tensor.Grad.Width - 1 do
				begin
					P^ := P^ * Scale;
					Inc(P);
				end;
			end;
		end;
	end;

	{// Log POST-clip verification
	var PostClipNorm := GetGlobalGradL2Norm;
	AddToLog(Format('[ClipGradients] POST-clip norm=%.3f (expected %.3f)', [PostClipNorm, MaxNorm]));
	}
end;

procedure TPascalGPTModel.ScaleGradients(ScaleFactor: Double);
var
	Tensor: TTrainableTensor;
	Y, X: Integer;
	P: PDouble;
begin
	if ScaleFactor = 1.0 then
		Exit; // No scaling needed

	for Tensor in FTrainableTensors do
	begin
		if Assigned(Tensor.Grad) then
		begin
			for Y := 0 to Tensor.Grad.Height - 1 do
			begin
				P := Tensor.Grad.ScanRow(Y);
				for X := 0 to Tensor.Grad.Width - 1 do
				begin
					P^ := P^ * ScaleFactor;
					Inc(P);
				end;
			end;
		end;
	end;
end;

procedure TPascalGPTModel.AddToLog(const AMessage: string; Display: Boolean = true);
begin
	if Display then
		writeln(AMessage);
	if Assigned(FLogger) then
		FLogger.Add(AMessage);
end;

procedure TPascalGPTModel.TempClearAllCaches;
var
	i: integer;
begin
	for i := 0 to High(FTransformerBlocks) do
		FTransformerBlocks[i].ClearCache;

	if Assigned(FFinalLayerNorm) then
		FFinalLayerNorm.ClearCache;
	if Assigned(FFinalLinearLayer) then
		FFinalLinearLayer.ClearCache;
	SetLength(FLastInputTokens, 0);

	// FLastInputBatch and FBatchSeqLengths accumulate during training and
	// must be cleared after each backward pass to prevent OOM errors.
	SetLength(FLastInputBatch, 0);
	SetLength(FBatchSeqLengths, 0);

	// Clear final-LN GPU caches (used by ForwardBatchForEmbeddingsGPU)
	if Fd_FinalLN_Input.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Input);
	if Fd_FinalLN_Mean.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Mean);
	if Fd_FinalLN_Rstd.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_FinalLN_Rstd);
	Fd_FinalLN_Input := TDeviceMatrix.Empty;
	Fd_FinalLN_Mean := TDeviceMatrix.Empty;
	Fd_FinalLN_Rstd := TDeviceMatrix.Empty;
	FFinalGPUCacheValid := False;
	if Assigned(FFinalLinearLayer) then
		FFinalLinearLayer.ClearCache;

	// CONSERVATIVE CLEANUP: Only free cached (unused) GPU buffers at epoch boundaries
	// Using Trim (via ClearMemoryPool) instead of ReleaseAllUnprotected because:
	// - Trim only frees buffers that have been explicitly returned to the pool
	// - This prevents CUDA errors from freeing buffers still in use
	// Protected allocations (optimizer moments, weights) remain untouched either way.
	TCUDAMath.ClearMemoryPool;
end;

procedure TPascalGPTModel.ClearTrainingBatch;
begin
	// Clear only the batch training data arrays that accumulate during training.
	// This is a lightweight alternative to TempClearAllCaches that does NOT
	// clear the GPU memory pool, preserving buffer reuse for efficiency.
	// Call this after each training step instead of TempClearAllCaches.
	SetLength(FLastInputBatch, 0);
	SetLength(FBatchSeqLengths, 0);
	if FBatchIsolationEnabled then
		SetBatchIsolationOnBlocks(0);
end;

procedure TPascalGPTModel.SetBatchIsolationOnBlocks(BlockSize: Integer);
var
	i: Integer;
begin
	for i := 0 to High(FTransformerBlocks) do
		FTransformerBlocks[i].SetBatchIsolation(BlockSize);
end;

procedure TPascalGPTModel.ApplyBatchIsolation(const BatchTokenIds: TArray<TArray<Integer>>);
var
	i, MaxLength: Integer;
begin
	if not FBatchIsolationEnabled then
	begin
		SetBatchIsolationOnBlocks(0);
		Exit;
	end;

	MaxLength := 0;
	for i := 0 to High(BatchTokenIds) do
		if Length(BatchTokenIds[i]) > MaxLength then
			MaxLength := Length(BatchTokenIds[i]);

	if MaxLength <= 0 then
		SetBatchIsolationOnBlocks(0)
	else
		SetBatchIsolationOnBlocks(MaxLength);
end;

procedure TPascalGPTModel.SetBatchIsolationEnabled(Value: Boolean);
begin
	FBatchIsolationEnabled := Value;
	if not FBatchIsolationEnabled then
		SetBatchIsolationOnBlocks(0);
end;

procedure TPascalGPTModel.SetUseGPU(Value: Boolean);
var
	i: Integer;
begin
	// Keep all blocks aligned with the effective training mode to avoid
	// mixed GPU-forward / CPU-backward cache states.
	for i := 0 to High(FTransformerBlocks) do
		FTransformerBlocks[i].UseGPU := Value;

	if not Value then
	begin
		FLastForwardWasGPU := False;
		TempClearAllCaches;
	end;
end;

function TPascalGPTModel.GetTotalParameterCount: Int64;
var
	Tensor: TTrainableTensor;
begin
	if FTotalParams = 0 then
	begin
		// Compute once and cache
		for Tensor in FTrainableTensors do
		begin
			if Assigned(Tensor.Weight) then
				FTotalParams := FTotalParams + Int64(Tensor.Weight.Width) * Int64(Tensor.Weight.Height);
		end;
	end;
	Result := FTotalParams;
end;

procedure TPascalGPTModel.DiagnoseGradientsByLayer;
var
	Tensor: TTrainableTensor;
	Norm: Double;
	LayerGrads: TDictionary<string, Double>;
	LayerName: string;
begin
	LayerGrads := TDictionary<string, Double>.Create;
	try
		writeln('=== Gradient Norms by Layer ===');

		for Tensor in FTrainableTensors do
		begin
			if Assigned(Tensor.Grad) then
			begin
				Norm := Tensor.Grad.ElementwiseNorm2;

				// Extract layer name (e.g., "Block0" from "Block0.Attention.QueryWeights")
				if Pos('.', Tensor.Name) > 0 then
					LayerName := Copy(Tensor.Name, 1, Pos('.', Tensor.Name) - 1)
				else
					LayerName := Tensor.Name;

				if not LayerGrads.ContainsKey(LayerName) then
					LayerGrads.Add(LayerName, 0);

				LayerGrads[LayerName] := LayerGrads[LayerName] + (Norm * Norm);
			end;
		end;

		for LayerName in LayerGrads.Keys do
			writeln(Format('  %s: %.6f', [LayerName, Sqrt(LayerGrads[LayerName])]));

	finally
		LayerGrads.Free;
	end;
	writeln('');
end;

procedure TPascalGPTModel.LogGradientDistributionSummary(const Epoch: Integer; const StepInEpoch: Integer);
var
	Tensor: TTrainableTensor;
	Norm, TotalNorm: Double;
	TypeNorms: TDictionary<string, TGradientStats>;
	Stats: TGradientStats;
	TypeName: string;
begin
	// Statistics structure to accumulate norms by parameter type
	TypeNorms := TDictionary<string, TGradientStats>.Create;
	try
		TotalNorm := 0.0;

		// First pass: collect all norms and compute total
		for Tensor in FTrainableTensors do
		begin
			if Assigned(Tensor.Grad) then
			begin
				Norm := Sqrt(Tensor.Grad.SumOfSquares);
				TotalNorm := TotalNorm + Norm;

				// Extract parameter type name
				if Pos('.', Tensor.Name) > 0 then
					TypeName := Copy(Tensor.Name, Pos('.', Tensor.Name) + 1, MaxInt)
				else
					TypeName := Tensor.Name;

				if not TypeNorms.TryGetValue(TypeName, Stats) then
				begin
					// Create new stats entry
					Stats.Name := TypeName;
					Stats.Count := 0;
					Stats.TotalNorm := 0.0;
					Stats.MaxNorm := 0.0;
					Stats.MinNorm := Norm;
					TypeNorms.Add(TypeName, Stats);
				end;

				// Update stats (need to get mutable reference)
				Stats := TypeNorms[TypeName];
				Stats.Count := Stats.Count + 1;
				Stats.TotalNorm := Stats.TotalNorm + Norm;
				if Norm > Stats.MaxNorm then
					Stats.MaxNorm := Norm;
				if Norm < Stats.MinNorm then
					Stats.MinNorm := Norm;
				TypeNorms[TypeName] := Stats;
			end;
		end;

		// Print summary header
		AddToLog(Format('=== Gradient Distribution Summary (Epoch %d, Step ~%d) ===', [Epoch, StepInEpoch]));

		if TotalNorm > 0 then
		begin
			// Print stats by parameter type, sorted by average norm descending
			AddToLog('Parameter Type           | Count |    Avg Norm | Max Norm | Min Norm | % of Total');
			AddToLog('-------------------------|-------|-------------|----------|----------|------------');

			// Build sorted array of entries
			var Entries: TArray<TGradientStatEntry>;
			SetLength(Entries, TypeNorms.Count);
			var i := 0;
			for var Pair in TypeNorms do
			begin
				Entries[i].Name := Pair.Value.Name;
				Entries[i].AvgNorm := Pair.Value.TotalNorm / Pair.Value.Count;
				Entries[i].Count := Pair.Value.Count;
				Entries[i].MaxNorm := Pair.Value.MaxNorm;
				Entries[i].MinNorm := Pair.Value.MinNorm;
				Entries[i].TotalNorm := Pair.Value.TotalNorm;
				Inc(i);
			end;

			// Sort by average norm descending
			for var j := 0 to High(Entries) - 1 do
				for var k := j + 1 to High(Entries) do
					if Entries[k].AvgNorm > Entries[j].AvgNorm then
					begin
						var Temp := Entries[j];
						Entries[j] := Entries[k];
						Entries[k] := Temp;
					end;

			// Print sorted entries
			for var Entry in Entries do
			begin
				AddToLog(Format('%-24s | %5d | %11.4f | %8.2f | %8.2f | %9.1f%%',
					[Entry.Name, Entry.Count, Entry.AvgNorm, Entry.MaxNorm, Entry.MinNorm,
					 (Entry.TotalNorm / TotalNorm) * 100.0]));
			end;

			// Calculate total tensor count
			var TotalTensorCount := 0;
			for var Entry in Entries do
				TotalTensorCount := TotalTensorCount + Entry.Count;

			AddToLog(Format('TOTAL (all %d tensors) |       |             |          |          |    100.0%%',
				[TotalTensorCount]));
		end
		else
			AddToLog('No gradients accumulated yet.');

		AddToLog('');
	finally
		TypeNorms.Free;
	end;
end;

{ ============================================================================
	GPU-Resident Weights Implementation
	============================================================================ }

function TPascalGPTModel.CanFitWeightsInGPU(SafetyMargin: Single): Boolean;
var
	TotalWeightSize, FreeVRAM, TotalVRAM, RequiredVRAM: SIZE_T;
	Tensor: TTrainableTensor;
begin
	if not TCUDAContext.IsCUDAAvailable then
		Exit(False);

	// Calculate total weight size (Float32 on GPU)
	TotalWeightSize := 0;
	for Tensor in FTrainableTensors do
	begin
		if Assigned(Tensor.Weight) then
			TotalWeightSize := TotalWeightSize + (SIZE_T(Tensor.Weight.Width) * SIZE_T(Tensor.Weight.Height) *
				 SizeOf(Single));
	end;

	// Account for optimizer moments (M, V) - 2× weight size
	RequiredVRAM := TotalWeightSize * 3; // Weights + M + V

	// Check available VRAM
	TCUDAContext.GetDeviceMemoryInfo(FreeVRAM, TotalVRAM);

	// Apply safety margin for activations/temp buffers
	Result := RequiredVRAM < SIZE_T(Trunc(FreeVRAM * (1.0 - SafetyMargin)));

	if not Result then
	begin
		AddToLog(Format('[GPU Weights] VRAM insufficient: Need %.2f GB, Have %.2f GB free (%.0f%% safety margin)',
			 [RequiredVRAM / (1024.0 * 1024.0 * 1024.0), FreeVRAM / (1024.0 * 1024.0 * 1024.0), SafetyMargin * 100.0]));
	end;
end;

procedure TPascalGPTModel.UploadWeightsToGPU;
var
	i: integer;
	h_Weight: TArray<Single>;
	TotalSize: SIZE_T;
begin
	if not TCUDAContext.IsCUDAAvailable then
	begin
		AddToLog('[GPU Weights] CUDA not available - skipping upload');
		Exit;
	end;

	for i := 0 to High(FTrainableTensors) do
	begin
		if not Assigned(FTrainableTensors[i].Weight) then
			Continue;

		// Skip if already on GPU
		if FTrainableTensors[i].IsOnGPU then
			Continue;

		TotalSize := SIZE_T(FTrainableTensors[i].Weight.Width) * SIZE_T(FTrainableTensors[i].Weight.Height);
		FTrainableTensors[i].WeightSize := TotalSize * SizeOf(Single);

		// Convert Double → Float
		TCUDAMath.ConvertDoubleToFloatFast(FTrainableTensors[i].Weight.SubMatrix, h_Weight);

		// Allocate persistent GPU buffer
		FTrainableTensors[i].d_Weight := TCUDAMath.MemoryPool.GetBuffer(FTrainableTensors[i].WeightSize);

		// CRITICAL: Mark as protected so weights survive aggressive cleanup (ReleaseAllUnprotected)
		// GPU-resident weights must persist across all training steps
		TCUDAMath.MemoryPool.ProtectBuffer(FTrainableTensors[i].d_Weight);

		// Upload to GPU
		TCUDAContext.CopyHostToDevice(FTrainableTensors[i].d_Weight, @h_Weight[0], FTrainableTensors[i].WeightSize);

		FTrainableTensors[i].IsOnGPU := true;

		// Register persistent weight in cache so MatMul can use it automatically
		TCUDAMath.RegisterWeight(FTrainableTensors[i].Weight, FTrainableTensors[i].d_Weight);
	end;

	AddToLog(Format('[GPU Weights] Upload complete - %d weights now protected on GPU', [Length(FTrainableTensors)]));
end;

procedure TPascalGPTModel.SyncFP16FromMaster;
var
	i: integer;
begin
	if Assigned(FEmbeddingLayer) then
		FEmbeddingLayer.SyncFP16FromMaster;
	for i := 0 to High(FTransformerBlocks) do
		FTransformerBlocks[i].SyncFP16FromMaster;
	if Assigned(FFinalLinearLayer) then
		FFinalLinearLayer.SyncFP16FromMaster;
end;

procedure TPascalGPTModel.DownloadWeightsFromGPU;
var
	i: integer;
	h_Weight: TArray<Single>;
	tempDouble: TArray<Double>;
	TotalSize: SIZE_T;
begin
	if not TCUDAContext.IsCUDAAvailable then
		Exit;

	AddToLog('[GPU Weights] Downloading weights from GPU...');

	for i := 0 to High(FTrainableTensors) do
	begin
		if not FTrainableTensors[i].IsOnGPU then
			Continue;

		if not Assigned(FTrainableTensors[i].Weight) then
			Continue;

		TotalSize := SIZE_T(FTrainableTensors[i].Weight.Width) * SIZE_T(FTrainableTensors[i].Weight.Height);

		// Download from GPU
		SetLength(h_Weight, TotalSize);
		TCUDAContext.CopyDeviceToHost(@h_Weight[0], FTrainableTensors[i].d_Weight, FTrainableTensors[i].WeightSize);

		// Convert Float → Double and update CPU copy
		TCUDAMath.ConvertFloatToDoubleFast(h_Weight, tempDouble);
		FTrainableTensors[i].Weight.AssignDyn(tempDouble, FTrainableTensors[i].Weight.Width,
			 FTrainableTensors[i].Weight.Height);
	end;

	AddToLog('[GPU Weights] Download complete - CPU weights updated');
end;

procedure TPascalGPTModel.SyncDirtyWeightsFromGPU;
var
	i: integer;
	h_Weight: TArray<Single>;
	tempDouble: TArray<Double>;
begin
	for i := 0 to High(FTrainableTensors) do
	begin
		if not (FTrainableTensors[i].IsCPUDirty and FTrainableTensors[i].IsOnGPU and
			 Assigned(FTrainableTensors[i].Weight)) then
			Continue;
		SetLength(h_Weight, SIZE_T(FTrainableTensors[i].Weight.Width) * SIZE_T(FTrainableTensors[i].Weight.Height));
		TCUDAContext.CopyDeviceToHost(@h_Weight[0], FTrainableTensors[i].d_Weight, FTrainableTensors[i].WeightSize);
		TCUDAMath.ConvertFloatToDoubleFast(h_Weight, tempDouble);
		FTrainableTensors[i].Weight.AssignDyn(tempDouble, FTrainableTensors[i].Weight.Width,
			 FTrainableTensors[i].Weight.Height);
		FTrainableTensors[i].IsCPUDirty := False;
	end;
end;

procedure TPascalGPTModel.FreeGPUWeights;
var
	i: integer;
begin
	if not TCUDAContext.IsCUDAAvailable then
		Exit;

	AddToLog('[GPU Weights] Unprotecting and releasing GPU weight buffers...');

	for i := 0 to High(FTrainableTensors) do
	begin
		// Remove weight registry entry first so stale pointers are never treated as persistent.
		if Assigned(FTrainableTensors[i].Weight) then
			TCUDAMath.UnregisterWeight(FTrainableTensors[i].Weight);

		if FTrainableTensors[i].IsOnGPU and (FTrainableTensors[i].d_Weight <> 0) then
		begin
			// Unprotect before releasing so cleanup can free the buffer
			TCUDAMath.MemoryPool.UnprotectBuffer(FTrainableTensors[i].d_Weight);
			TCUDAMath.MemoryPool.ReleaseBuffer(FTrainableTensors[i].d_Weight);
			FTrainableTensors[i].d_Weight := 0;
			FTrainableTensors[i].IsOnGPU := False;
		end;

		if FTrainableTensors[i].GradIsOnGPU and (FTrainableTensors[i].d_Grad <> 0) then
		begin
			TCUDAMath.MemoryPool.UnprotectBuffer(FTrainableTensors[i].d_Grad);
			TCUDAMath.MemoryPool.ReleaseBuffer(FTrainableTensors[i].d_Grad);
			FTrainableTensors[i].d_Grad := 0;
			FTrainableTensors[i].GradIsOnGPU := False;
		end;
	end;

	AddToLog('[GPU Weights] GPU buffers released');
end;

const
	CHECKPOINT_MAGIC: AnsiString = 'DOLPHCK1';

class function TPascalGPTModel.ReadCheckpointMeta(const FileName: string; out MetaJSON: string): Boolean;
var
	FS: TFileStream;
	Magic: AnsiString;
	Len: Integer;
	Bytes: TBytes;
begin
	Result := False;
	MetaJSON := '';
	if not FileExists(FileName) then
		Exit;
	FS := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
	try
		SetLength(Magic, Length(CHECKPOINT_MAGIC));
		if FS.Read(Magic[1], Length(Magic)) <> Length(Magic) then
			Exit;
		if Magic <> CHECKPOINT_MAGIC then
			Exit;
		if (FS.Read(Len, SizeOf(Len)) <> SizeOf(Len)) or (Len <= 0) or (Len > 1 shl 20) then
			Exit;
		SetLength(Bytes, Len);
		if FS.Read(Bytes[0], Len) <> Len then
			Exit;
		MetaJSON := TEncoding.UTF8.GetString(Bytes);
		Result := True;
	finally
		FS.Free;
	end;
end;

procedure TPascalGPTModel.SaveCheckpoint(const FileName, MetaJSON: string);
var
	FS: TFileStream;
	TmpName: string;
	Bytes: TBytes;
	Len, i, W, H: Integer;
	h_Single: TArray<Single>;
begin
	TmpName := FileName + '.tmp';
	FS := TFileStream.Create(TmpName, fmCreate);
	try
		FS.WriteBuffer(CHECKPOINT_MAGIC[1], Length(CHECKPOINT_MAGIC));
		Bytes := TEncoding.UTF8.GetBytes(MetaJSON);
		Len := Length(Bytes);
		FS.WriteBuffer(Len, SizeOf(Len));
		FS.WriteBuffer(Bytes[0], Len);
		Len := Length(FTrainableTensors);
		FS.WriteBuffer(Len, SizeOf(Len));
		for i := 0 to High(FTrainableTensors) do
		begin
			W := FTrainableTensors[i].Weight.Width;
			H := FTrainableTensors[i].Weight.Height;
			FS.WriteBuffer(W, SizeOf(W));
			FS.WriteBuffer(H, SizeOf(H));
			TCUDAMath.ConvertDoubleToFloatFast(FTrainableTensors[i].Weight.SubMatrix, h_Single);
			FS.WriteBuffer(h_Single[0], Length(h_Single) * SizeOf(Single));
		end;
	finally
		FS.Free;
	end;
	if FileExists(FileName) then
		TFile.Delete(FileName);
	TFile.Move(TmpName, FileName);
end;

function TPascalGPTModel.LoadCheckpoint(const FileName: string): Boolean;
var
	FS: TFileStream;
	Magic: AnsiString;
	Len, Count, i, W, H: Integer;
	h_Single: TArray<Single>;
	h_Double: TArray<Double>;
begin
	Result := False;
	FS := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
	try
		SetLength(Magic, Length(CHECKPOINT_MAGIC));
		FS.ReadBuffer(Magic[1], Length(Magic));
		if Magic <> CHECKPOINT_MAGIC then
			Exit;
		FS.ReadBuffer(Len, SizeOf(Len));
		FS.Seek(Int64(Len), soCurrent); // skip the JSON header
		FS.ReadBuffer(Count, SizeOf(Count));
		if Count <> Length(FTrainableTensors) then
		begin
			AddToLog(Format('* Checkpoint has %d tensors, model has %d', [Count, Length(FTrainableTensors)]));
			Exit;
		end;
		// Check every shape before touching any weight
		for i := 0 to Count - 1 do
		begin
			FS.ReadBuffer(W, SizeOf(W));
			FS.ReadBuffer(H, SizeOf(H));
			if (W <> FTrainableTensors[i].Weight.Width) or (H <> FTrainableTensors[i].Weight.Height) then
			begin
				AddToLog(Format('* Checkpoint tensor %d is %dx%d, model has %dx%d', [i, W, H,
					FTrainableTensors[i].Weight.Width, FTrainableTensors[i].Weight.Height]));
				Exit;
			end;
			FS.Seek(Int64(W) * H * SizeOf(Single), soCurrent);
		end;
		FS.Seek(Int64(Length(CHECKPOINT_MAGIC)) + SizeOf(Len) + Len + SizeOf(Count), soBeginning);
		for i := 0 to Count - 1 do
		begin
			FS.ReadBuffer(W, SizeOf(W));
			FS.ReadBuffer(H, SizeOf(H));
			SetLength(h_Single, Int64(W) * H);
			FS.ReadBuffer(h_Single[0], Length(h_Single) * SizeOf(Single));
			TCUDAMath.ConvertFloatToDoubleFast(h_Single, h_Double);
			FTrainableTensors[i].Weight.AssignDyn(h_Double, W, H);
		end;
	finally
		FS.Free;
	end;
	// The masters now hold the checkpoint; mirror them into the FP16 storage
	SyncFP16FromMaster;
	Result := True;
end;

procedure TPascalGPTModel.LoadSafetensors(const FileName: string);
var
	Loader: TSafeTensorLoader;
	EmbeddingLayerWeights: TFP16Matrix;
	FinalLinearLayerWeights: TFP16Matrix;

begin
	EmbeddingLayerWeights := FEmbeddingLayer.Weights;
	FinalLinearLayerWeights := FFinalLinearLayer.Weights;

	AddToLog('Loading weights from: ' + FileName);
	Loader := TSafeTensorLoader.Create(FileName);
	try
		Loader.OnTensorLoaded := procedure(const Name: string; const Info: TSafeTensorInfo; const Data: TBytes)
			var
				Parts: TArray<string>;
				LayerIdx: integer;
				Comp: string;
				Mat: TDoubleMatrix;
				MatFP16: TFP16Matrix;

				function GetLayerIdx: integer;
				begin
					Result := StrToIntDef(Parts[2], -1);
				end;

			// Helper to load FP16 weights (Embeddings, Linear Weights)
			// Supports loading F32 file -> FP16 memory
				procedure LoadFP16(Target: TFP16Matrix);
				var
					Temp: TFP16Matrix;
				begin
					if Target = nil then
						Exit;
					Temp := TSafeTensorLoader.CastBytesToFP16Matrix(Data, Info.Shape, Info.Dtype);
					try
						// Simply copy memory if dimensions match, or handle assignment
						// TFP16Matrix doesn't have Assign from another FP16Matrix easily?
						// It has CopyFrom or just raw memory move if sizes match.
						// Let's assume Move is safe if dimensions match.
						if (Temp.Width <> Target.Width) or (Temp.Height <> Target.Height) then
							raise Exception.CreateFmt('Shape mismatch for %s. File: %dx%d, Model: %dx%d',
								 [Name, Temp.Width, Temp.Height, Target.Width, Target.Height]);

						Move(Temp.GetDataPtr^, Target.GetDataPtr^, Target.Width * Target.Height * SizeOf(Word));
					finally
						Temp.Free;
					end;
				end;

			// Helper to load Double weights (Biases, LayerNorms)
				procedure LoadDouble(Target: TDoubleMatrix);
				var
					Temp: TDoubleMatrix;
				begin
					if Target = nil then
						Exit;
					Temp := TSafeTensorLoader.CastBytesToDoubleMatrix(Data, Info.Shape, Info.Dtype);
					try
						if (Temp.Width * Temp.Height) <> (Target.Width * Target.Height) then
							raise Exception.CreateFmt('Size mismatch for %s', [Name]);

						// Biases are 1D in file but 1xDim or Dimx1 in model.
						// CastBytesToDouble returns [W=Dim, H=1].
						// Target might be [W=Dim, H=1] or [W=1, H=Dim].
						// Just copy elements.
						Move(Temp.StartElement^, Target.StartElement^, Target.Width * Target.Height * SizeOf(Double));
					finally
						Temp.Free;
					end;
				end;

			begin
				Parts := Name.Split(['.']);
				if Length(Parts) < 2 then
					Exit;

				// 1. Embeddings
				if Name = 'model.embed_tokens.weight' then
				begin
					LoadFP16(EmbeddingLayerWeights);
					Exit;
				end;

				// 2. Final Norm / Head
				if Name = 'model.final_layer_norm.weight' then
				begin
					LoadDouble(FFinalLayerNorm.Gamma);
					Exit;
				end;
				if Name = 'model.final_layer_norm.bias' then
				begin
					LoadDouble(FFinalLayerNorm.Beta);
					Exit;
				end;
				if Name = 'model.lm_head.weight' then
				begin
					LoadFP16(FinalLinearLayerWeights);
					Exit;
				end;
				if Name = 'model.lm_head.bias' then
				begin
					LoadDouble(FFinalLinearLayer.Bias);
					Exit;
				end;

				// 3. Transformer Block Layers
				if (Length(Parts) > 3) and (Parts[1] = 'layers') then
				begin
					LayerIdx := GetLayerIdx;
					if (LayerIdx < 0) or (LayerIdx >= Length(FTransformerBlocks)) then
						Exit;

					Comp := Parts[3]; // self_attn, mlp, input_layernorm, post_attention_layernorm

					if Comp = 'self_attn' then
					begin
						if Length(Parts) < 6 then
							Exit;
						// Parts[4] = q_proj, k_proj, etc.
						// Parts[5] = weight/bias
						if Parts[5] = 'weight' then
						begin
							if Parts[4] = 'q_proj' then
								LoadFP16(FTransformerBlocks[LayerIdx].Attention.QueryWeights)
							else if Parts[4] = 'k_proj' then
								LoadFP16(FTransformerBlocks[LayerIdx].Attention.KeyWeights)
							else if Parts[4] = 'v_proj' then
								LoadFP16(FTransformerBlocks[LayerIdx].Attention.ValueWeights)
							else if Parts[4] = 'o_proj' then
								LoadFP16(FTransformerBlocks[LayerIdx].Attention.OutputWeights);
						end;
						// We ignore 'bias' for attention!
					end
					else if Comp = 'mlp' then
					begin
						if Length(Parts) < 6 then
							Exit; // mlp.w1.weight
						if Parts[5] = 'weight' then
						begin
							if Parts[4] = 'w1' then
								LoadFP16(FTransformerBlocks[LayerIdx].FeedForward.Weights1)
							else if Parts[4] = 'w2' then
								LoadFP16(FTransformerBlocks[LayerIdx].FeedForward.Weights2);
						end
						else if Parts[5] = 'bias' then
						begin
							if Parts[4] = 'w1' then
								LoadDouble(FTransformerBlocks[LayerIdx].FeedForward.Bias1)
							else if Parts[4] = 'w2' then
								LoadDouble(FTransformerBlocks[LayerIdx].FeedForward.Bias2);
						end;
					end
					else if Comp = 'input_layernorm' then
					begin
						if Parts[4] = 'weight' then
							LoadDouble(FTransformerBlocks[LayerIdx].LayerNorm1.Gamma)
						else if Parts[4] = 'bias' then
							LoadDouble(FTransformerBlocks[LayerIdx].LayerNorm1.Beta);
					end
					else if Comp = 'post_attention_layernorm' then
					begin
						if Parts[4] = 'weight' then
							LoadDouble(FTransformerBlocks[LayerIdx].LayerNorm2.Gamma)
						else if Parts[4] = 'bias' then
							LoadDouble(FTransformerBlocks[LayerIdx].LayerNorm2.Beta);
					end;
				end;

			end;

		Loader.Execute;
		AddToLog('Safetensors loaded successfully.');

		// Upload to GPU if configured
		if FConfig.IsCUDAAvailable then
		begin
			AddToLog('Uploading new weights to GPU...');
			UploadWeightsToGPU;
		end;

	finally
		Loader.Free;
	end;
end;

end.
