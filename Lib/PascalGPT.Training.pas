{ ===============================================================================
	Dolphin ?? PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.?

	Training unitfor PascalGPT

	# PascalGPT.Training v0.11.1  API: 2025-11-11

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(rows, cols). Source:	https://github.com/mikerabat/mrmath/wiki
	=============================================================================== }
// More comments on these directives can be found in PascalGPT.FP16Matrix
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
unit PascalGPT.Training;

interface

uses
	System.SysUtils,
	System.Classes,
	System.Math,
	System.Diagnostics,
	System.Threading,
	System.IOUtils,
	System.JSON,
	DateUtils,
	Matrix,
	PascalGPT.CUDA,
	PascalGPT.CUDA.Math,
	PascalGPT.Types,
	PascalGPT.Helpers,
	PascalGPT.Model,
	PascalGPT.Vocabulary,
	PascalGPT.Training.Logger,
	PascalGPT.Training.VRAMOptimization,
	PascalGPT.SentenceEmbeddings,
	PascalGPT.Dataset
	{$IFDEF DEBUGLOG}
	, Winapi.Windows
	, Winapi.PsAPI
	{$ENDIF}
	;

type
	TTrainingMetrics = record
		TrainLoss: Double;
		ValLoss: Double;
		TrainPerplexity: Double;
		ValPerplexity: Double;
		GradL2Norm: Double; // NaN when unavailable
	end;

	{$IFDEF LLMTUNNING}
	TLLMOptimizeCallback = reference to function(const Prompt: string): string;
	{$ENDIF}

	TTrainingCallbacks = record
		OnEpochStart: TProc<Integer>;
		OnEpochEnd: TProc<Integer, Double>; // (epoch, avg_loss)
		OnBatchEnd: TProc<Integer, Integer, Double>; // (epoch, batch, loss)
		OnValidation: TProc<Double, Double>; // (train_loss, val_loss)
		ShouldStop: TFunc<Boolean>; // Return true to abort training
		// S9 checkpoint: (epoch, next_batch, reason). Called when the run can be resumed at
		// (epoch, next_batch): every CheckpointInterval batches, on interrupt and after each epoch.
		// next_batch = 0 means "start of epoch"; reason is 'periodic', 'interrupt' or 'epoch'.
		OnCheckpoint: TProc<Integer, Integer, string>;
		{$IFDEF LLMTUNNING}
		OnLLMOptimize: TLLMOptimizeCallback; // Receives JSON prompt, returns JSON response
		{$ENDIF}
	end;

	TPascalGPTTrainer = class
		FSeqLen: Integer;
		FEmbedDim: Integer;
		FNumLayers: Integer;
	private
		FModel: TPascalGPTModel;
		FConfig: TTrainingConfig;
		FFullLogLevel: Boolean;
		FCallbacks: TTrainingCallbacks;
		FResumeEpoch: Integer; // S9: first epoch to run (1-based)
		FResumeBatch: Integer; // S9: first batch of FResumeEpoch (batches before it are already trained)
		FCurrentLR: Double;
		FCurrentDropout: Double;
		FLastGradNorm: Double;
		FLastGradNormPreClip: Double;
		Logger: TStringList;
		FStopwatch: TStopwatch;
		FTotalStopwatch: TStopwatch; // Total training time across all epochs
		FTrainingLogger: TTrainingLogger; // Training metrics logger
		FStepStopwatch: TStopwatch; // Per-step timing
		FNumHeads: Integer; // Number of attention heads
		FVocabSize: Integer; // Vocabulary size
		// Early stopping state
		FBestValLoss: Double;
		FBestEpoch: Integer;
		FEarlyStopCounter: Integer;
		{$IFDEF LLMTUNNING}
		FFirstStepLog: string;
		FLastStepLog: string;
		{$ENDIF}
		// Sentence embeddings data
		FSentencePairs: TArray<TSentencePair>;
		FValSentencePairs: TArray<TSentencePair>;
		FVocabulary: TPascalGPTVocabulary; // Reference, not owned
		function ShouldStopEarly(CurrentEpoch: Integer; const Metrics: TTrainingMetrics): Boolean;
		function PrepareSequence(Tokens: TArray<Integer>): TDoubleMatrix;
		function ComputeLoss(Logits: TDoubleMatrix; Targets: TArray<Integer>): Double;
		function ComputeLossGradient(Logits: TDoubleMatrix; Targets: TArray<Integer>): TDoubleMatrix;
		procedure ClipGradients(MaxNorm: Double);
		procedure UpdateWeights;
		procedure SetFullLog(Value: Boolean);
		// Sentence embeddings training
		function TrainStepSentenceEmbeddings(const Pairs: TArray<TSentencePair>; out StepTokens: Integer): Double;
		{$IFDEF LLMTUNNING}
		procedure ApplyProposedHyperparameters(HyperparameterProposal: TLLMHyperparameterProposal);
    {$ENDIF}
	public
		// One step; ZeroGradients/ApplyUpdate/AccumulationCount drive gradient accumulation (public for tests)
		function TrainStepInternal(const Batch: TArray<TArray<Integer>>; const ZeroGradients, ApplyUpdate: Boolean;
			const AccumulationCount: Integer): Double;
		constructor Create(AModel: TPascalGPTModel; AConfig: TTrainingConfig;
			 ASeqLen, AEmbedDim, ANumLayers, ANumHeads, AVocabSize: Integer);
		destructor Destroy; override;

		procedure AddToLog(const AText: string; Display: Boolean = true);
		{$IFDEF LLMTUNNING}
		procedure RunLLMOptimizer(Epoch: Integer; const EpochMetrics: string);
		{$ENDIF}
		// Main training loop
		procedure Train(const TrainData: TArray<TArray<Integer>>; const ValData: TArray < TArray < Integer >> );
		// Single training step (for custom loops)
		function TrainStep(const Batch: TArray<TArray<Integer>>): Double;
		// Validation
		function Validate(const ValData: TArray < TArray < Integer >> ): Double;
		// Callbacks
		property Callbacks: TTrainingCallbacks read FCallbacks write FCallbacks;
		// S9 resume position; set before Train. Defaults: epoch 1, batch 0.
		property ResumeEpoch: Integer read FResumeEpoch write FResumeEpoch;
		property ResumeBatch: Integer read FResumeBatch write FResumeBatch;

		procedure ValidateWeightUpdate;
		// Sentence embeddings support
		procedure SetSentencePairs(const APairs, AValPairs: TArray<TSentencePair>);
		property Vocabulary: TPascalGPTVocabulary read FVocabulary write FVocabulary;
		property FullLog: Boolean read FFullLogLevel write SetFullLog;
	end;

// F3: targets laid out like the logits of a padded batch. ForwardBatchForTraining pads every
// sequence to the longest one and stacks them, so sequence i, position j is logits row
// i*PaddedLen + j. Padding rows get IGNORE_INDEX (no loss, no gradient).
function BuildPaddedBatchTargets(const Targets: TArray<TArray<Integer>>; PaddedLen: Integer): TArray<Integer>;
function CheckpointInterval(SaveEveryNSteps, NumBatches: Integer): Integer;

implementation

function BuildPaddedBatchTargets(const Targets: TArray<TArray<Integer>>; PaddedLen: Integer): TArray<Integer>;
var
	i, j: Integer;
begin
	SetLength(Result, Length(Targets) * PaddedLen);
	for i := 0 to High(Result) do
		Result[i] := IGNORE_INDEX;
	for i := 0 to High(Targets) do
	begin
		if Length(Targets[i]) > PaddedLen then
			raise Exception.CreateFmt('BuildPaddedBatchTargets: sequence %d has %d targets > padded length %d',
				[i, Length(Targets[i]), PaddedLen]);
		for j := 0 to High(Targets[i]) do
			Result[i * PaddedLen + j] := Targets[i][j];
	end;
end;

{ ============================================================================
	Auto-Batch Size Detection Functions
	============================================================================ }

// Estimate memory required per sample (in bytes)
function EstimateMemoryPerSample(const Model: TPascalGPTModel; const Config: TTrainingConfig): Int64;
var
	SeqLen, EmbedDim, HiddenDim, NumLayers, NumHeads: Integer;
	FwCacheMem, BwCacheMem, AttMatMem, TempMemory: Int64;
	BytesPerElement: Int64;
begin
	SeqLen := Model.Config.MaxSeqLength;
	EmbedDim := Model.Config.EmbedDim;
	HiddenDim := Model.Config.HiddenDim;
	NumLayers := Model.Config.NumLayers;
	NumHeads := Model.Config.NumHeads;

	// Forward pass caches per layer (required for backpropagation):
	// - Transformer Block: Input, LN1, Residual1, LN2 -> ~4 * EmbedDim * SeqLen
	// - Attention: Q, K, V caches -> ~3 * EmbedDim * SeqLen
	// - FeedForward: Input, PreActivation, ActivatedHidden -> 1 * EmbedDim + 2 * HiddenDim * SeqLen
	// Total per layer: (8 * EmbedDim + 2 * HiddenDim) * SeqLen
	// While CPU stores Double (8 bytes), GPU tensors are often FP32 (4 bytes).
	// We'll estimate conservatively closer to 4 bytes for intermediate cached variables
	// when using GPU training, otherwise default to 8 for strict Double precision.
	if Config.UseGPUTraining then
		BytesPerElement := 4
	else
		BytesPerElement := 8;

	FwCacheMem := Int64(SeqLen) * (8 * EmbedDim + 2 * HiddenDim) * NumLayers * BytesPerElement;

	// Backward pass gradients per layer (matching forward structures during chain rule)
	BwCacheMem := FwCacheMem;

	// Attention probability matrices per layer (Softmax & Scores)
	// Size: NumHeads * SeqLen * SeqLen for both Forward and Backward intermediate buffers
	AttMatMem := Int64(NumHeads) * Int64(SeqLen) * Int64(SeqLen) * NumLayers * BytesPerElement * 2;

	// Total baseline memory required for a single sample (batch size = 1)
	TempMemory := FwCacheMem + BwCacheMem + AttMatMem;

	// Note: We previously applied a 1.3x multiplier here as a safety buffer. 
	// This has been removed because `Config.MaxVRAMUsage` already reserves 
	// adequate VRAM (typically 20-30%) specifically for CUDA fragmentation and 
	// optimizer states. Double-buffering caused overly conservative AutoBatchSize.
	Result := TempMemory;
end;

// Calculate optimal batch size based on free VRAM
function CalculateOptimalBatchSize(FreeMemory, MemPerSample: Int64; const Config: TTrainingConfig): Integer;
var
	UsableMemory: Int64;
	OptimalBatch: Integer;
begin
	// Use only MaxVRAMUsage% of free memory (safety margin)
	UsableMemory := Trunc(FreeMemory * Config.MaxVRAMUsage);

	// Calculate batch size
	if MemPerSample > 0 then
		OptimalBatch := UsableMemory div MemPerSample
	else
		OptimalBatch := Config.MinBatchSize;

	// Clamp to configured min/max
	if OptimalBatch < Config.MinBatchSize then
		OptimalBatch := Config.MinBatchSize;
	if OptimalBatch > Config.MaxBatchSize then
		OptimalBatch := Config.MaxBatchSize;

	Result := OptimalBatch;
end;

// Main auto-batch detection function
function DetectOptimalBatchSize(const Model: TPascalGPTModel; var Config: TTrainingConfig): Integer;
var
	DeviceInfo: TCUDADeviceInfo;
	FreeMemory, MemPerSample: Int64;
	OptimalBatch: Integer;
begin
	// Check if CUDA is available
	if not TCUDAContext.IsCUDAAvailable then
	begin
		Result := Config.BatchSize; // Fallback to configured value
		Exit;
	end;

	// Get CUDA device info
	DeviceInfo := TCUDAContext.GetDeviceInfo;
	FreeMemory := DeviceInfo.FreeMemory;

	// Estimate memory per sample
	MemPerSample := EstimateMemoryPerSample(Model, Config);

	// Calculate optimal batch size
	OptimalBatch := CalculateOptimalBatchSize(FreeMemory, MemPerSample, Config);

	Result := OptimalBatch;
end;

// allow us to have "dinamically" adjustable values per epoch
function GetDefaultEpochSettings(const AConfig: TTrainingConfig): TEpochSettings;
var
	i: Integer;
begin

	for i := Low(AConfig.EpochSettings) to High(AConfig.EpochSettings) do
	begin
		if AConfig.EpochSettings[i].Epoch = 0 then
		begin
			Result := AConfig.EpochSettings[i];
			Exit;
		end;
	end;

	// not found, return safe default values (from global config)
	Result.Epoch := 0; // values will apply to all no specific epoch or global default
	Result.LearningRate := AConfig.LearningRate;
	Result.WeightDecay := AConfig.WeightDecay;
	Result.DropoutRate := AConfig.DropoutRate;
end;

// Function to get epoch-specific configuration or fallback to defaults
// S9: checkpoint interval in batches. SaveEveryNSteps > 0 = fixed; < 0 = off (returns 0);
// 0 (default) = auto: a share of the epoch that shrinks as epochs get longer, at least 50 batches.
function CheckpointInterval(SaveEveryNSteps, NumBatches: Integer): Integer;
var
	Pct: Double;
begin
	if SaveEveryNSteps < 0 then
		Exit(0);
	if SaveEveryNSteps > 0 then
		Exit(Min(SaveEveryNSteps, Max(1, NumBatches)));
	if NumBatches < 10000 then
		Pct := 0.10
	else if NumBatches < 50000 then
		Pct := 0.05
	else if NumBatches < 100000 then
		Pct := 0.02
	else
		Pct := 0.01;
	Result := Max(50, Round(NumBatches * Pct));
end;

// S16: order in which an epoch visits the N training sequences. Epoch 1 (or Shuffle = False) keeps the
// order the caller passed in (the trainer demo shuffles once with seed 1337); every later epoch gets its
// own permutation, seeded from the epoch number only, so a resumed epoch replays the same order. Uses a
// local xorshift generator: the global RandSeed (dropout, init) is not touched.
function BuildEpochOrder(N, Epoch: Integer; Shuffle: Boolean): TArray<Integer>;
var
	i, j, tmp: Integer;
	State: Cardinal;
begin
	SetLength(Result, N);
	for i := 0 to N - 1 do
		Result[i] := i;
	if (not Shuffle) or (Epoch <= 1) then
		Exit;
	State := Cardinal(1337 + Epoch * 7919);
	for i := N - 1 downto 1 do
	begin
		State := State xor (State shl 13);
		State := State xor (State shr 17);
		State := State xor (State shl 5);
		j := Integer(State mod Cardinal(i + 1));
		tmp := Result[i];
		Result[i] := Result[j];
		Result[j] := tmp;
	end;
end;

function GetEpochConfig(const TrainingConfig: TTrainingConfig; CurrentEpoch: Integer): TEpochSettings;
var
	i: Integer;
	BestEpoch: Integer;
	Setting: TEpochSettings;
begin
	// Default to global config
	Result.Epoch := 0;
	Result.LearningRate := TrainingConfig.LearningRate;
	Result.WeightDecay := TrainingConfig.WeightDecay;
	Result.DropoutRate := TrainingConfig.DropoutRate;

	// Persist the most recent epoch-specific settings (<= CurrentEpoch)
	BestEpoch := -1;
	for i := 0 to Length(TrainingConfig.EpochSettings) - 1 do
	begin
		Setting := TrainingConfig.EpochSettings[i];
		if (Setting.Epoch <= CurrentEpoch) and (Setting.Epoch >= BestEpoch) then
		begin
			Result := Setting;
			BestEpoch := Setting.Epoch;
		end;
	end;
end;

constructor TPascalGPTTrainer.Create(AModel: TPascalGPTModel; AConfig: TTrainingConfig;
	 ASeqLen, AEmbedDim, ANumLayers, ANumHeads, AVocabSize: Integer);
var
	DefaultSettings: TEpochSettings;
begin
	inherited Create;
	FModel := AModel;
	FResumeEpoch := 1;
	FResumeBatch := 0;
	FConfig := AConfig;
	FSeqLen := ASeqLen;
	FEmbedDim := AEmbedDim;
	FNumLayers := ANumLayers;
	FNumHeads := ANumHeads; // Store NumHeads
	FVocabSize := AVocabSize; // Store VocabSize
	SetFullLog(False);
	Logger := FConfig.Logger;
	FStopwatch := TStopwatch.Create;

	// Get default epoch settings (epoch 0 or first defined)
	DefaultSettings := GetEpochConfig(FConfig, 0);
	FCurrentLR := DefaultSettings.LearningRate;
	FCurrentDropout := DefaultSettings.DropoutRate;
	FLastGradNorm := 0.0;
	// F2: sequences in a batch are independent samples. Without isolation every token also attended
	// to the (padded) sequences before it in the stacked batch, so training optimised a different
	// network from the one evaluated and exported. Isolation is therefore always on.
	if not FConfig.IsolateBatchAttention then
		AddToLog('* IsolateBatchAttention=false is ignored: batched sequences are always isolated (F2).');
	FConfig.IsolateBatchAttention := True;
	FModel.SetBatchIsolationEnabled(True);
	
	// Initialize early stopping state
	FBestValLoss := MaxDouble;  // Initialize to worst possible value
	FBestEpoch := 0;
	FEarlyStopCounter := 0;

	// Initialize optimizer in the model: CUDA (float32) for GPU training, FP64 on the CPU otherwise
	FModel.InitializeOptimizer(FCurrentLR, DefaultSettings.WeightDecay, FConfig.UseGPUTraining);

	// Initialize training logger if enabled
	if AConfig.EnableTrainingLog then
	begin
		var
		LogFileName := Format('%straining_%s_%s.jsonl', [FModel.ModelPath, FormatDateTime('yyyymmdd_hhnnss', Now), AConfig.DatasetName]);
		FTrainingLogger := TTrainingLogger.Create(LogFileName, AConfig.LogFlushInterval);
	end
	else
		FTrainingLogger := nil;

	FStepStopwatch := TStopwatch.Create;
	FTotalStopwatch := TStopwatch.Create;
end;

procedure TPascalGPTTrainer.SetFullLog(Value: Boolean);
begin
	FFullLogLevel := Value;
	if Assigned(FModel) then
		FModel.FullLog := Value;
end;

destructor TPascalGPTTrainer.Destroy;
begin
	if Assigned(FTrainingLogger) then
		FTrainingLogger.Free;
	inherited;
end;

function LogSumExpRow(const Row: TDoubleMatrix): Double;
var
	MaxVal, Sum: Double;
	i: Integer;
	P: PDouble;
begin
	MaxVal := Row.Max;
	// Sum(Exp(Row - Max))
	Sum := 0.0;
	P := Row.StartElement;
	for i := 0 to Row.Width * Row.Height - 1 do
	begin
		Sum := Sum + Exp(P^ - MaxVal);
		Inc(P);
	end;
	// Ln(Sum) + Max
	Result := Ln(Sum) + MaxVal;
end;

function OneHotMinusSoftmaxRow(const Row: TDoubleMatrix; TargetID: Integer): TDoubleMatrix;
var
	j: Integer;
	logZ, prob: Double;
begin
	// dL/dz = softmax(z) - one_hot(y)
	Result := TDoubleMatrix.Create(Row.Width, 1);
	logZ := LogSumExpRow(Row);
	for j := 0 to Row.Width - 1 do
	begin
		prob := Exp(Row[j, 0] - logZ); // softmax component
		Result[j, 0] := prob - Ord(j = TargetID);
	end;
end;

function TPascalGPTTrainer.PrepareSequence(Tokens: TArray<Integer>): TDoubleMatrix;
var
	i: Integer;
begin
	Result := TDoubleMatrix.Create(1, Length(Tokens)); // Width=1, Height=SeqLen
	for i := 0 to High(Tokens) do
		Result[0, i] := Tokens[i]; // store as double
end;

function TPascalGPTTrainer.ComputeLoss(Logits: TDoubleMatrix; Targets: TArray<Integer>): Double;
var
	t, y, NumTokens, ValidTokens: Integer;
	Row: TDoubleMatrix;
	logZ: Double;
begin
	Result := 0.0;
	ValidTokens := 0;
	NumTokens := Length(Targets);
	for t := 0 to NumTokens - 1 do
	begin
		y := Targets[t];
		if y = IGNORE_INDEX then
			Continue;
		if (y < 0) or (y >= Logits.Width) then
			raise Exception.CreateFmt('Target token id out of range at t=%d: %d (vocab=%d)', [t, y, Logits.Width]);
			
		Inc(ValidTokens);
		Row := Logits.GetRow(t); // 1×V
		try
			logZ := LogSumExpRow(Row);
			Result := Result + (logZ - Row[y, 0]); // -log softmax_y
		finally
			Row.Free;
		end;
	end;
	Result := Result / Max(1, ValidTokens);
end;

function TPascalGPTTrainer.ComputeLossGradient(Logits: TDoubleMatrix; Targets: TArray<Integer>): TDoubleMatrix;
var
	t, y, NumTokens, ValidTokens: Integer;
	Row, GradRow: TDoubleMatrix;
	Scale: Double;
begin
	NumTokens := Length(Targets);
	
	// Count valid tokens for scaling (matching forward pass scaling)
	ValidTokens := 0;
	for t := 0 to NumTokens - 1 do
		if Targets[t] <> IGNORE_INDEX then
			Inc(ValidTokens);
			
	// Result shape: [Vocab x Logits.Height]
	// Note: NumTokens may be less than Logits.Height if padding is present
	// Padding positions will remain at 0.0
	Result := TDoubleMatrix.Create(Logits.Width, Logits.Height);

	// Normalize by valid sequence length to match forward pass (ComputeLoss)
	Scale := 1.0 / Max(1, ValidTokens);

	for t := 0 to NumTokens - 1 do
	begin
		y := Targets[t];
		if y = IGNORE_INDEX then
			Continue; // Gradient remains 0.0 for this token
		if (y < 0) or (y >= Logits.Width) then
			raise Exception.CreateFmt('Target token id out of range at t=%d: %d (vocab=%d)', [t, y, Logits.Width]);
			
		Row := Logits.GetRow(t); // 1×V
		try
			// OneHotMinusSoftmaxRow calculates: Softmax(Row) - OneHot(Target)
			GradRow := OneHotMinusSoftmaxRow(Row, y);
			try
				// Apply per-token normalization: dL/dLogits = (softmax - onehot) / ValidTokens
				for var j := 0 to GradRow.Width - 1 do
					Result[j, t] := GradRow[j, 0] * Scale;
			finally
				GradRow.Free;
			end;
		finally
			Row.Free;
		end;
	end;
end;

procedure TPascalGPTTrainer.ClipGradients(MaxNorm: Double);
begin
	// Delegate to model
	FModel.ClipGradientsL2(MaxNorm);
end;

procedure TPascalGPTTrainer.UpdateWeights;
begin
	// Delegate to the model’s optimizer (Adam/AdamW)
	FModel.UpdateWeights;
end;

// Sentence embeddings: Train on pairs using contrastive loss
function TPascalGPTTrainer.TrainStepSentenceEmbeddings(const Pairs: TArray<TSentencePair>; out StepTokens: Integer): Double;
var
	i, SeqLen, MaxAllowedSeqLen: Integer;
	AnchorTokens, PositiveTokens, CombinedBatch: TArray<TArray<Integer>>;
	SentEmbedModule: TPascalGPTSentenceEmbeddings;
	BatchEmbeddings, Gradients: TDoubleMatrix;
	HiddenStates, Pooled, SentGrad, TokenGrads: TDoubleMatrix;
	Loss: Double;
	d: Integer;

	function ForwardSequenceHidden(const Tokens: TArray<Integer>): TDoubleMatrix;
	var
		SingleBatch: TArray<TArray<Integer>>;
	begin
		SetLength(SingleBatch, 1);
		SingleBatch[0] := Tokens;
		if FConfig.UseGPUTraining and TCUDAContext.IsCUDAAvailable then
			Result := FModel.ForwardBatchForEmbeddingsGPU(SingleBatch)
		else
			Result := FModel.ForwardBatchForEmbeddings(SingleBatch);
	end;
begin
	Result := 0.0;
	StepTokens := 0;
	BatchEmbeddings := nil;
	Gradients := nil;
	SentEmbedModule := nil;
	HiddenStates := nil;
	Pooled := nil;
	SentGrad := nil;
	TokenGrads := nil;

	FModel.ZeroGradients;

	// 1. Tokenize pairs
	if not Assigned(FVocabulary) then
		raise Exception.Create('Vocabulary not set. Assign trainer.Vocabulary before sentence embedding training.');
	MaxAllowedSeqLen := FSeqLen;
	if MaxAllowedSeqLen <= 0 then
		MaxAllowedSeqLen := MaxInt div 4;

	SetLength(AnchorTokens, Length(Pairs));
	SetLength(PositiveTokens, Length(Pairs));
	for i := 0 to High(Pairs) do
	begin
		AnchorTokens[i] := FVocabulary.Tokenize(Pairs[i].Text1);
		PositiveTokens[i] := FVocabulary.Tokenize(Pairs[i].Text2);
		if Length(AnchorTokens[i]) > MaxAllowedSeqLen then
			SetLength(AnchorTokens[i], MaxAllowedSeqLen);
		if Length(PositiveTokens[i]) > MaxAllowedSeqLen then
			SetLength(PositiveTokens[i], MaxAllowedSeqLen);
		if Length(AnchorTokens[i]) = 0 then
			AnchorTokens[i] := TArray<Integer>.Create(Ord(TSpecialToken.stUNK));
		if Length(PositiveTokens[i]) = 0 then
			PositiveTokens[i] := TArray<Integer>.Create(Ord(TSpecialToken.stUNK));
	end;

	// 2. Concatenate into single batch [A1, A2, ..., AN, P1, P2, ..., PN]
	SetLength(CombinedBatch, Length(AnchorTokens) + Length(PositiveTokens));
	for i := 0 to High(AnchorTokens) do
		CombinedBatch[i] := AnchorTokens[i];
	for i := 0 to High(PositiveTokens) do
		CombinedBatch[Length(AnchorTokens) + i] := PositiveTokens[i];

	// Pre-compute total token count for throughput logging
	StepTokens := 0;
	for i := 0 to High(CombinedBatch) do
		StepTokens := StepTokens + Length(CombinedBatch[i]);

	// Memory-safe sentence embedding training:
	// Pass 1 computes only pooled sentence vectors per sequence.
	// Pass 2 replays each sequence to backprop token-level grads.
	// This avoids flattening all sequences into one giant attention graph (O(T^2) blow-up).
	SentEmbedModule := TPascalGPTSentenceEmbeddings.Create(FConfig.SentenceEmbedding, nil);
	try
		BatchEmbeddings := TDoubleMatrix.Create(FEmbedDim, Length(CombinedBatch));

		// Pass 1: forward+pool per sequence (no giant flattened batch)
		for i := 0 to High(CombinedBatch) do
		begin
			HiddenStates := ForwardSequenceHidden(CombinedBatch[i]);
			Pooled := SentEmbedModule.PoolSequence(HiddenStates, CombinedBatch[i]);
			for d := 0 to FEmbedDim - 1 do
				BatchEmbeddings[d, i] := Pooled[d, 0];

			Pooled.Free;
			Pooled := nil;
			HiddenStates.Free;
			HiddenStates := nil;

			// No backward from this pass, so clear caches immediately.
			FModel.ClearTrainingBatch;
			FModel.TempClearAllCaches;
		end;

		// Compute InfoNCE loss + grad wrt sentence vectors [EmbedDim x 2N]
		Loss := SentEmbedModule.ComputeContrastiveLoss(BatchEmbeddings, Gradients);

		// Pass 2: replay each sequence and backprop token grads.
		for i := 0 to High(CombinedBatch) do
		begin
			SeqLen := Length(CombinedBatch[i]);
			HiddenStates := ForwardSequenceHidden(CombinedBatch[i]);

			SentGrad := TDoubleMatrix.Create(FEmbedDim, 1);
			for d := 0 to FEmbedDim - 1 do
				SentGrad[d, 0] := Gradients[d, i];

			TokenGrads := SentEmbedModule.BackwardPooling(SentGrad, HiddenStates, CombinedBatch[i], SeqLen);
			FModel.BackwardBatchForEmbeddings(TokenGrads);
			
			SentGrad.Free;
			SentGrad := nil;
			TokenGrads.Free;
			TokenGrads := nil;
			HiddenStates.Free;
			HiddenStates := nil;

			FModel.ClearTrainingBatch;
			FModel.TempClearAllCaches;
		end;

		// Clip + update once per batch of pairs
		FLastGradNormPreClip := FModel.GetGlobalGradL2Norm;
		if FConfig.GradientClipNorm > 0 then
			ClipGradients(FConfig.GradientClipNorm);
		FLastGradNorm := FModel.GetGlobalGradL2Norm;
		UpdateWeights;

		FModel.TempClearAllCaches;
	finally
		if Assigned(SentEmbedModule) then
			SentEmbedModule.Free;
		if Assigned(HiddenStates) then
			HiddenStates.Free;
		if Assigned(Pooled) then
			Pooled.Free;
		if Assigned(SentGrad) then
			SentGrad.Free;
		if Assigned(TokenGrads) then
			TokenGrads.Free;
		if Assigned(BatchEmbeddings) then
			BatchEmbeddings.Free;
		if Assigned(Gradients) then
			Gradients.Free;
	end;

	Result := Loss;
end;

procedure TPascalGPTTrainer.SetSentencePairs(const APairs, AValPairs: TArray<TSentencePair>);
begin
	FSentencePairs := APairs;
	FValSentencePairs := AValPairs;
end;

function TPascalGPTTrainer.ShouldStopEarly(CurrentEpoch: Integer; 
	const Metrics: TTrainingMetrics): Boolean;
var
	CurrentValue: Double;
	Improvement: Double;
begin
	Result := False;
	
	// Skip if disabled or below min epochs
	if not FConfig.EarlyStopping.Enabled then
		Exit;
	if CurrentEpoch < FConfig.EarlyStopping.MinEpochs then
		Exit;
	
	// Get monitored value
	if FConfig.EarlyStopping.Monitor = 'val_loss' then
		CurrentValue := Metrics.ValLoss
	else if FConfig.EarlyStopping.Monitor = 'val_ppl' then
		CurrentValue := Metrics.ValPerplexity
	else
		raise Exception.CreateFmt('Unknown early stopping monitor: %s', [FConfig.EarlyStopping.Monitor]);
	
	// Calculate improvement (for 'min' mode)
	Improvement := FBestValLoss - CurrentValue;
	
	// Check if we have meaningful improvement
	if Improvement > FConfig.EarlyStopping.MinDelta then
	begin
		// Real improvement found
		FBestValLoss := CurrentValue;
		FBestEpoch := CurrentEpoch;
		FEarlyStopCounter := 0;
		
		AddToLog(Format('  [Early Stop] New best %s: %.4f (epoch %d)', 
			[FConfig.EarlyStopping.Monitor, CurrentValue, CurrentEpoch]));
	end
	else
	begin
		// No improvement
		Inc(FEarlyStopCounter);
		AddToLog(Format('  [Early Stop] No improvement for %d/%d epochs (delta: %.4f, threshold: %.4f)', 
			[FEarlyStopCounter, FConfig.EarlyStopping.Patience, Improvement, FConfig.EarlyStopping.MinDelta]));
		
		// Check if patience exhausted
		if FEarlyStopCounter >= FConfig.EarlyStopping.Patience then
		begin
			Result := True;
			AddToLog('');
			AddToLog('-------------------------------------------------------');
			AddToLog('[Early Stopping] Triggered!');
			AddToLog(Format('  Best epoch: %d', [FBestEpoch]));
			AddToLog(Format('  Best %s: %.4f', [FConfig.EarlyStopping.Monitor, FBestValLoss]));
			AddToLog(Format('  Current %s: %.4f', [FConfig.EarlyStopping.Monitor, CurrentValue]));
			AddToLog(Format('  Delta: %.4f (threshold: %.4f)', [Improvement, FConfig.EarlyStopping.MinDelta]));
			AddToLog('-------------------------------------------------------');
			AddToLog('');
		end;
	end;
end;

// --- Perplexity from Loss ---------------------
function PerplexityFromLoss(Loss: Double): Double;
begin
	Result := Exp(Loss);
end;

function CountBatchTokens(const Batch: TArray<TArray<Integer>>): Integer;
var
  i, MaxLen: Integer;
begin
  Result := 0;
  MaxLen := 0;
  for i := 0 to High(Batch) do
    if Length(Batch[i]) > MaxLen then
      MaxLen := Length(Batch[i]);

  // Return total dense capacity (BatchSize * MaxSeqLen) as this
  // represents the actual hardware work done
  Result := Length(Batch) * MaxLen;
end;

procedure TPascalGPTTrainer.Train(const TrainData, ValData: TArray < TArray < Integer >> );
var
	Epoch, BatchIdx, NumBatches, NumSamples: Integer;
	StartIdx, CurrentBatchSize: Integer;
	Batch: TArray<TArray<Integer>>;
	EpochOrder: TArray<Integer>; // S16
	Loss, EpochLoss, ValLoss, EMA, EMAGlobal: Double;
	Metrics: TTrainingMetrics;
	BatchesSeen: Integer;
	EpochTokenCount: Int64;
	CurrentEpochConfig: TEpochSettings;
	EmaAlpha: Double;
	TrainingInterrupted: Boolean;
	EarlyStopReason: string;  // Track termination reason: normal/interrupted/early_stopping
	UseSEGPU: Boolean;
	AccSteps: Integer;
	AccumCount: Integer;
	DidUpdateThisStep: Boolean;
	AccumStepThis: Integer;

	procedure VerifyGPUStatus;
	var
		Stats: TCUDATransferStats;
	begin
		// Add VRAM diagnostics every 10 steps
		if (BatchesSeen mod 10 = 0) then
		begin
			var
			PoolStatus := TCUDAMath.GetPoolStatus;
			var
				FreeBytes: SIZE_T;
			var
				TotalBytes: SIZE_T;

			TCUDAContext.GetDeviceMemoryInfo(FreeBytes, TotalBytes);
			Stats := TCUDAMath.GetTransferStats;
			
			AddToLog(Format(' >> GPU Status: %.2f/%.2f GB free | %s', [FreeBytes / (1024 * 1024 * 1024),
				 TotalBytes / (1024 * 1024 * 1024), PoolStatus]));
			AddToLog(Format(' >> Transfers: %d H2D, %d D2H (%.2f MB total) | Overhead: %.1f%%',
				 [Stats.HostToDeviceCount, Stats.DeviceToHostCount,
				  Stats.GetTotalBytes / 1e6, Stats.GetTransferOverhead]));
			AddToLog(TCUDAMath.GetTopTransferTags);
		end;
	end;

begin
	NumSamples := Length(TrainData);
	
	// Override for sentence embeddings
	if FConfig.TrainingObjective = toSentenceEmbeddings then
	begin
		NumSamples := Length(FSentencePairs);
		if NumSamples = 0 then
			raise Exception.Create('No sentence pairs loaded. Call SetSentencePairs before training.');
	end;
	
	if NumSamples = 0 then
		raise Exception.Create('No training data available');

	// Unified SE GPU decision:
	// UseSEGPU is enabled when objective is sentence embeddings and GPU training is requested.
	UseSEGPU := (FConfig.TrainingObjective = toSentenceEmbeddings) and FConfig.UseGPUTraining;
	if FConfig.TrainingObjective = toSentenceEmbeddings then
	begin
		if UseSEGPU then
			AddToLog('[SE Training] GPU mode enabled (TrainingObjective=SentenceEmbeddings and UseGPUTraining=true).')
		else
			AddToLog('[SE Training] GPU mode disabled; using CPU path.');
	end;

	if FConfig.UseGPUTraining and (not TCUDAContext.IsCUDAAvailable) then
	begin
		AddToLog('[GPU Training] Requested but CUDA not available. Falling back to CPU training path.');
		FConfig.UseGPUTraining := False;
	end;

	// Auto-Batch Size Detection
	if FConfig.UseGPUTraining and FConfig.AutoBatchSize and TCUDAContext.IsCUDAAvailable then
	begin
		var
		DetectedBatchSize := DetectOptimalBatchSize(FModel, FConfig);
		if DetectedBatchSize <> FConfig.BatchSize then
		begin
			AddToLog(Format('Auto-Batch: Detected optimal BatchSize=%d (was %d)', [DetectedBatchSize, FConfig.BatchSize]));
			FConfig.BatchSize := DetectedBatchSize;
		end
		else
			AddToLog(Format('Auto-Batch: Using configured BatchSize=%d', [FConfig.BatchSize]));

		// Auto-batch owns the effective optimizer-step batch size and the execution
		// path that determines the real VRAM peak. Override any batch-shaping knobs
		// that would silently change those semantics.
		if FConfig.GradientAccumulationSteps <> 1 then
		begin
			AddToLog(Format('Auto-Batch: Overriding GradientAccumulationSteps from %d to 1 to preserve detected effective batch size.',
				[FConfig.GradientAccumulationSteps]));
			FConfig.GradientAccumulationSteps := 1;
		end;

		if FConfig.UseTrueBatch then
		begin
			if FConfig.MicroBatchSize <> FConfig.BatchSize then
			begin
				AddToLog(Format('Auto-Batch: Overriding MicroBatchSize from %d to %d so VRAM sizing matches the detected batch.',
					[FConfig.MicroBatchSize, FConfig.BatchSize]));
				FConfig.MicroBatchSize := FConfig.BatchSize;
			end;

			if FConfig.MicroBatchMaxTokens <> 0 then
			begin
				AddToLog(Format('Auto-Batch: Overriding MicroBatchMaxTokens from %d to 0 so token budget does not reduce the detected batch.',
					[FConfig.MicroBatchMaxTokens]));
				FConfig.MicroBatchMaxTokens := 0;
			end;

			if not FConfig.IsolateBatchAttention then
			begin
				AddToLog('Auto-Batch: Enabling IsolateBatchAttention so the detected batch can execute as one isolated batch.');
				FConfig.IsolateBatchAttention := True;
				FModel.SetBatchIsolationEnabled(True);
			end;
		end;
	end;

	// Calibrate CUDA thresholds only when GPU training is effectively enabled
	if FConfig.UseGPUTraining and TCUDAContext.IsCUDAAvailable then
		TCUDAMath.CalibrateThresholds;

	// IMPORTANT: UseGPUTraining must also disable automatic CUDA dispatch inside
	// TCUDAMath high-level ops (MatMul/Softmax), otherwise CUDA can still be used
	// implicitly when available and large tensors are detected.
	if not (FConfig.UseGPUTraining and TCUDAContext.IsCUDAAvailable) then
	begin
		var CpuOnlyCfg := TCUDAMath.Config;
		CpuOnlyCfg.MinFLOPs := High(Int64) div 4; // effectively disables GPU dispatch by FLOPs threshold
		// F13: ForceCUDA bypasses every threshold (ShouldUseCUDA_FLOPs), so it must be cleared too;
		// otherwise a "CPU" run still does every MatMul/Softmax on the GPU in float32.
		CpuOnlyCfg.ForceCUDA := False;
		TCUDAMath.Config := CpuOnlyCfg;
		AddToLog('[CPU Dispatch] Forcing CPU math path (TCUDAMath CUDA auto-dispatch disabled).');
	end;

	// Keep model internals aligned with effective mode. Transformer blocks have their
	// own UseGPU switch, and leaving it enabled in CPU training can create mixed
	// GPU-forward / CPU-backward cache states.
	FModel.SetUseGPU(FConfig.UseGPUTraining and TCUDAContext.IsCUDAAvailable);

	// Compute number of mini-batches using ceil division
	NumBatches := (NumSamples + FConfig.BatchSize - 1) div FConfig.BatchSize;

	// S9: checkpoint interval (see CheckpointInterval); interrupt and epoch end always checkpoint
	var
	CkptEvery := 0;
	if Assigned(FCallbacks.OnCheckpoint) then
	begin
		CkptEvery := CheckpointInterval(FConfig.SaveEveryNSteps, NumBatches);
		if CkptEvery = 0 then
			AddToLog('* Checkpoint: periodic saves off (SaveEveryNSteps < 0); interrupt and epoch end still save')
		else if FConfig.SaveEveryNSteps = 0 then
			AddToLog(Format('* Checkpoint every %d steps (%.0f%% of %d, auto)', [CkptEvery, 100.0 * CkptEvery / NumBatches,
				NumBatches]))
		else
			AddToLog(Format('* Checkpoint every %d steps (SaveEveryNSteps)', [CkptEvery]));
	end;
	if (FResumeEpoch < 1) or (FResumeBatch < 0) or (FResumeBatch >= NumBatches) then
	begin
		AddToLog(Format('* Resume position epoch %d batch %d is out of range; starting at epoch %d batch 0',
			[FResumeEpoch, FResumeBatch, Max(1, FResumeEpoch)]));
		FResumeEpoch := Max(1, FResumeEpoch);
		FResumeBatch := 0;
	end;
	var
	FirstStepOfRun := True;

	var
	EmaSpan := 20; // tweakable, but >= 1
	EmaAlpha := 2.0 / (EmaSpan + 1.0); // Span=20 -> 0.0952
	EMAGlobal := 0.0; // Initialize global EMA (will be set on first step)

	// === GPU-RESIDENT WEIGHTS SETUP ===
	// With protected buffer support, we can safely use aggressive cleanup while
	// keeping optimizer moments (M, V) persistent. GPU-resident weights can be
	// enabled if there's enough VRAM.
	var
	UseGPUResidentWeights := false;
	if FConfig.UseGPUTraining and FModel.CanFitWeightsInGPU(0.2) then // 20% safety margin
	begin
		// CRITICAL: Clear any residual GPU memory from previous runs
		// This prevents OOM when running multiple training sessions without restarting
		if TCUDAContext.IsCUDAAvailable then
		begin
			// Log memory before cleanup
			var FreeBefore, TotalBefore: SIZE_T;
			TCUDAContext.GetDeviceMemoryInfo(FreeBefore, TotalBefore);
			AddToLog(Format('[GPU Cleanup] Before: %.2f GB free / %.2f GB total',
				[FreeBefore / (1024.0 * 1024.0 * 1024.0), TotalBefore / (1024.0 * 1024.0 * 1024.0)]));

			// Step 1: Free all unprotected buffers (activations, caches)
			TCUDAMath.MemoryPool.ReleaseAllUnprotected;

			// Step 2: Clear GPU weight cache lookup
			TCUDAMath.ClearGPUCache;

			// Step 3: Reset GPU weight flags so they can be re-uploaded fresh
			var WeightsCleared := 0;
			for var i := 0 to High(FModel.TrainableTensors) do
			begin
				if FModel.TrainableTensors[i].IsOnGPU then
				begin
					// Unprotect and free the old GPU weight buffer
					TCUDAMath.MemoryPool.UnprotectBuffer(FModel.TrainableTensors[i].d_Weight);
					TCUDAMath.MemoryPool.ReleaseBuffer(FModel.TrainableTensors[i].d_Weight);
					FModel.TrainableTensors[i].d_Weight := 0;
					FModel.TrainableTensors[i].IsOnGPU := False;
					Inc(WeightsCleared);
				end;
			end;

			// Log memory after cleanup
			var FreeAfter, TotalAfter: SIZE_T;
			TCUDAContext.GetDeviceMemoryInfo(FreeAfter, TotalAfter);
			AddToLog(Format('[GPU Cleanup] After: %.2f GB free / %.2f GB total | %d weights cleared',
				[FreeAfter / (1024.0 * 1024.0 * 1024.0), TotalAfter / (1024.0 * 1024.0 * 1024.0), WeightsCleared]));
		end;

		// Now upload weights fresh
		FModel.UploadWeightsToGPU;
		UseGPUResidentWeights := true;
	end
	else
		AddToLog('[GPU Weights] Using batch-by-batch mode (VRAM insufficient for resident weights)');

	// Log training metadata
	if Assigned(FTrainingLogger) then
		FTrainingLogger.LogMetadata(FConfig, FVocabSize, FEmbedDim, FNumLayers, FNumHeads, FSeqLen);

	TrainingInterrupted := false;
	EarlyStopReason := 'normal';  // Default: completed normally

	{$IFDEF LLMTUNNING}
	FFirstStepLog := '';
	FLastStepLog := '';
	{$ENDIF}

	// Start total training timer
	FTotalStopwatch.Reset;
	FTotalStopwatch.Start;

	for Epoch := FResumeEpoch to FConfig.Epochs do
	begin
		// S16: the order in which this epoch visits the training sequences (identity in epoch 1)
		EpochOrder := BuildEpochOrder(NumSamples, Epoch, FConfig.ShuffleEachEpoch);

		// Get current epoch configuration
		CurrentEpochConfig := GetEpochConfig(FConfig, Epoch);
		// S14: LRDecayRate decays the learning rate once per epoch, counted from the epoch where the active
		// settings start (epoch 1 without EpochSettings). It used to be applied to FCurrentLR at the end of an
		// epoch and then overwritten here, so it never took effect. Computed from the epoch number, it is also
		// exact after a resume.
		if FConfig.LRDecayRate < 1.0 then
			CurrentEpochConfig.LearningRate := Max(EPSILON, CurrentEpochConfig.LearningRate *
				Power(FConfig.LRDecayRate, Epoch - Max(1, CurrentEpochConfig.Epoch)));

		// Log epoch-specific values
		AddToLog(TimeToStr(Now) + Format('> Epoch %d - LearningRate: %.6f WeightDecay: %.6f Dropout: %.6f',
			 [Epoch, CurrentEpochConfig.LearningRate, CurrentEpochConfig.WeightDecay, CurrentEpochConfig.DropoutRate]));

		// Add other epoch-specific parameters as needed
		FCurrentLR := CurrentEpochConfig.LearningRate;

		// Apply epoch-specific settings to the model
		FModel.SetLearningRate(FCurrentLR);
		FModel.SetWeightDecay(CurrentEpochConfig.WeightDecay);
		FModel.SetDropoutRate(CurrentEpochConfig.DropoutRate);
		FCurrentDropout := CurrentEpochConfig.DropoutRate;

		if Assigned(FCallbacks.OnEpochStart) then
			FCallbacks.OnEpochStart(Epoch);

		EpochLoss := 0.0;
		BatchesSeen := 0;
		EpochTokenCount := 0;
		AccSteps := Max(1, FConfig.GradientAccumulationSteps);
		AccumCount := 0;

		FStopwatch.Reset;
		FStopwatch.Start;
		
		// Reset transfer statistics for this epoch
		if TCUDAContext.IsCUDAAvailable then
			TCUDAMath.ResetTransferStats;

		// Batch loop (S9: a resumed epoch skips the batches already trained)
		var
		FirstBatch := 0;
		if (Epoch = FResumeEpoch) and (FResumeBatch > 0) then
		begin
			FirstBatch := FResumeBatch;
			AddToLog(Format('* Resuming epoch %d at step %d/%d', [Epoch, FirstBatch + 1, NumBatches]));
		end;
		for BatchIdx := FirstBatch to NumBatches - 1 do
		begin
			// Compute start index for this batch
			StartIdx := BatchIdx * FConfig.BatchSize;
			if StartIdx >= NumSamples then
				Break; // safety guard (should not happen with correct NumBatches)

			// Compute the actual batch size (last batch may be smaller)
			CurrentBatchSize := NumSamples - StartIdx;
			if CurrentBatchSize > FConfig.BatchSize then
				CurrentBatchSize := FConfig.BatchSize;

			// Create batch based on training objective, in this epoch's order (S16)
			var PairBatch: TArray<TSentencePair> := nil;
			if FConfig.TrainingObjective = toSentenceEmbeddings then
			begin
				SetLength(PairBatch, CurrentBatchSize);
				for var K := 0 to CurrentBatchSize - 1 do
					PairBatch[K] := FSentencePairs[EpochOrder[StartIdx + K]];
			end
			else
			begin
				SetLength(Batch, CurrentBatchSize);
				for var K := 0 to CurrentBatchSize - 1 do
					Batch[K] := TrainData[EpochOrder[StartIdx + K]];
			end;

			Inc(BatchesSeen);

			// *************** TRAIN STEP ***************
			FStepStopwatch.Reset;
			FStepStopwatch.Start;

			// Route to appropriate training step
			var StepTokenCount: Integer := 0;
			if FConfig.TrainingObjective = toSentenceEmbeddings then
			begin
				DidUpdateThisStep := True;
				AccumStepThis := 1;
				Loss := TrainStepSentenceEmbeddings(PairBatch, StepTokenCount);
			end
			else
			begin
				// Language model: optionally accumulate gradients across multiple steps.
				// NOTE: `GradientAccumulationSteps` was previously only logged; this makes it effective.
				if AccSteps <= 1 then
				begin
					AccumCount := 0;
					DidUpdateThisStep := True;
					AccumStepThis := 1;
					Loss := TrainStepInternal(Batch, True, True, 1);
				end
				else
				begin
					var ZeroNow := (AccumCount = 0);
					Inc(AccumCount);
					var ApplyUpdate := (AccumCount >= AccSteps) or (BatchIdx = NumBatches - 1);
					DidUpdateThisStep := ApplyUpdate;
					AccumStepThis := AccumCount;
					Loss := TrainStepInternal(Batch, ZeroNow, ApplyUpdate, AccumCount);
					if ApplyUpdate then
						AccumCount := 0;
				end;
			end;

			FStepStopwatch.Stop;
			// ******************************************

			// Check for interrupt/stop signal
			if Assigned(FCallbacks.ShouldStop) and FCallbacks.ShouldStop() then
			begin
				AddToLog(' ** Training interrupted by user signal.');
				TrainingInterrupted := true;
				// S9: this batch's update is applied, so resume at the next one. A partially accumulated
				// gradient (GradientAccumulationSteps > 1) is dropped.
				if Assigned(FCallbacks.OnCheckpoint) then
				begin
					if BatchIdx + 1 < NumBatches then
						FCallbacks.OnCheckpoint(Epoch, BatchIdx + 1, 'interrupt')
					else
						FCallbacks.OnCheckpoint(Epoch + 1, 0, 'interrupt');
				end;
				// if FFullLogLevel then VerifyGPUStatus;
				Break; // Break batch loop
			end;



			EpochLoss := EpochLoss + Loss;

			if IsNaN(Loss) then
			begin
				AddToLog(' ** Training aborted: NaN loss detected. Reason: ' + FConfig.Description);
				TrainingInterrupted := true;
				EarlyStopReason := 'nan_loss';
				Break;
			end;
			// EMA (exponential moving average): more responsive than a cumulative average
			if (EmaAlpha <= 0.0) or (EmaAlpha >= 1.0) then
				raise Exception.CreateFmt('EmaAlpha must be in (0,1). Got %.6f', [EmaAlpha]);

			if BatchesSeen = 1 then
				EMA := Loss
			else
				EMA := EmaAlpha * Loss + (1.0 - EmaAlpha) * EMA;

			// Global EMA: never resets between epochs (true training trend)
			if FirstStepOfRun then
				EMAGlobal := Loss
			else
				EMAGlobal := EmaAlpha * Loss + (1.0 - EmaAlpha) * EMAGlobal;

			// Log step to training logger
			var TotalTokens: Integer;
			if FConfig.TrainingObjective = toSentenceEmbeddings then
				TotalTokens := StepTokenCount // Already computed inside TrainStepSentenceEmbeddings
			else
				TotalTokens := CountBatchTokens(Batch);
				
			EpochTokenCount := EpochTokenCount + TotalTokens;
			
			var TokensPerSec: Double := 0.0;
			if FStepStopwatch.ElapsedMilliseconds > 0 then
				TokensPerSec := TotalTokens / (FStepStopwatch.ElapsedMilliseconds / 1000.0);
				
			var GlobalTokensPerSec: Double := 0.0;
			if FStopwatch.ElapsedMilliseconds > 0 then
				GlobalTokensPerSec := EpochTokenCount / (FStopwatch.ElapsedMilliseconds / 1000.0);
			
			if Assigned(FTrainingLogger) then
				FTrainingLogger.LogStepEx(Epoch, BatchesSeen, NumBatches, Loss, EpochLoss / BatchesSeen, EMA, EMAGlobal,
					FLastGradNorm, FLastGradNormPreClip, TotalTokens, FStepStopwatch.ElapsedMilliseconds,
					DidUpdateThisStep, AccumStepThis, AccSteps, FCurrentLR);

			{$IFDEF LLMTUNNING}
			// Capture the step info in the same JSON format used by the logger
			var LStepLog := Format('{"type":"step","epoch":%d,"step":%d,"total_steps":%d,"batch_loss":%.4f,' +
				'"avg_loss":%.4f,"ema":%.4f,"ema_global":%.4f,"grad_norm":%.4f,"grad_norm_preclip":%.4f,' +
				'"tokens":%d,"time_ms":%d,"tokens_per_sec":%.1f}',
				[Epoch, BatchesSeen, NumBatches, Loss, EpochLoss / BatchesSeen, EMA, EMAGlobal, FLastGradNorm, FLastGradNormPreClip, TotalTokens, FStepStopwatch.ElapsedMilliseconds, TokensPerSec]);
			if BatchesSeen = 1 then
				FFirstStepLog := LStepLog;
			if BatchesSeen = NumBatches then
				FLastStepLog := LStepLog;
			{$ENDIF}

			AddToLog(TimeToStr(Now) + Format('> Epoch %d: ** Step %d/%d | batch loss=%.4f | avg=%.4f | EMA=%.4f | [step: %.0f tok/s | global: %.0f tok/s]',
				 [Epoch, BatchesSeen, NumBatches, Loss, (EpochLoss / BatchesSeen), EMA, TokensPerSec, GlobalTokensPerSec]));
			{$IFDEF DEBUGLOG}
			if FFullLogLevel then
				VerifyGPUStatus;
			{$ENDIF}

			FirstStepOfRun := False;

			// S9: periodic checkpoint (the last batch of the epoch is covered by the epoch checkpoint)
			if (CkptEvery > 0) and ((BatchIdx + 1) mod CkptEvery = 0) and (BatchIdx + 1 < NumBatches) then
				FCallbacks.OnCheckpoint(Epoch, BatchIdx + 1, 'periodic');

			if (FConfig.CacheClearEveryNSteps > 0) and (BatchesSeen mod FConfig.CacheClearEveryNSteps = 0) then
				FModel.TempClearAllCaches;

			// CONSERVATIVE CLEANUP: Only free cached (unused) GPU buffers after every step
			// Using Trim instead of ReleaseAllUnprotected because:
			// - Trim only frees buffers that have been explicitly returned to the pool (FAvailable)
			// - ReleaseAllUnprotected was freeing "in use" buffers that are still needed
			// - This prevents CUDA illegal address errors from premature buffer freeing
			// Protected allocations (optimizer moments, weights) remain untouched either way.
			if TCUDAContext.IsCUDAAvailable then
				TCUDAMath.ClearMemoryPool;

		end;

		FStopwatch.Stop;

		if TrainingInterrupted then
			Break;

		// Average loss over all *processed* batches in this epoch
		if BatchesSeen > 0 then
			EpochLoss := EpochLoss / BatchesSeen;

		AddToLog(Format('>> Epoch %d training complete, clearing caches...', [Epoch]));
		var ClearStart := Now;
		FModel.TempClearAllCaches;
		AddToLog(Format('[Epoch %d] Cache clear took %.1f sec', [Epoch, MilliSecondsBetween(Now, ClearStart) / 1000.0]));

		AddToLog(Format('>> Starting validation on %d samples...', [Length(ValData)]));
		var
		ValStart := Now;
		ValLoss := Validate(ValData);
		AddToLog(Format('>> Validation took %.1f sec', [MilliSecondsBetween(Now, ValStart) / 1000.0]));

		Metrics.GradL2Norm := FLastGradNorm;
		Metrics.TrainLoss := EpochLoss;
		Metrics.ValLoss := ValLoss;
		Metrics.TrainPerplexity := PerplexityFromLoss(EpochLoss);
		Metrics.ValPerplexity := PerplexityFromLoss(ValLoss);

		// Log GPU diagnostics for this epoch
		if TCUDAContext.IsCUDAAvailable then
		begin
			AddToLog('——— GPU Epoch Summary ———');
			AddToLog(TCUDAMath.GetDiagnosticReport);
		end;

		// Log gradient distribution summary for this epoch
		FModel.LogGradientDistributionSummary(Epoch, BatchesSeen);

		AddToLog(Format('Epoch %2d/%d | train xent=%.4f (ppl=%.2f) | val xent=%.4f (ppl=%.2f) | ' +
			 '||grad||=%.3f | lr=%.3e | t=%s | RAM=%.2f MiB', [Epoch, FConfig.Epochs, Metrics.TrainLoss,
			 Metrics.TrainPerplexity, Metrics.ValLoss, Metrics.ValPerplexity, Metrics.GradL2Norm, FCurrentLR,
			 FormatDuration(FStopwatch.Elapsed.TotalSeconds), GetProcessMemoryUsage]));

		// Log epoch end to training logger
		if Assigned(FTrainingLogger) then
			FTrainingLogger.LogEpochEnd(Epoch, Metrics.TrainLoss, Metrics.ValLoss, Metrics.TrainPerplexity,
				 Metrics.ValPerplexity, FStopwatch.Elapsed.TotalSeconds);

		if Assigned(FCallbacks.OnEpochEnd) then
			FCallbacks.OnEpochEnd(Epoch, EpochLoss);
		// S9: epoch done; a resume starts the next one (Epoch + 1 > Epochs means the run is complete)
		if Assigned(FCallbacks.OnCheckpoint) then
			FCallbacks.OnCheckpoint(Epoch + 1, 0, 'epoch');
		if Assigned(FCallbacks.OnValidation) then
			FCallbacks.OnValidation(EpochLoss, ValLoss);

		{$IFDEF LLMTUNNING}
		if FConfig.UseLLMOptimizer then
		begin
			var LEpochMetrics := Format('{"type":"epoch_end","epoch":%d,"train_loss":%.4f,"val_loss":%.4f,' +
				'"train_ppl":%.2f,"val_ppl":%.2f,"duration_sec":%.1f}',
				[Epoch, Metrics.TrainLoss, Metrics.ValLoss, Metrics.TrainPerplexity, Metrics.ValPerplexity, FStopwatch.Elapsed.TotalSeconds]);
			RunLLMOptimizer(Epoch, LEpochMetrics);
		end;
		{$ENDIF}

		// Check for early stopping (after validation)
		if ShouldStopEarly(Epoch, Metrics) then
		begin
			EarlyStopReason := 'early_stopping';
			Break;  // Exit epoch loop
		end;

		// LR decay (S14) is applied at the start of each epoch, after GetEpochConfig.

		if Assigned(FCallbacks.ShouldStop) and FCallbacks.ShouldStop() then
		begin
			EarlyStopReason := 'interrupted';
			AddToLog(' * Ending training loop (interrupted).');
			Break; // Break epoch loop
		end;

	end; // For Epoch

	// === GPU-RESIDENT WEIGHTS TEARDOWN ===
	// Download weights back to CPU after training
	if UseGPUResidentWeights then
	begin
		AddToLog('[GPU Weights] Downloading final weights from GPU...');
		FModel.DownloadWeightsFromGPU;
		FModel.FreeGPUWeights;
		AddToLog('[GPU Weights] ? Weights synchronized to CPU and GPU resident buffers released');
	end;

	// F1: mirror the trained FP64 masters into the FP16 storage used by exports and caches
	FModel.SyncFP16FromMaster;

	// Log training completion
	if Assigned(FTrainingLogger) then
	begin
		FTrainingLogger.LogTrainingEnd(FTotalStopwatch.Elapsed.TotalSeconds, EarlyStopReason);
		FTrainingLogger.FinalizeLog;
	end;

end;

function TPascalGPTTrainer.TrainStep(const Batch: TArray<TArray<Integer>>): Double;
begin
	Result := TrainStepInternal(Batch, True, True, 1);
end;

function TPascalGPTTrainer.TrainStepInternal(const Batch: TArray<TArray<Integer>>; const ZeroGradients,
	ApplyUpdate: Boolean; const AccumulationCount: Integer): Double;
var
	Output: TDoubleMatrix;
	AllInputs: TArray<TArray<Integer>>;
	AllTargets: TArray<TArray<Integer>>;
	FlatTargets: TArray<Integer>;
	Loss: Double;
	LossGrad: TDoubleMatrix;
	i, j, N, TotalTokens, ValidSeqs, Offset: Integer;
	Inputs, Targets: TArray<Integer>;
	SeqTokens: Integer;
	SeqLoss: Double;
	Scale: Double;
	SeqIndices: TArray<Integer>;
	SeqLengths: TArray<Integer>;
	SeqCount: Integer;
	MicroBatchSize: Integer;
	MicroBatchMaxTokens: Integer;
	MicroTokens: Integer;
	UseGPUDeviceLoss: Boolean;
	MicroBatchCount: Integer;
	MinMicroTokens: Integer;
	MaxMicroTokens: Integer;
	SumMicroTokens: Integer;
	BudgetLimitedCount: Integer;
	BudgetLimited: Boolean;
	StartPos, MicroCount, m, idx: Integer;
	procedure SortByLengthDesc(var IdxArr: TArray<Integer>; var LenArr: TArray<Integer>);
		procedure Swap(A, B: Integer);
		var
			Tmp: Integer;
		begin
			Tmp := IdxArr[A];
			IdxArr[A] := IdxArr[B];
			IdxArr[B] := Tmp;
			Tmp := LenArr[A];
			LenArr[A] := LenArr[B];
			LenArr[B] := Tmp;
		end;
		procedure QuickSort(L, R: Integer);
		var
			I, J, Pivot: Integer;
		begin
			I := L;
			J := R;
			Pivot := LenArr[(L + R) div 2];
			while I <= J do
			begin
				while LenArr[I] > Pivot do Inc(I);
				while LenArr[J] < Pivot do Dec(J);
				if I <= J then
				begin
					Swap(I, J);
					Inc(I);
					Dec(J);
				end;
			end;
			if L < J then QuickSort(L, J);
			if I < R then QuickSort(I, R);
		end;
	begin
		if Length(IdxArr) <= 1 then
			Exit;
		QuickSort(0, High(IdxArr));
	end;
	procedure ValidateInputsTokenIds(const InputsBatch: TArray<TArray<Integer>>);
	begin
		for var s := 0 to High(InputsBatch) do
		begin
			if (FSeqLen > 0) and (Length(InputsBatch[s]) > FSeqLen) then
				raise Exception.CreateFmt('Input sequence length exceeds MaxSeqLength: %d > %d', [Length(InputsBatch[s]), FSeqLen]);
			for var k := 0 to High(InputsBatch[s]) do
				if (InputsBatch[s][k] < 0) or (InputsBatch[s][k] >= FVocabSize) then
					raise Exception.CreateFmt('Input token id out of range at seq=%d idx=%d: %d (vocab=%d)', [s, k, InputsBatch[s][k], FVocabSize]);
		end;
	end;
	procedure ValidateTargetTokenIds(const TargetsFlat: TArray<Integer>);
	begin
		for var k := 0 to High(TargetsFlat) do
			if (TargetsFlat[k] <> IGNORE_INDEX) and ((TargetsFlat[k] < 0) or (TargetsFlat[k] >= FVocabSize)) then
				raise Exception.CreateFmt('Target token id out of range at idx=%d: %d (vocab=%d)', [k, TargetsFlat[k], FVocabSize]);
	end;
	function TryTrainStepGPUDevice(const Inputs: TArray<TArray<Integer>>; const Targets: TArray<Integer>;
		ScaleFactor: Double; out LossOut: Double): Boolean;
	var
		d_Logits, d_Grad: TDeviceMatrix;
		LossVal: Double;
		ScaleCombined: Single;
		ActiveElems64: Int64;
	begin
		Result := False;
		LossOut := 0.0;
		d_Logits := TDeviceMatrix.Empty;
		d_Grad := TDeviceMatrix.Empty;
		try
			try
				if not FModel.ForwardBatchForTrainingGPUDevice(Inputs, d_Logits) then
					Exit;
			except
				on E: Exception do
				begin
					if FFullLogLevel then
						AddToLog('[GPU] ForwardBatchForTrainingGPUDevice failed: ' + E.Message);
					Exit;
				end;
			end;

			try
				if not TCUDAMath.CrossEntropyLossGradGPU(d_Logits, Targets, d_Grad, LossVal) then
					Exit;
			except
				on E: Exception do
				begin
					if FFullLogLevel then
						AddToLog('[GPU] CrossEntropyLossGradGPU failed: ' + E.Message);
					Exit;
				end;
			end;

			ScaleCombined := Single(ScaleFactor);
			if FConfig.UseMixedPrecision and (FConfig.LossScaling > 1.0) then
				ScaleCombined := ScaleCombined * Single(FConfig.LossScaling);

			// Scale only the active (non-padding) part of d_Grad to avoid unnecessary work
			// and prevent 32-bit overflow from Width*Height.
			if (ScaleCombined <> 1.0) and d_Grad.IsValid then
			begin
				ActiveElems64 := Int64(Length(Targets)) * Int64(d_Grad.Width);
				try
					TCUDAMath.ScaleInplaceGPU64(d_Grad.d_Ptr, ActiveElems64, ScaleCombined);
				except
					on E: Exception do
					begin
						if FFullLogLevel then
							AddToLog('[GPU] ScaleInplaceGPU failed: ' + E.Message);
						Exit;
					end;
				end;
			end;

			try
				FModel.BackwardBatchGPUDevice(d_Grad);
			except
				on E: Exception do
				begin
					if FFullLogLevel then
						AddToLog('[GPU] BackwardBatchGPUDevice failed: ' + E.Message);
					Exit;
				end;
			end;
			LossOut := LossVal;
			Result := True;
		except
			on E: Exception do
			begin
				if FFullLogLevel then
					AddToLog('[GPU] TrainStepGPUDevice failed: ' + E.Message);
				Result := False;
			end;
		end;
		if d_Logits.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Logits);
		if d_Grad.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Grad);
	end;
begin
	if ZeroGradients then
		FModel.ZeroGradients;
	Loss := 0.0;

	// Count valid sequences and total tokens
	TotalTokens := 0;
	ValidSeqs := 0;
	for i := 0 to High(Batch) do
	begin
		N := Length(Batch[i]);
		if N >= 2 then
		begin
			Inc(TotalTokens, N - 1);
			Inc(ValidSeqs);
		end;
	end;

	if TotalTokens = 0 then
	begin
		Result := 0.0;
		Exit;
	end;
	UseGPUDeviceLoss := FConfig.UseGPUTraining and FConfig.UseGPULoss and TCUDAContext.IsCUDAAvailable;

	if FConfig.UseTrueBatch then
	begin
		MicroBatchSize := FConfig.MicroBatchSize;
		MicroBatchMaxTokens := FConfig.MicroBatchMaxTokens;
		if (MicroBatchSize <= 1) or (not FConfig.IsolateBatchAttention) then
		begin
			if (MicroBatchSize > 1) and (not FConfig.IsolateBatchAttention) then
				AddToLog('[TrueBatch] MicroBatchSize > 1 requires IsolateBatchAttention; using per-sequence path.');

			// Per-sequence path (exact, minimal padding)
			for i := 0 to High(Batch) do
			begin
				N := Length(Batch[i]);
				if N < 2 then
					Continue;

				SeqTokens := N - 1;
				Inputs := Copy(Batch[i], 0, SeqTokens);
				Targets := Copy(Batch[i], 1, SeqTokens);
				ValidateInputsTokenIds(TArray<TArray<Integer>>.Create(Inputs));
				ValidateTargetTokenIds(Targets);

				if UseGPUDeviceLoss and TryTrainStepGPUDevice(TArray<TArray<Integer>>.Create(Inputs), Targets,
					SeqTokens / TotalTokens, SeqLoss) then
				begin
					Loss := Loss + (SeqLoss * SeqTokens);
				end
				else
				begin
					if FConfig.UseGPUTraining and TCUDAContext.IsCUDAAvailable then
						Output := FModel.ForwardBatchForTrainingGPU(TArray<TArray<Integer>>.Create(Inputs))
					else
						Output := FModel.ForwardBatchForTraining(TArray<TArray<Integer>>.Create(Inputs));
					try
						SeqLoss := ComputeLoss(Output, Targets);
						Loss := Loss + (SeqLoss * SeqTokens);

						LossGrad := ComputeLossGradient(Output, Targets);
						try
							if TotalTokens > 0 then
							begin
								Scale := SeqTokens / TotalTokens;
								LossGrad.ScaleInPlace(Scale);
							end;
							
							// Apply loss scaling for mixed precision training
							if FConfig.UseMixedPrecision and (FConfig.LossScaling > 1.0) then
								LossGrad.ScaleInPlace(FConfig.LossScaling);

							if FConfig.UseGPUTraining and TCUDAContext.IsCUDAAvailable then
								FModel.BackwardBatchGPU(LossGrad)
							else
								FModel.BackwardBatch(LossGrad);
						finally
							LossGrad.Free;
						end;
					finally
						Output.Free;
					end;
				end;

				FModel.ClearTrainingBatch;
				if TCUDAContext.IsCUDAAvailable then
					TCUDAMath.ClearMemoryPool;
			end;
		end
		else
		begin
			// Microbatch path: group sequences by length to reduce padding
			SeqCount := ValidSeqs;
			SetLength(SeqIndices, SeqCount);
			SetLength(SeqLengths, SeqCount);
			j := 0;
			for i := 0 to High(Batch) do
			begin
				N := Length(Batch[i]);
				if N >= 2 then
				begin
					SeqIndices[j] := i;
					SeqLengths[j] := N;
					Inc(j);
				end;
			end;

			if SeqCount > 1 then
				SortByLengthDesc(SeqIndices, SeqLengths);

			StartPos := 0;
			MicroBatchCount := 0;
			SumMicroTokens := 0;
			MinMicroTokens := MaxInt;
			MaxMicroTokens := 0;
			BudgetLimitedCount := 0;
			while StartPos < SeqCount do
			begin
				BudgetLimited := False;
				// Determine microbatch size by token budget (if set) and MicroBatchSize cap
				MicroTokens := 0;
				MicroCount := 0;
				while (StartPos + MicroCount < SeqCount) and ((MicroBatchSize <= 0) or (MicroCount < MicroBatchSize)) do
				begin
					N := SeqLengths[StartPos + MicroCount];
					if (MicroCount > 0) and (MicroBatchMaxTokens > 0) and
						(MicroTokens + (N - 1) > MicroBatchMaxTokens) then
					begin
						BudgetLimited := True;
						Break;
					end;
					Inc(MicroTokens, N - 1);
					Inc(MicroCount);
				end;
				if MicroCount = 0 then
				begin
					MicroCount := 1;
					N := SeqLengths[StartPos];
					MicroTokens := Max(0, N - 1);
				end;

				SetLength(AllInputs, MicroCount);
				SetLength(AllTargets, MicroCount);
				MicroTokens := 0;

				for m := 0 to MicroCount - 1 do
				begin
					idx := SeqIndices[StartPos + m];
					N := SeqLengths[StartPos + m];
					AllInputs[m] := Copy(Batch[idx], 0, N - 1);
					AllTargets[m] := Copy(Batch[idx], 1, N - 1);
					Inc(MicroTokens, N - 1);
				end;
				Inc(MicroBatchCount);
				Inc(SumMicroTokens, MicroTokens);
				if MicroTokens < MinMicroTokens then MinMicroTokens := MicroTokens;
				if MicroTokens > MaxMicroTokens then MaxMicroTokens := MicroTokens;
				if BudgetLimited then Inc(BudgetLimitedCount);

				// F3: targets in the padded logits layout (row m*MaxLen + j)
				N := 0;
				for m := 0 to MicroCount - 1 do
					N := Max(N, Length(AllInputs[m]));
				FlatTargets := BuildPaddedBatchTargets(AllTargets, N);
				ValidateInputsTokenIds(AllInputs);
				ValidateTargetTokenIds(FlatTargets);

				if UseGPUDeviceLoss and TryTrainStepGPUDevice(AllInputs, FlatTargets,
					MicroTokens / TotalTokens, SeqLoss) then
				begin
					Loss := Loss + (SeqLoss * MicroTokens);
				end
				else
				begin
					if FConfig.UseGPUTraining and TCUDAContext.IsCUDAAvailable then
						Output := FModel.ForwardBatchForTrainingGPU(AllInputs)
					else
						Output := FModel.ForwardBatchForTraining(AllInputs);
					try
						SeqLoss := ComputeLoss(Output, FlatTargets);
						Loss := Loss + (SeqLoss * MicroTokens);

						LossGrad := ComputeLossGradient(Output, FlatTargets);
						try
							if TotalTokens > 0 then
							begin
								Scale := MicroTokens / TotalTokens;
								LossGrad.ScaleInPlace(Scale);
							end;

							// Apply loss scaling for mixed precision training (symmetry with per-sequence path)
							if FConfig.UseMixedPrecision and (FConfig.LossScaling > 1.0) then
								LossGrad.ScaleInPlace(FConfig.LossScaling);

							if FConfig.UseGPUTraining and TCUDAContext.IsCUDAAvailable then
								FModel.BackwardBatchGPU(LossGrad)
							else
								FModel.BackwardBatch(LossGrad);
						finally
							LossGrad.Free;
						end;
					finally
						Output.Free;
					end;
				end;

				FModel.ClearTrainingBatch;
				Inc(StartPos, MicroCount);
				if TCUDAContext.IsCUDAAvailable then
					TCUDAMath.ClearMemoryPool;
			end;
			{$ifdef DEBUGLOG}
			if MicroBatchMaxTokens > 0 then
				AddToLog(Format('  [MicroBatch] count=%d avg=%.1f tokens (min=%d max=%d) budget_hits=%d',
					[MicroBatchCount, SumMicroTokens / Max(1, MicroBatchCount), MinMicroTokens, MaxMicroTokens, BudgetLimitedCount]));
			{$endif}
		end;

		Loss := Loss / Max(1, TotalTokens);

		// === MIXED PRECISION: Unscale gradients BEFORE clipping ===
		// When using mixed precision, gradients are scaled during backward pass
		// to prevent underflow. We must unscale them before clipping to ensure
		// the clip threshold is applied correctly.
		if FConfig.UseMixedPrecision and (FConfig.LossScaling > 1.0) then
			TVRAMOptimizationHelper.UnscaleGradients(FModel, FConfig.LossScaling);

		if ApplyUpdate then
		begin
			// Average accumulated gradients across multiple TrainStep calls (GradientAccumulationSteps).
			if AccumulationCount > 1 then
				FModel.ScaleGradients(1.0 / AccumulationCount);

			// Get gradient norm BEFORE clipping
			var
			GradNormBeforeClip := FModel.GetGlobalGradL2Norm;

			// Apply clipping
			if FConfig.GradientClipNorm > 0 then
			begin
				ClipGradients(FConfig.GradientClipNorm);
				// Get gradient norm AFTER clipping
				var
				GradNormAfterClip := FModel.GetGlobalGradL2Norm;

				FLastGradNorm := GradNormAfterClip;
				FLastGradNormPreClip := GradNormBeforeClip;
			end
			else
			begin
				FLastGradNorm := GradNormBeforeClip;
				FLastGradNormPreClip := GradNormBeforeClip;
			end;

			UpdateWeights;
		end
		else
		begin
			// Even when we don't step the optimizer yet, keep metrics up-to-date for logging.
			var
			GradNormNoUpdate := FModel.GetGlobalGradL2Norm;
			FLastGradNorm := GradNormNoUpdate;
			FLastGradNormPreClip := GradNormNoUpdate;
		end;

		// Clear training batch state after processing all microbatches
		FModel.ClearTrainingBatch;

		Result := Loss;
		Exit;
	end;

	// Prepare all inputs and targets
	SetLength(AllInputs, ValidSeqs);
	SetLength(AllTargets, ValidSeqs);
	SetLength(FlatTargets, TotalTokens);
	
	j := 0;
	Offset := 0;
	for i := 0 to High(Batch) do
	begin
		N := Length(Batch[i]);
		if N >= 2 then
		begin
			AllInputs[j] := Copy(Batch[i], 0, N - 1);
			AllTargets[j] := Copy(Batch[i], 1, N - 1);
			// Flatten targets for single loss computation
			Move(AllTargets[j][0], FlatTargets[Offset], (N - 1) * SizeOf(Integer));
			Inc(Offset, N - 1);
			Inc(j);
		end;
	end;
	// F3: the logits of a multi-sequence batch are padded (row i*MaxLen + j); packed targets
	// scored target t against row t, i.e. mostly against the wrong sequence/position.
	if ValidSeqs > 1 then
	begin
		N := 0;
		for j := 0 to High(AllInputs) do
			N := Max(N, Length(AllInputs[j]));
		FlatTargets := BuildPaddedBatchTargets(AllTargets, N);
	end;
	ValidateInputsTokenIds(AllInputs);
	ValidateTargetTokenIds(FlatTargets);

	if UseGPUDeviceLoss and TryTrainStepGPUDevice(AllInputs, FlatTargets, 1.0, Loss) then
	begin
		// Loss already averaged by GPU kernel
	end
	else
	begin
		// Single forward pass for entire batch
		if FConfig.UseGPUTraining and TCUDAContext.IsCUDAAvailable then
			Output := FModel.ForwardBatchForTrainingGPU(AllInputs)
		else
			Output := FModel.ForwardBatchForTraining(AllInputs);
		try
			// Compute loss for entire batch output
			Loss := ComputeLoss(Output, FlatTargets);

			// Compute gradients for entire batch
			LossGrad := ComputeLossGradient(Output, FlatTargets);
			try
				// Apply loss scaling for mixed precision training (kept symmetric with UnscaleGradients below)
				if FConfig.UseMixedPrecision and (FConfig.LossScaling > 1.0) then
					LossGrad.ScaleInPlace(FConfig.LossScaling);

				// Single backward pass for entire batch
				if FConfig.UseGPUTraining and TCUDAContext.IsCUDAAvailable then
					FModel.BackwardBatchGPU(LossGrad)
				else
					FModel.BackwardBatch(LossGrad);
			finally
				LossGrad.Free;
			end;
		finally
			Output.Free;
		end;
	end;

	// Loss is already averaged by ComputeLoss
	// Gradients are already normalized by ComputeLossGradient (no batch scaling needed)

	// Mixed precision: unscale gradients BEFORE clipping and optimizer step.
	if FConfig.UseMixedPrecision and (FConfig.LossScaling > 1.0) then
		TVRAMOptimizationHelper.UnscaleGradients(FModel, FConfig.LossScaling);

	if ApplyUpdate then
	begin
		// Average accumulated gradients across multiple TrainStep calls (GradientAccumulationSteps).
		if AccumulationCount > 1 then
			FModel.ScaleGradients(1.0 / AccumulationCount);

		// Get gradient norm BEFORE clipping
		var
		GradNormBeforeClip := FModel.GetGlobalGradL2Norm;

		// Apply clipping
		if FConfig.GradientClipNorm > 0 then
		begin
			ClipGradients(FConfig.GradientClipNorm);
			// Get gradient norm AFTER clipping
			var
			GradNormAfterClip := FModel.GetGlobalGradL2Norm;

			FLastGradNorm := GradNormAfterClip;
			FLastGradNormPreClip := GradNormBeforeClip;
		end
		else
		begin
			FLastGradNorm := GradNormBeforeClip;
			FLastGradNormPreClip := GradNormBeforeClip;
		end;

		// Update weights
		UpdateWeights;
	end
	else
	begin
		// Even when we don't step the optimizer yet, keep metrics up-to-date for logging.
		var
		GradNormNoUpdate := FModel.GetGlobalGradL2Norm;
		FLastGradNorm := GradNormNoUpdate;
		FLastGradNormPreClip := GradNormNoUpdate;
	end;

	// Clear only the batch training data (not GPU memory pool)
	// FLastInputBatch accumulates during training and must be cleared after
	// each backward pass. We do NOT call TempClearAllCaches here because
	// it would free the entire GPU memory pool, defeating buffer reuse and
	// causing fragmentation that makes OOM more likely.
	FModel.ClearTrainingBatch;

	Result := Loss;
end;

function TPascalGPTTrainer.Validate(const ValData: TArray < TArray < Integer >> ): Double;
var
	Output: TDoubleMatrix;
	Targets: TArray<Integer>;
	TotalLoss: Double;
	TotalTokens: Integer;
	i, N: Integer;
	InputTokens: TArray<Integer>;
	SeqTokens: Integer;
	SeqLoss: Double;
	PrevDropout: Double;
	SampleCount: Integer;
	UseGPUVal: Boolean;
begin
	TotalLoss := 0.0;
	TotalTokens := 0;
	SampleCount := 0;
	UseGPUVal := FConfig.UseGPUTraining and FConfig.UseGPULoss and TCUDAContext.IsCUDAAvailable;

	PrevDropout := FCurrentDropout;
	try
		// Disable dropout during validation
		AddToLog(Format('>> Validation: Dropout set to 0.0 (was %.6f)', [PrevDropout]));
		FModel.SetDropoutRate(0.0);

		// Ensure a clean state before validation
		FModel.TempClearAllCaches;

		for i := 0 to High(ValData) do
		begin
			N := Length(ValData[i]);
			if N < 2 then
				Continue;

			SeqTokens := N - 1;
			InputTokens := Copy(ValData[i], 0, SeqTokens);
			Targets := Copy(ValData[i], 1, SeqTokens);

			if UseGPUVal then
			begin
				var d_Logits := TDeviceMatrix.Empty;
				var d_Grad := TDeviceMatrix.Empty;
				var LossGPU: Double := 0.0;
				try
					if FModel.ForwardBatchForTrainingGPUDevice(TArray<TArray<Integer>>.Create(InputTokens), d_Logits) and
						TCUDAMath.CrossEntropyLossGradGPU(d_Logits, Targets, d_Grad, LossGPU) then
					begin
						TotalLoss := TotalLoss + (LossGPU * SeqTokens);
						Inc(TotalTokens, SeqTokens);

						{$IFDEF DEBUGLOG}
						if FFullLogLevel and (SampleCount < 5) then
						begin
							Inc(SampleCount);
							AddToLog(Format('  [ValSample %d] seq_len=%d loss=%.6f', [SampleCount, SeqTokens, LossGPU]));
						end;
						{$ENDIF}
					end
					else
					begin
						// Fallback to CPU if GPU validation fails
						Output := FModel.ForwardWithTokens(InputTokens);
						try
							SeqLoss := ComputeLoss(Output, Targets);
							TotalLoss := TotalLoss + (SeqLoss * SeqTokens);
							Inc(TotalTokens, SeqTokens);
						finally
							Output.Free;
						end;
					end;
				finally
					if d_Logits.IsValid then
						TCUDAMath.FreeDeviceMatrix(d_Logits);
					if d_Grad.IsValid then
						TCUDAMath.FreeDeviceMatrix(d_Grad);
					FModel.ClearTrainingBatch;
				end;
			end
			else
			begin
				Output := FModel.ForwardWithTokens(InputTokens);
				try
					SeqLoss := ComputeLoss(Output, Targets);
					TotalLoss := TotalLoss + (SeqLoss * SeqTokens);
					Inc(TotalTokens, SeqTokens);
				finally
					Output.Free;
				end;
			end;
		end;

		Result := TotalLoss / Max(1, TotalTokens);
	finally
		// Restore dropout and clear caches
		FModel.SetDropoutRate(PrevDropout);

		// Explicitly clear all forward-pass caches (Attention, FeedForward, LayerNorms)
		// so the memory is released immediately instead of waiting for the next forward pass.
		FModel.TempClearAllCaches;
	end;
end;

procedure TPascalGPTTrainer.AddToLog(const AText: string; Display: Boolean = true);
begin
	if Display then
		Writeln(AText);
	if Assigned(Logger) then
		Logger.Add(AText);
end;

procedure TPascalGPTTrainer.ValidateWeightUpdate;
var
	Tensor: TTrainableTensor;
	WeightNorm, GradNorm, ChangeRatio: Double;
	ChangesMade: Integer;
	i: Integer;
begin
	AddToLog('=== Weight Update Validation ===');
	ChangesMade := 0;

	// Check first 5 tensors
	for i := 0 to Min(4, Length(FModel.TrainableTensors) - 1) do
	begin
		Tensor := FModel.TrainableTensors[i];

		if Assigned(Tensor.Weight) and Assigned(Tensor.Grad) then
		begin
			WeightNorm := Tensor.Weight.ElementwiseNorm2;
			GradNorm := Tensor.Grad.ElementwiseNorm2;

			if GradNorm > 0 then
				ChangeRatio := (FCurrentLR * GradNorm) / Max(1E-8, WeightNorm)
			else
				ChangeRatio := 0;

			AddToLog(Format('  %s:', [Tensor.Name]));
			AddToLog(Format('    ||W|| = %.6f', [WeightNorm]));
			AddToLog(Format('    ||Grad|| = %.6f', [GradNorm]));
			AddToLog(Format('    Expected change: %.6e (%.4f%% of weight)', [FCurrentLR * GradNorm, ChangeRatio * 100]));

			if ChangeRatio > 1E-6 then
				Inc(ChangesMade)
			else
				AddToLog('    WARNING: Change too small - weights effectively frozen!');
		end;
	end;
	AddToLog(Format('  %d/%d examined weights showed significant updates.',
		[ChangesMade, Min(5, Length(FModel.TrainableTensors))]));
	AddToLog('================================');
end;

{$IFDEF LLMTUNNING}
function ExtractFirstJSONObject(const Source: string; out JsonObjectText: string): Boolean;
var
	I, StartPos, Depth: Integer;
	C: Char;
	InString, Escaped: Boolean;
begin
	Result := False;
	JsonObjectText := '';
	StartPos := 0;
	Depth := 0;
	InString := False;
	Escaped := False;

	for I := 1 to Length(Source) do
	begin
		C := Source[I];

		if StartPos = 0 then
		begin
			if C = '{' then
			begin
				StartPos := I;
				Depth := 1;
			end;
			Continue;
		end;

		if InString then
		begin
			if Escaped then
				Escaped := False
			else if C = '\' then
				Escaped := True
			else if C = '"' then
				InString := False;
			Continue;
		end;

		case C of
			'"':
				InString := True;
			'{':
				Inc(Depth);
			'}':
				begin
					Dec(Depth);
					if Depth = 0 then
					begin
						JsonObjectText := Copy(Source, StartPos, I - StartPos + 1);
						Exit(True);
					end;
				end;
		end;
	end;
end;

function TryReadJSONDouble(const Obj: TJSONObject; const Name: string; out Value: Double): Boolean;
var
	JSONValue: TJSONValue;
	FormatSettings: TFormatSettings;
begin
	Result := False;
	Value := 0.0;
	if not Assigned(Obj) then
		Exit;

	JSONValue := Obj.GetValue(Name);
	if not Assigned(JSONValue) then
		Exit;

	if JSONValue is TJSONNumber then
	begin
		Value := TJSONNumber(JSONValue).AsDouble;
		Exit(True);
	end;

	if JSONValue is TJSONString then
	begin
		FormatSettings := TFormatSettings.Create;
		FormatSettings.DecimalSeparator := '.';
		Result := TryStrToFloat(TJSONString(JSONValue).Value.Trim, Value, FormatSettings);
	end;
end;

function TryReadJSONInteger(const Obj: TJSONObject; const Name: string; out Value: Integer): Boolean;
var
	JSONValue: TJSONValue;
	NumberValue: Double;
	FormatSettings: TFormatSettings;
	ParsedInt: Int64;
begin
	Result := False;
	Value := 0;
	if not Assigned(Obj) then
		Exit;

	JSONValue := Obj.GetValue(Name);
	if not Assigned(JSONValue) then
		Exit;

	if JSONValue is TJSONNumber then
	begin
		NumberValue := TJSONNumber(JSONValue).AsDouble;
		ParsedInt := Round(NumberValue);
		if SameValue(NumberValue, ParsedInt, 1E-9) and InRange(ParsedInt, Low(Integer), High(Integer)) then
		begin
			Value := Integer(ParsedInt);
			Exit(True);
		end;
		Exit(False);
	end;

	if JSONValue is TJSONString then
	begin
		FormatSettings := TFormatSettings.Create;
		FormatSettings.DecimalSeparator := '.';
		if TryStrToInt(TJSONString(JSONValue).Value.Trim, Value) then
			Exit(True);

		if TryStrToFloat(TJSONString(JSONValue).Value.Trim, NumberValue, FormatSettings) then
		begin
			ParsedInt := Round(NumberValue);
			if SameValue(NumberValue, ParsedInt, 1E-9) and InRange(ParsedInt, Low(Integer), High(Integer)) then
			begin
				Value := Integer(ParsedInt);
				Exit(True);
			end;
		end;
	end;
end;

function TryParseLLMHyperparameterUpdate(
	const RawResponse: string;
	out SanitizedJson: string;
	out Proposed: TLLMHyperparameterProposal;
	out ErrorMessage: string): Boolean;
var
	RootValue, NotesValue, TrainingValue: TJSONValue;
	RootObj, TrainingObj: TJSONObject;
	Temp: String;
begin
	Result := False;
	Proposed := Default(TLLMHyperparameterProposal);
	ErrorMessage := '';
	Temp := Trim(RawResponse);

	if Temp = '' then
	begin
		ErrorMessage := 'Empty response.';
		Exit;
	end;

	if not ExtractFirstJSONObject(Temp, SanitizedJson) then
	begin
		ErrorMessage := 'No JSON object found in response.';
		Exit;
	end;

	RootValue := TJSONObject.ParseJSONValue(SanitizedJson);
	try
		if not (RootValue is TJSONObject) then
		begin
			ErrorMessage := 'Parsed JSON is not an object.';
			Exit;
		end;

		RootObj := TJSONObject(RootValue);
		NotesValue := RootObj.GetValue('Notes');
		if NotesValue is TJSONString then
			Proposed.Notes := TJSONString(NotesValue).Value
		else if Assigned(NotesValue) then
			Proposed.Notes := NotesValue.Value;

		TrainingValue := RootObj.GetValue('Training');
		if TrainingValue is TJSONObject then
		begin
			TrainingObj := TJSONObject(TrainingValue);
			Proposed.HasLearningRate := TryReadJSONDouble(TrainingObj, 'LearningRate', Proposed.LearningRate);
			Proposed.HasGradientClipNorm := TryReadJSONDouble(TrainingObj, 'GradientClipNorm', Proposed.GradientClipNorm);
			Proposed.HasDropout := TryReadJSONDouble(TrainingObj, 'Dropout', Proposed.Dropout);
			if not Proposed.HasDropout then
				Proposed.HasDropout := TryReadJSONDouble(TrainingObj, 'DropoutRate', Proposed.Dropout);
			Proposed.HasWeightDecay := TryReadJSONDouble(TrainingObj, 'WeightDecay', Proposed.WeightDecay);
			Proposed.HasGradientAccumulationSteps := TryReadJSONInteger(TrainingObj, 'GradientAccumulationSteps', Proposed.GradientAccumulationSteps);
			Proposed.HasMicroBatchSize := TryReadJSONInteger(TrainingObj, 'MicroBatchSize', Proposed.MicroBatchSize);
			Proposed.HasMicroBatchMaxTokens := TryReadJSONInteger(TrainingObj, 'MicroBatchMaxTokens', Proposed.MicroBatchMaxTokens);
			Proposed.HasLossScaling := TryReadJSONDouble(TrainingObj, 'LossScaling', Proposed.LossScaling);
		end;

		Result := True;
	finally
		RootValue.Free;
	end;
end;

// Note: We could question user if he agrees with the proposed hyperparamateres before applying
// This could be parameter in General "AutoApplyLLMProposedParams": true/false
//
procedure TPascalGPTTrainer.ApplyProposedHyperparameters(HyperparameterProposal: TLLMHyperparameterProposal);
begin
	if HyperparameterProposal.Notes <> '' then
					AddToLog('[LLM Tuning] Notes: ' + HyperparameterProposal.Notes);

	 if HyperparameterProposal.HasLearningRate then
	 begin
			FConfig.LearningRate := HyperparameterProposal.LearningRate;
			AddToLog(Format('[LLM Tuning] Proposed Training.LearningRate = %.8f (applied)', [HyperparameterProposal.LearningRate]));
	 end;
	 if HyperparameterProposal.HasLossScaling then
	 begin
		 FConfig.LossScaling := HyperparameterProposal.LossScaling;
		 AddToLog(Format('[LLM Tuning] Proposed Training.LossScaling = %.8f (applied)', [HyperparameterProposal.LossScaling]));
	 end;
	 if HyperparameterProposal.HasGradientClipNorm then
	 begin
		 FConfig.GradientClipNorm := HyperparameterProposal.GradientClipNorm;
		 AddToLog(Format('[LLM Tuning] Proposed Training.GradientClipNorm = %.8f (applied)', [HyperparameterProposal.GradientClipNorm]));
	 end;
 	 if HyperparameterProposal.HasDropout then
 	 begin
		 FConfig.DropoutRate := HyperparameterProposal.Dropout;
		 FCurrentDropout := HyperparameterProposal.Dropout;
		 FModel.SetDropoutRate(HyperparameterProposal.Dropout);
		 AddToLog(Format('[LLM Tuning] Proposed Training.Dropout = %.8f (applied)', [HyperparameterProposal.Dropout]));
 	 end;
	 if HyperparameterProposal.HasWeightDecay then
	 begin
		 FConfig.WeightDecay := HyperparameterProposal.WeightDecay;
		 AddToLog(Format('[LLM Tuning] Proposed Training.WeightDecay = %.8f (applied)', [HyperparameterProposal.WeightDecay]));
	 end;
	 if HyperparameterProposal.HasGradientAccumulationSteps then
	 begin
		 FConfig.GradientAccumulationSteps := HyperparameterProposal.GradientAccumulationSteps;
		 AddToLog(Format('[LLM Tuning] Proposed Training.GradientAccumulationSteps = %d (applied)', [HyperparameterProposal.GradientAccumulationSteps]));
	 end;
	 if HyperparameterProposal.HasMicroBatchSize then
	 begin
		 FConfig.MicroBatchSize := HyperparameterProposal.MicroBatchSize;
				 AddToLog(Format('[LLM Tuning] Proposed Training.MicroBatchSize = %d (applied)', [HyperparameterProposal.MicroBatchSize]));
	 end;
	 if HyperparameterProposal.HasMicroBatchMaxTokens then
	 begin
		 FConfig.MicroBatchMaxTokens := HyperparameterProposal.MicroBatchMaxTokens;
		 AddToLog(Format('[LLM Tuning] Proposed Training.MicroBatchMaxTokens = %d (applied)', [HyperparameterProposal.MicroBatchMaxTokens]));
	 end;
end;

procedure TPascalGPTTrainer.RunLLMOptimizer(Epoch: Integer; const EpochMetrics: string);
var
	Prompt, JsonResponse: string;
	ProposedUpdate: TLLMHyperparameterProposal;
	SanitizedJson, ParseError: string;
begin
	if not Assigned(FCallbacks.OnLLMOptimize) then
		Exit;

	// Construct the prompt gathering Epoch metrics
	Prompt := '{' + sLineBreak +
		'  "ModelConfig": {' + sLineBreak +
		'    "LearningRate": ' + FloatToStrF(FCurrentLR, ffFixed, 7, 6) + ',' + sLineBreak +
		'    "Dropout": ' + FloatToStr(FCurrentDropout) + ',' + sLineBreak +
		'    "GradientClipNorm": ' + FloatToStr(FConfig.GradientClipNorm) + ',' + sLineBreak +
		'    "MicroBatchSize": ' + IntToStr(FConfig.MicroBatchSize) + ',' + sLineBreak +
		'    "GradientAccumulationSteps": ' + IntToStr(FConfig.GradientAccumulationSteps) + sLineBreak +
		'  },' + sLineBreak +
		'  "Metrics": {' + sLineBreak +
		'    "Epoch": ' + IntToStr(Epoch) + ',' + sLineBreak +
		'    "FirstStep": ' + FFirstStepLog + ',' + sLineBreak +
		'    "LastStep": ' + FLastStepLog + ',' + sLineBreak +
		'    "EpochResult": ' + EpochMetrics + sLineBreak +
		'  }' + sLineBreak +
		'}';

	try
		// the GUI or wrapper will intercept this, perform the Writeln, and return an empty or dummy string
		JsonResponse := FCallbacks.OnLLMOptimize(Prompt);

		if Trim(JsonResponse) <> '' then
		begin
			if TryParseLLMHyperparameterUpdate(JsonResponse, SanitizedJson, ProposedUpdate, ParseError) then
			begin
				AddToLog('[LLM Tuning] Received hyperparameter update response:');
				AddToLog(SanitizedJson);
				ApplyProposedHyperparameters(ProposedUpdate);
			end
			else
			begin
				AddToLog('[LLM Tuning] Could not parse response JSON: ' + ParseError);
				AddToLog(JsonResponse);
			end;
			AddToLog('*******');
		end;
	except
		on E: Exception do
			AddToLog('[LLM Tuning] Error during optimization callback: ' + E.Message);
	end;
end;
{$ENDIF}

end.
