{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	Dataset management for PascalGPT

	# PascalGPT.Types v0.11.2  API: 2025-11-14

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(rows, cols). Source:	https://github.com/mikerabat/mrmath/wiki
	===============================================================================
	}

(* Reference values for Dimension:

	Monitor:
	- If loss doesn't decrease → increase dimension
	- If overfit quickly → decrease dimension
	- If out of memory → decrease SeqLength first
	- BPE generally creates more tokens than when the language is not English, consider SeqLength 20-30% larger

*)
unit PascalGPT.Types;

interface

uses
	System.Classes,
	System.SysUtils,
	System.Generics.Collections,
	System.Generics.Defaults,
	System.Hash,
	System.IOUtils,
	Matrix;

type
	TLogProc = reference to procedure(const Msg: string);

type
	TUniformInit = (uiXavier, uiTorchEmbedding, uiKaiming);
	TWeightInitMethod = (wimXavier, wimHe, wimTorchEmbedding);
	TDatabaseType = (dtWordsFrequency, dtTokens, dtEmbeddings);
	TActivationType = (actReLU = 0, actGELU = 1, actSwish = 2, actLeakyReLU = 3, actELU = 4, actSELU = 5);
	TBroadcastAxis = (baNone = 0, baRow = 1, baColumn = 2);
	TSpecialToken = (stPAD = 256,	stUNK = 257, stBOS = 258,	stEOS = 259);
	TSequenceMode = (smTruncate, smChunk, smPacked); // Dataset chunking mode
	TPoolingStrategy = (psMean, psLastToken, psclsToken); // Pooling strategy for sentence embeddings

	TTrainingObjective = (
		toFullModel,       // Default: complete pipeline with safetensors export
		toTokenizerOnly,   // Stop after vocab + merges export
		toEmbeddingsOnly,  // Stop after embeddings export (no Transformer)
		toFineTune,        // Same as FullModel but starts from pretrained weights
		toSentenceEmbeddings // Contrastive learning (SimCSE/InfoNCE)
	);

// for .safetensors
type
	PDoubleArray = ^TDoubleArray;
	TDoubleArray = array [0 .. MaxInt div SizeOf(Double) - 1] of Double;
	PSingleArray = ^TSingleArray;
	TSingleArray = array [0 .. MaxInt div SizeOf(Single) - 1] of Single;
	PInt32Array = ^TInt32Array;
	TInt32Array = array [0 .. MaxInt div SizeOf(Integer) - 1] of Integer;
	PInt16Array = ^TInt16Array;
	TInt16Array = array [0 .. MaxInt div SizeOf(SmallInt) - 1] of SmallInt;
	PInt8Array = ^TInt8Array;
	TInt8Array = array [0 .. MaxInt div SizeOf(ShortInt) - 1] of ShortInt;
	PUInt8Array = ^TUInt8Array;
	TUInt8Array = array [0 .. MaxInt div SizeOf(Byte) - 1] of Byte;
	PBoolArray = ^TBoolArray;
	TBoolArray = array [0 .. MaxInt div SizeOf(Byte) - 1] of Byte; // 1 byte per bool
	TDType = (dtF32 = 0, dtF16 = 1, dtBF16 = 2, dtF64 = 3, dtI64 = 4, dtI32 = 5, dtI16 = 6, dtI8 = 7, dtU8 = 8,
		 dtBOOL = 9);

// for CUDA
type
	TCUresult = Integer;
	TCUdevice = Integer;
	TCUcontext = Pointer;
	TCUmodule = Pointer;
	TCUfunction = Pointer;
	TCUdeviceptr = UInt64;
	SIZE_T = NativeUInt;

const
	// Constants for calculating VocabSize
	MIN_BPE_VOCABSIZE = 200;
	MAX_BPE_VOCABSIZE = 50000;
	MIN_BPE_TOTAL_WORDS = 1000;
	HIDDEN_DIM_MULTIPLIER = 4; // Typical expansion factor for the Feed-Forward Network (FFN)
	PASCALGPT_RAW_EXT = '.db';
	WORDSFREQUENCY_DB = 'words_frequency.db';
	EMBEDDINGS_DB = 'embeddings.db';
	TOKENIZATION_DB = 'tokenization.db';
	//
	IGNORE_INDEX = -100; // Target value to ignore in loss calculation
	//
	UseOptimizerAdamW = true;
	UseOptimizerAdam = false;
	//
	EPSILON = 1E-8;  // Maybe we should rely on TDoubleHelper.Epsilon (SysUtils)
	ALPHA = 1.6732632423543772848170429916717;
	LAMBDA = 1.0507009873554804934193349852946;
	//
	// TDType -> sufix map
	CDTypeSuffix: array [TDType] of string = ('f32', // dtF32
		 'f16', // dtF16
		 'bf16', // dtBF16
		 'f64', // dtF64
		 'i64', // dtI64
		 'i32', // dtI32
		 'i16', // dtI16
		 'i8', // dtI8
		 'u8', // dtU8
		 'bool' // dtBool
		 );
	CDTypeVerbose: array [TDType] of string = ('float32', 'float16', 'bfloat16', 'float64', 'int64', 'int32', 'int16',
		 'int8', 'uint8', 'bool');

type
	// Helper record to hold information about a single tensor for saving
	TTensorInfo = record
		Name: string; // e.g., 'model.layers.0.attention.query.weight'
		Data: Pointer; // Pointer to the raw data of the TDoubleMatrix
		MatrixAddr: Pointer;
		Shape: TArray<Integer>; // e.g., [EmbedDim, EmbedDim]
		Dtype: TDType; // e.g., 'F64' for TDoubleMatrix
		DataSize: Int64; // Total size in bytes of the tensor data
		OwnerRef: Pointer;
		LineWidth: Integer;
	end;

	TTrainableTensor = record
		Name: string;
		Weight: TDoubleMatrix;         // CPU-resident weights (Double precision)
		Grad: TDoubleMatrix;           // CPU-resident gradients (Double precision)
		
		// GPU state management for resident weights
		d_Weight: TCUdeviceptr;        // GPU-resident weight buffer (Float32)
		d_Grad: TCUdeviceptr;          // GPU-resident gradient buffer (Float32)
		WeightSize: SIZE_T;            // Cached total size in bytes (Float32)
		IsOnGPU: Boolean;              // True if weight is uploaded to GPU
		GradIsOnGPU: Boolean;          // True if gradient is uploaded to GPU
		IsCPUDirty: Boolean;           // True if GPU weights updated but CPU copy is stale
	end;

	TWordFrequency = record // Word frequency tracking for BPE preparation
		Word: string;
		Frequency: Integer;
	end;

	TCorpusAnalysisResult = record
		BetaValue: Double;
		Classification: string;
		Description: string;
	end;

	TActivationTypeHelper = record helper for TActivationType
	public
		class function FromInteger(const AValue: Integer; const ADefault: TActivationType = actReLU)
			 : TActivationType; static;
	end;

type
	TBroadcastAxisHelper = record helper for TBroadcastAxis
	public
		class function FromInteger(const AValue: Integer; const ADefault: TBroadcastAxis = baRow): TBroadcastAxis; static;
	end;

	// A static class to manage special token constants and conversions.
	// No instance of this class needs to be created.
	TSpecialTokens = class
	public
	// Maps the enumeration to its string representation.
		 const
		TokenNames: array [TSpecialToken] of string = ('<PAD>', '<UNK>', '<BOS>', '<EOS>');

		// The number of defined special tokens. Useful for setting offsets.
		class function Count: Integer; static;

		// Converts a token ID (Integer) to its string name (e.g., 0 -> '<PAD>').
		class function GetSpecialTokenName(TokenId: Integer): string; static;

		// Checks if a given ID corresponds to a special token.
		class function IsSpecialToken(TokenId: Integer): Boolean; static;
	end;

type
	TPairMerge = record // Non-generic for integers
		First: Integer;
		Second: Integer;
		class function Create(AFirst, ASecond: Integer): TPairMerge; static;
	end;

	TPairMergeComparer = class(TInterfacedObject, IEqualityComparer<TPairMerge>)
	public
		class function Default: IEqualityComparer<TPairMerge>;
		function Equals(const Left, Right: TPairMerge): Boolean; reintroduce;
		function GetHashCode(const Value: TPairMerge): Integer; reintroduce;
	end;

	TBPEMergeRule = record
		Pair: TPairMerge;
		MergedId: Integer;
	end;

	TLLMHyperparameterProposal = record
		Notes: string;
		HasLearningRate: Boolean;
		LearningRate: Double;
		HasGradientClipNorm: Boolean;
		GradientClipNorm: Double;
		HasDropout: Boolean;
		Dropout: Double;
		HasWeightDecay: Boolean;
		WeightDecay: Double;
		HasGradientAccumulationSteps: Boolean;
		GradientAccumulationSteps: Integer;
		HasMicroBatchSize: Boolean;
		MicroBatchSize: Integer;
		HasMicroBatchMaxTokens: Boolean;
		MicroBatchMaxTokens: Integer;
		HasLossScaling: Boolean;
		LossScaling: Double;
	end;

	// Helper to concat TBytes
function ConcatBytes(const A, B: TBytes): TBytes;
function MakeSafeTensorsName(const BaseName: string; D: TDType): string;

const
	// Real benchmark based on conservative values
CUDA_THRESHOLDS:
array [0 .. 3] of record GPUClass: string;
MinSize:
Integer;
OverheadMs:
Double;
end
= ((GPUClass: 'Low-end (GTX 1050)'; MinSize: 256; OverheadMs: 3.0), (GPUClass: 'Mid-range (GTX 1080)'; MinSize: 128;
	 OverheadMs: 2.0), (GPUClass: 'High-end (RTX 3090)'; MinSize: 64; OverheadMs: 1.5), (GPUClass: 'Data Center (A100)';
	 MinSize: 32; OverheadMs: 0.8));

type
	// Configuration for Instruction (fine tuning).
	// Loaded from instruction.json — the single config used by pascalgpt.finetuner.
	TInstructionConfig = record
		// General
		InputSafetensors: string;          // Path to the base model weights (.safetensors)
		OutputSafetensors: string;         // Path for the final instructed model output
		DatasetFile: string;               // Path to the instruction dataset (.json / .jsonl)

		// Transformer architecture (must match the base model)
		EmbedDim: Integer;
		HiddenDim: Integer;  // FFN width (absolute value, e.g. 3072). Does NOT auto-derive, must be explicitly set.
		MaxSeqLength: Integer;
		NumHeads: Integer;
		NumLayers: Integer;
		ActivationType: TActivationType;
		UseRoPE: Boolean;
		UseAbsolutePositionalEncoding: Boolean;
		UseBias: Boolean;

		// Training hyperparameters
		LearningRate: Double;
		LRDecayRate: Double;
		Epochs: Integer;
		BatchSize: Integer;
		GradientClipNorm: Double;
		WeightDecay: Double;
		DropoutRate: Double;
		LossScaling: Single;
		UseGPUTraining: Boolean;
		UseGPULoss: Boolean;
		UseMixedPrecision: Boolean;
		CacheClearEveryNSteps: Integer;
		SaveModelEveryEpoch: Boolean;

		class function Default: TInstructionConfig; static;
	end;

	// Configuration for embedding layer
	TEmbeddingConfig = record
		VocabSize: Integer;
		EmbedDim: Integer;
		MaxSeqLength: Integer;
		ActivationType: TActivationType;
		BroadcastAxis: TBroadcastAxis;
		Source: String; // File dataname from the source
		ModelStage: String;
		InitScale: Double; // Xavier initialization scale
		Logger: TStringList;
		LoadFromCache: Boolean; // Useful for training as it loads already existent data
		LoadDictionary: Boolean;
    UseAbsolutePositionalEncoding: Boolean; // New flag
		class function Default: TEmbeddingConfig; static;
		class function Create: TEmbeddingConfig; overload; static;
		class function Create(AEmbedConfig: TEmbeddingConfig): TEmbeddingConfig; overload; static;
		class function Create(ASource: String; AVocabSize, AEmbedDim: Integer; AMaxSeqLength: Integer = 80;
			 AActivationType: TActivationType = actGELU; ALogger: TStringList = nil; BroadcastAxis: TBroadcastAxis = baRow;
			 AInitScale: Double = 0.02): TEmbeddingConfig; overload; static;
		function IsValid: Boolean;
		procedure Validate;
	end;

	// Configuration for feed forward layer
	TFeedForwardConfig = record
		EmbedDim: Integer; // Input/output dimension
		HiddenDim: Integer; // Hidden layer dimension (512, typically 4x embed)
		ActivationType: TActivationType; // Changed from string to TActivationType as per TODO
		DropoutRate: Double; // Dropout rate (0.0 for now)
		InitScale: Double; // Xavier initialization scale
		NumLayers: Integer; // Total transformer layers (used for scaled init of output projection)
		Logger: TStringList; // Processing log
		IsCudaAvailable: Boolean;
		UseBias: Boolean; // Whether to use bias terms in linear layers
		class function Create(AEmbedDim, AHiddenDim: Integer; AActivationType: TActivationType = actGELU;
			 ADropoutRate: Double = 0.0; AInitScale: Double = 0.02; AIsCudaAvailable: Boolean = false;
			 ANumLayers: Integer = 1; AUseBias: Boolean = true)
			 : TFeedForwardConfig; static;
		function IsValid: Boolean;
		procedure Validate;
		function GetParameterCount: Integer;
	end;

	// Configuration for attention layer - matches modern GPT patterns
	TAttentionConfig = record
		EmbedDim: Integer; // Model dimension
		NumHeads: Integer; // Number of attention heads
		HeadDim: Integer; // Dimension per head (embed_dim / num_heads)
		MaxSeqLength: Integer; // Maximum sequence length for causal mask
		DropoutRate: Double; // Attention dropout rate (0.0 for now)
		InitScale: Double; // Xavier initialization scale
		NumLayers: Integer; // Total transformer layers (used for scaled init of output projection)
		UseCausalMask: Boolean; // Enable causal masking for autoregression
		IsCudaAvailable: Boolean;
    UseRoPE: Boolean; // New flag
		UseBias: Boolean; // Whether to use bias terms in projections
		class function Create(AEmbedDim, ANumHeads: Integer; AMaxSeqLength: Integer = 512; ADropoutRate: Double = 0.0;
			 AInitScale: Double = 0.02; AUseCausalMask: Boolean = true; AUseRoPE: Boolean = false;
			 AIsCudaAvailable: Boolean = false; ANumLayers: Integer = 1; AUseBias: Boolean = true): TAttentionConfig; static;
		function IsValid: Boolean;
		procedure Validate;
		function GetParameterCount: Integer;
	end;

	// Configuration for transformer block
	TTransformerConfig = record
		EmbedDim: Integer; // Model dimension
		NumHeads: Integer; // Number of attention heads
		HiddenDim: Integer; // FeedForward hidden dimension
		NumLayers: Integer; // Number of Transformer Layers
		MaxSeqLength: Integer; // Maximum sequence length
		Temperature: Single; // Temperature
		DropoutRate: Double; // Dropout rate (0.0 for now)
		UsePreNorm: Boolean; // Pre-norm vs post-norm architecture
		UseCausalMask: Boolean; // Enable causal masking
		UseOptimizer: Boolean; // Use Adam Optimizer
		LearningRate: Double; // Model Learning Rate
		UseWeightDecay: Boolean; // Model Use Adam or AdamW
		Logger: TStringList;
		IsCudaAvailable: Boolean;
    UseRoPE: Boolean;
    UseAbsolutePositionalEncoding: Boolean;
    UseBias: Boolean; // Whether linear layers include bias terms
		// FeedForward sub-layer configuration (explicit, with defaults)
		FFActivation: TActivationType; // Activation for FF (default actGELU)
		FFDropoutRate: Double; // Dropout in FF (default 0.0)
		FFInitScale: Double; // Init scale in FF (default 0.02)
		class function Default: TTransformerConfig; static;
		class function Create(ATransformerConfig: TTransformerConfig): TTransformerConfig; overload; static;
		class function Create(AEmbedDim, ANumHeads, AHiddenDim: Integer; AMaxSeqLength: Integer = 512;
			 ANumLayers: Integer = 1; AFFActivation: TActivationType = actGELU; ALogger: TStringList = nil;
			 ATemperature: Single = 1; ADropoutRate: Double = 0.0; AUsePreNorm: Boolean = true;
			 AUseCausalMask: Boolean = true; AFFDropoutRate: Double = 0.0; AFFInitScale: Double = 0.02; AIsCudaAvailable: Boolean = false): TTransformerConfig;
			 overload; static;
		function IsValid: Boolean;
		procedure Validate;
		function GetParameterCount: Integer;
	end;

	// Configuration for Training
type
	{
		Setting per epoch. Set 0 in Epoch to use this parameter as a default
		when an epoch setting is not implicitly declared
		Example:

		// Setting for epoch 2
		TEpochSetting[2].Epoch := 2;
		TEpochSetting[2].LearningRate := 0.0005;
		TEpochSetting[2].WeightDecay := 0.00005;
		TEpochSetting[2].Dropout := 0.2;

		// Setting for epoch 5
		TEpochSetting[5].Epoch := 5;
		TEpochSetting[5].LearningRate := 0.0001;
		TEpochSetting[5].Dropout := 0.3;
	}
	TEpochSettings = record
		Epoch: Integer;
		LearningRate: Double;
		WeightDecay: Double;
		DropoutRate: Double;
	end;

	TEarlyStoppingConfig = record
		Enabled: Boolean;
		Monitor: string;              // 'val_loss' or 'val_ppl'
		Mode: string;                 // 'min' or 'max'
		MinDelta: Double;             // Minimum improvement threshold
		Patience: Integer;            // Epochs to wait without improvement
		MinEpochs: Integer;           // Minimum epochs before allowing stop
		RestoreBestWeights: Boolean;  // Whether to restore best model
		class function Default: TEarlyStoppingConfig; static;
	end;

	TSentenceEmbeddingConfig = record
		Pooling: TPoolingStrategy;
		Normalize: Boolean;
		Temperature: Double;
		SymmetricLoss: Boolean;
		class function Default: TSentenceEmbeddingConfig; static;
	end;

	TTrainingConfig = record
    Description: String;
		TrainingObjective: TTrainingObjective; // Pipeline stop point control
		BatchSize: Integer;
		Epochs: Integer;
		LearningRate: Double; // Default LR
		WeightDecay: Double;  // Default Weight
		DropoutRate: Double; // Default Dropout
		LRDecayRate: Double; // Decay factor per epoch (e.g., 0.95 for 5% decay, 1.0 for no decay)
		ShuffleEachEpoch: Boolean; // S16: epochs after the first visit the training sequences in a new, epoch-seeded order
		EpochSettings: Array of TEpochSettings;
		GradientClipNorm: Double;
		
		// Mixed Precision Training
		UseMixedPrecision: Boolean;        // Enable FP16/FP32 mixed precision training
		LossScaling: Single;               // Gradient scaling factor to prevent underflow (default: 1024.0)
		GradientAccumulationSteps: Integer; // Number of micro-batches to accumulate before weight update
		
		SaveEveryNSteps: Integer;
		SaveModelEveryEpoch: Boolean;  // Save a checkpoint at the end of each epoch
		LogEveryNSteps: Integer;
		ValidationSplit: Single;
		// Dataset chunking configuration
		SequenceMode: TSequenceMode;
		ChunkLen: Integer;
		ChunkStride: Integer;
		// Auto-Batch Size Detection
		AutoBatchSize: Boolean;
		MaxVRAMUsage: Single;  // Percentage of free VRAM to use (0.0-1.0)
		MinBatchSize: Integer;
		MaxBatchSize: Integer;
		// GPU training path (separate from CPU)
		UseGPUTraining: Boolean;
		// Use GPU for final head + loss/grad (keeps logits on GPU)
		UseGPULoss: Boolean;
		// True batch / micro-batch controls
		UseTrueBatch: Boolean;
		MicroBatchSize: Integer;
		MicroBatchMaxTokens: Integer;
		IsolateBatchAttention: Boolean;
		// Optional cache clear cadence (0 = disabled)
		CacheClearEveryNSteps: Integer;
		// Training Logger Configuration
		DatasetName: string;          // Dataset name for log filename
		BaseModelPath: string;        // Path to the base model weights
		CSVTextColumn: string;        // Used in factual csv files, determine the text column
		EnableTrainingLog: Boolean;   // Enable/disable training logging
		LogFlushInterval: Integer;    // Flush log every N steps (default: 10)
		LogFileName: string;          // Custom log filename (empty = auto-generate)
		DefaultGPUIndex: Integer;
		// Early Stopping Configuration
		EarlyStopping: TEarlyStoppingConfig;
		// Sentence Embedding Configuration
		SentenceEmbedding: TSentenceEmbeddingConfig;
		Logger: TStringList;
		{$IFDEF LLMTUNNING}
		UseLLMOptimizer: Boolean;
		{$ENDIF}
		class function Default: TTrainingConfig; static;
	end;

	{ Heap node benefits:
		Insert a pair (with its count) once in O(log n).
		Extract-max (get top pair) in O(log n).
		Update counts (delete old, insert new) in O(log n) × 2.
		Total for M merges: O(M log N), where N is initial pairs (~100k here)—~10x faster in practice.
	}
type
	THeapNode = record
		Count: Int64;
		Pair: TPairMerge;
		// Class function acts as a static factory method (common pattern for record "constructors" in Pascal)
		class function Create(const ACount: Int64; const APair: TPairMerge): THeapNode; static;
	end;

	// Simple Max-Heap Class (array-based, for counts descending)
	TMaxHeap = class
	private
		FHeap: TArray<THeapNode>;
		FBackingMap: TDictionary<TPairMerge, Int64>; // Reuse your PairCounts as map
		function Parent(Index: Integer): Integer;
		function LeftChild(Index: Integer): Integer;
		function RightChild(Index: Integer): Integer;
		procedure Swap(Index1, Index2: Integer);
		procedure HeapifyUp(Index: Integer);
		procedure HeapifyDown(Index: Integer);
	public
		constructor Create(const ABackingMap: TDictionary<TPairMerge, Int64>);
		destructor Destroy; override;
		procedure Insert(const ACount: Int64; const APair: TPairMerge);
		function ExtractMax: THeapNode; // Returns top, removes it
		function PeekMax: THeapNode; // View top without remove
		procedure Update(const APair: TPairMerge; const NewCount: Int64); // Delete old, insert new if >0
		function IsEmpty: Boolean;
	end;

implementation

{ ===============================================================================
	TInstructionConfig Implementation
	=============================================================================== }
class function TInstructionConfig.Default: TInstructionConfig;
begin
	Result.InputSafetensors := '';
	Result.OutputSafetensors := '';
	Result.DatasetFile := '';
	Result.EmbedDim := 128;
	Result.HiddenDim := 0;        // Note: must be explicitly set from config (e.g., 4 * EmbedDim)
	Result.MaxSeqLength := 1024;
	Result.NumHeads := 4;
	Result.NumLayers := 4;
	Result.ActivationType := actGELU;
	Result.UseRoPE := False;
	Result.UseAbsolutePositionalEncoding := True;
	Result.UseBias := True;
	Result.LearningRate := 5e-5;
	Result.LRDecayRate := 1.0;
	Result.Epochs := 3;
	Result.BatchSize := 2;
	Result.GradientClipNorm := 1.0;
	Result.WeightDecay := 0.01;
	Result.DropoutRate := 0.1;
	Result.LossScaling := 1.0;
	Result.UseGPUTraining := False;
	Result.UseGPULoss := False;
	Result.UseMixedPrecision := False;
	Result.CacheClearEveryNSteps := 0;
	Result.SaveModelEveryEpoch := False;
end;

{ ===============================================================================
	TEmbeddingConfig Implementation
	=============================================================================== }
class function TEmbeddingConfig.Default: TEmbeddingConfig;
begin
	Result.VocabSize := 2;
	Result.EmbedDim := 128;
	Result.MaxSeqLength := 128;
	Result.ActivationType := actGELU;
	Result.BroadcastAxis := baRow;
	Result.InitScale := 0.02;
	Result.Source := '';
	Result.Logger := nil;
	Result.LoadFromCache := false;
	Result.LoadDictionary := true;
end;

class function TEmbeddingConfig.Create: TEmbeddingConfig;
begin
	Result.LoadFromCache := false;
	Result.LoadDictionary := true;
	Result.UseAbsolutePositionalEncoding := true;
end;

class function TEmbeddingConfig.Create(AEmbedConfig: TEmbeddingConfig): TEmbeddingConfig;
begin
	Result.VocabSize := AEmbedConfig.VocabSize;
	Result.EmbedDim := AEmbedConfig.EmbedDim;
	Result.MaxSeqLength := AEmbedConfig.MaxSeqLength;
	Result.ActivationType := AEmbedConfig.ActivationType;
	Result.InitScale := AEmbedConfig.InitScale;
	Result.BroadcastAxis := AEmbedConfig.BroadcastAxis;
	Result.Source := AEmbedConfig.Source;
	Result.Logger := AEmbedConfig.Logger;
end;

class function TEmbeddingConfig.Create(ASource: String; AVocabSize, AEmbedDim: Integer; AMaxSeqLength: Integer = 80;
	 AActivationType: TActivationType = actGELU; ALogger: TStringList = nil; BroadcastAxis: TBroadcastAxis = baRow;
	 AInitScale: Double = 0.02): TEmbeddingConfig;
begin
	Result.VocabSize := AVocabSize;
	Result.EmbedDim := AEmbedDim;
	Result.MaxSeqLength := AMaxSeqLength;
	Result.ActivationType := AActivationType;
	Result.InitScale := AInitScale;
	Result.BroadcastAxis := BroadcastAxis;
	Result.Source := ASource;
	Result.Logger := ALogger;
end;

function TEmbeddingConfig.IsValid: Boolean;
begin
	// Structural test - for inference InitScale can be zero
	Result := (VocabSize > 0) and (EmbedDim > 0) and (MaxSeqLength > 0) and (InitScale >= 0);
end;

procedure TEmbeddingConfig.Validate;
begin
	if not IsValid then
		raise EArgumentException.Create('Invalid embedding configuration');

	if VocabSize < 10 then
		raise EArgumentException.Create('Vocabulary size too small (< 10)');

	if EmbedDim < 16 then
		raise EArgumentException.Create('Embedding dimension too small (< 16)');
end;

{ ===============================================================================
	TFeedForwardConfig Implementation
	=============================================================================== }
class function TFeedForwardConfig.Create(AEmbedDim, AHiddenDim: Integer; AActivationType: TActivationType;
	 ADropoutRate: Double; AInitScale: Double; AIsCudaAvailable: Boolean;
	 ANumLayers: Integer; AUseBias: Boolean): TFeedForwardConfig;
begin
	Result.EmbedDim := AEmbedDim;
	Result.HiddenDim := AHiddenDim;
	Result.ActivationType := AActivationType;
	Result.DropoutRate := ADropoutRate;
	Result.InitScale := AInitScale;
	Result.NumLayers := ANumLayers;
	Result.UseBias := AUseBias;
end;

function TFeedForwardConfig.IsValid: Boolean;
begin
	Result := (EmbedDim > 0) and (HiddenDim > 0) and (DropoutRate >= 0) and (DropoutRate < 1) and (InitScale > 0);
end;

procedure TFeedForwardConfig.Validate;
begin
	if not IsValid then
		raise EArgumentException.Create('Invalid feed forward configuration');
	if EmbedDim < 16 then
		raise EArgumentException.Create('EmbedDim too small (< 16)');
	if HiddenDim < EmbedDim then
		raise EArgumentException.Create('HiddenDim should be >= EmbedDim for expansion');
end;

function TFeedForwardConfig.GetParameterCount: Integer;
begin
	Result := (EmbedDim * HiddenDim) + (HiddenDim * EmbedDim) + HiddenDim + EmbedDim;
end;

{ ===============================================================================
	TAttentionConfig Implementation
	=============================================================================== }
class function TAttentionConfig.Create(AEmbedDim, ANumHeads: Integer; AMaxSeqLength: Integer; ADropoutRate: Double;
	 AInitScale: Double; AUseCausalMask: Boolean; AUseRoPE: Boolean;
	 AIsCudaAvailable: Boolean; ANumLayers: Integer; AUseBias: Boolean): TAttentionConfig;
begin
	Result.EmbedDim := AEmbedDim;
	Result.NumHeads := ANumHeads;
	Result.HeadDim := AEmbedDim div ANumHeads;
	Result.MaxSeqLength := AMaxSeqLength;
	Result.DropoutRate := ADropoutRate;
	Result.InitScale := AInitScale;
	Result.UseCausalMask := AUseCausalMask;
	Result.UseRoPE := AUseRoPE;
	Result.NumLayers := ANumLayers;
	Result.UseBias := AUseBias;
end;

function TAttentionConfig.IsValid: Boolean;
begin
	Result := (EmbedDim > 0) and (NumHeads > 0) and (MaxSeqLength > 0) and (DropoutRate >= 0) and (DropoutRate < 1) and
		 (InitScale > 0) and (EmbedDim mod NumHeads = 0); // EmbedDim must be divisible by NumHeads
end;

procedure TAttentionConfig.Validate;
begin
	if not IsValid then
		raise EArgumentException.Create('Invalid attention configuration');

	if EmbedDim < 16 then
		raise EArgumentException.Create('EmbedDim too small (< 16)');

	if NumHeads < 1 then
		raise EArgumentException.Create('NumHeads must be at least 1');

	if (EmbedDim <= 0) or (NumHeads <= 0) then
		raise Exception.Create('Attention: invalid EmbedDim/NumHeads');

	if (EmbedDim mod NumHeads) <> 0 then
		raise Exception.Create('Attention: EmbedDim must be divisible by NumHeads');

	if MaxSeqLength <= 0 then
		raise Exception.Create('Attention: MaxSeqLength must be > 0');

	// Derive head dimension from EmbedDim and NumHeads
	HeadDim := EmbedDim div NumHeads;

end;

function TAttentionConfig.GetParameterCount: Integer;
begin
	// 4 weight matrices: Q, K, V, Output (each embed_dim × embed_dim)
	Result := 4 * EmbedDim * EmbedDim;
end;

{ ===============================================================================
	TTransformerConfig Implementation
	=============================================================================== }
class function TTransformerConfig.Default: TTransformerConfig;
begin
	Result.EmbedDim := 128;
	Result.NumHeads := 4;
	Result.HiddenDim := 512;
	Result.MaxSeqLength := 128;
	Result.NumLayers := 4;
	Result.Temperature := 1.0;
	Result.DropoutRate := 0.0;
	Result.UsePreNorm := true;
	Result.UseCausalMask := true;
	Result.FFActivation := actGELU;
	Result.FFDropoutRate := 0.0;
	Result.FFInitScale := 0.02;
	Result.Logger := nil;
	Result.IsCudaAvailable := false;
  Result.UseRoPE := false;
  Result.UseAbsolutePositionalEncoding := true;
  Result.UseBias := true;
end;

class function TTransformerConfig.Create(ATransformerConfig: TTransformerConfig): TTransformerConfig;
begin
	Result.EmbedDim := ATransformerConfig.EmbedDim;
	Result.NumHeads := ATransformerConfig.NumHeads;
	Result.HiddenDim := ATransformerConfig.HiddenDim;
	Result.MaxSeqLength := ATransformerConfig.MaxSeqLength;
	Result.Temperature := ATransformerConfig.Temperature;
	Result.NumLayers := ATransformerConfig.NumLayers;
	Result.DropoutRate := ATransformerConfig.DropoutRate;
	Result.UsePreNorm := ATransformerConfig.UsePreNorm;
	Result.UseCausalMask := ATransformerConfig.UseCausalMask;
	// FeedForward defaults/overrides
	Result.FFActivation := ATransformerConfig.FFActivation;
	Result.FFDropoutRate := ATransformerConfig.FFDropoutRate;
	Result.FFInitScale := ATransformerConfig.FFInitScale;
	Result.Logger := ATransformerConfig.Logger;
	Result.IsCudaAvailable := ATransformerConfig.IsCudaAvailable;
  Result.UseRoPE := ATransformerConfig.UseRoPE;
  Result.UseAbsolutePositionalEncoding := ATransformerConfig.UseAbsolutePositionalEncoding;
  Result.UseBias := ATransformerConfig.UseBias;
end;

class function TTransformerConfig.Create(AEmbedDim, ANumHeads, AHiddenDim: Integer; AMaxSeqLength: Integer = 512;
	 ANumLayers: Integer = 1; AFFActivation: TActivationType = actGELU; ALogger: TStringList = nil;
	 ATemperature: Single = 1; ADropoutRate: Double = 0.0; AUsePreNorm: Boolean = true; AUseCausalMask: Boolean = true;
	 AFFDropoutRate: Double = 0.0; AFFInitScale: Double = 0.02; AIsCudaAvailable: Boolean = false): TTransformerConfig;
begin
	Result.EmbedDim := AEmbedDim;
	Result.NumHeads := ANumHeads;
	Result.HiddenDim := AHiddenDim;
	Result.MaxSeqLength := AMaxSeqLength;
	Result.Temperature := ATemperature;
	Result.NumLayers := ANumLayers;
	Result.DropoutRate := ADropoutRate;
	Result.UsePreNorm := AUsePreNorm;
	Result.UseCausalMask := AUseCausalMask;
	// FeedForward defaults/overrides
	Result.FFActivation := AFFActivation;
	Result.FFDropoutRate := AFFDropoutRate;
	Result.FFInitScale := AFFInitScale;
	Result.Logger := ALogger;
	Result.IsCudaAvailable := AIsCudaAvailable;
	Result.UseRoPE := false;
	Result.UseAbsolutePositionalEncoding := true;
	Result.UseBias := true;
end;

function TTransformerConfig.IsValid: Boolean;
begin
	Result := (EmbedDim > 0) and (NumHeads > 0) and (HiddenDim > 0) and (MaxSeqLength > 0) and (DropoutRate >= 0) and
		 (DropoutRate < 1);
end;

procedure TTransformerConfig.Validate;
begin

	if not IsValid then
		raise EArgumentException.Create('Invalid transformer configuration');

	if not (EmbedDim mod NumHeads = 0) then
		raise EArgumentException.CreateFmt(
			'Embedding dimension (%d) must be evenly divisible by the number of heads (%d) for multi-head attention. Current remainder: %d. Adjust EmbedDim to a multiple of NumHeads (e.g., HeadDim = EmbedDim / NumHeads must be an integer).',
			[EmbedDim, NumHeads, EmbedDim mod NumHeads]);

	if EmbedDim < 16 then
		raise EArgumentException.Create('EmbedDim too small (< 16)');

	if HiddenDim < EmbedDim then
		raise EArgumentException.Create('HiddenDim should be >= EmbedDim');
end;

function TTransformerConfig.GetParameterCount: Integer;
var
	AttentionParams, FFParams, LayerNormParams: Integer;
begin
	// Attention: 4 * embed_dim^2 (Q, K, V, Output)
	AttentionParams := 4 * EmbedDim * EmbedDim;

	// FeedForward: embed_dim*hidden_dim + hidden_dim*embed_dim + hidden_dim + embed_dim
	FFParams := (EmbedDim * HiddenDim) + (HiddenDim * EmbedDim) + HiddenDim + EmbedDim;

	// LayerNorm: 2 * (2 * embed_dim) for gamma and beta of both layer norms
	LayerNormParams := 2 * 2 * EmbedDim;

	Result := AttentionParams + FFParams + LayerNormParams;
end;

{ ===============================================================================
	TEarlyStoppingConfig Implementation
	=============================================================================== }
class function TEarlyStoppingConfig.Default: TEarlyStoppingConfig;
begin
	Result.Enabled := False;         // Opt-in feature
	Result.Monitor := 'val_loss';    // Watch validation loss
	Result.Mode := 'min';            // Minimize val_loss
	Result.MinDelta := 0.01;         // 0.01 loss improvement threshold
	Result.Patience := 2;            // Wait 2 epochs without improvement
	Result.MinEpochs := 2;           // Don't stop before epoch 2
	Result.RestoreBestWeights := True;  // Restore best model
end;

{ ===============================================================================
	TSentenceEmbeddingConfig Implementation
	=============================================================================== }
class function TSentenceEmbeddingConfig.Default: TSentenceEmbeddingConfig;
begin
	Result.Pooling := psMean;
	Result.Normalize := True;
	Result.Temperature := 0.05;
	Result.SymmetricLoss := True;
end;

{ ===============================================================================
	TTrainingConfig Implementation
	=============================================================================== }
class function TTrainingConfig.Default: TTrainingConfig;
begin
	Result.Epochs := 1;
	Result.BatchSize := 8;
  SetLength(Result.EpochSettings,1);
	Result.EpochSettings[0].LearningRate := 1E-3;
	Result.EpochSettings[0].WeightDecay := 0.0;
	Result.GradientClipNorm := 1.0; // 0 = disabled
	Result.SaveEveryNSteps := 0; // S9: 0 = auto checkpoint interval, >0 = every N steps, <0 = off
	Result.SaveModelEveryEpoch := False; // disabled by default
	Result.LogEveryNSteps := 10;
	Result.ValidationSplit := 0.1;
	Result.LRDecayRate := 1.0; // No decay by default
	Result.ShuffleEachEpoch := True;
	// Dataset chunking defaults
	Result.SequenceMode := smTruncate; // Default to truncate mode
	Result.ChunkLen := 256; // Will be overridden by MaxSeqLength if needed
	Result.ChunkStride := 256; // No overlap by default
	// Auto-Batch defaults
	Result.AutoBatchSize := False; // Disabled by default
	Result.MaxVRAMUsage := 0.8; // Use 80% of free VRAM
	Result.MinBatchSize := 4;
	Result.MaxBatchSize := 2048;
	// Sentence Embedding defaults
	Result.SentenceEmbedding := TSentenceEmbeddingConfig.Default;
	Result.UseGPUTraining := False;
	Result.UseGPULoss := False;
	// True batch defaults
	Result.UseTrueBatch := False;
	Result.MicroBatchSize := 1;
	Result.MicroBatchMaxTokens := 0;
	Result.IsolateBatchAttention := True;
	Result.CacheClearEveryNSteps := 0;
	
	// Mixed Precision Training defaults
	Result.UseMixedPrecision := False;        // Disabled by default
	Result.LossScaling := 1024.0;             // Standard FP16 scaling factor
	Result.GradientAccumulationSteps := 1;    // No gradient accumulation by default
	
	// Training Logger defaults
	Result.DatasetName := '';
	Result.EnableTrainingLog := True;  // Enabled by default
	Result.LogFlushInterval := 10;     // Flush every 10 steps
	Result.LogFileName := '';          // Auto-generate filename
	Result.DefaultGPUIndex := 0;
	// Training Objective default
	Result.TrainingObjective := toFullModel; // Default: complete pipeline
	Result.Logger := nil;
	{$IFDEF LLMTUNNING}
	Result.UseLLMOptimizer := False;
	{$ENDIF}
end;

{ ===============================================================================
	TSpecialTokens Implementation
	=============================================================================== }
class function TSpecialTokens.Count: Integer;
begin
	// Returns the total number of special tokens defined in the enumeration.
	// High(TSpecialToken) returns the highest index, so we add 1.
	Result := Ord(High(TSpecialToken)) + 1;
end;

class function TSpecialTokens.GetSpecialTokenName(TokenId: Integer): string;
var
	LToken: TSpecialToken;
begin
	// Check if the TokenId is within the valid range of our enumeration.
	if (TokenId >= Ord(Low(TSpecialToken))) and (TokenId <= Ord(High(TSpecialToken))) then
	begin
		// Cast the integer ID back to our enumeration type.
		LToken := TSpecialToken(TokenId);
		Result := TokenNames[LToken];
	end
	else
	begin
		Result := ''; // Return empty string for invalid IDs.
	end;
end;

class function TSpecialTokens.IsSpecialToken(TokenId: Integer): Boolean;
begin
	// A simple range check is efficient and clear.
	Result := (TokenId >= Ord(Low(TSpecialToken))) and (TokenId <= Ord(High(TSpecialToken)));
end;

{ TPairMergeComparer }

var
	FDefaultPairMergeComparer: IEqualityComparer<TPairMerge>;

class function TPairMergeComparer.Default: IEqualityComparer<TPairMerge>;
begin
	if FDefaultPairMergeComparer = nil then
		FDefaultPairMergeComparer := TPairMergeComparer.Create;
	Result := FDefaultPairMergeComparer;
end;

class function TPairMerge.Create(AFirst, ASecond: Integer): TPairMerge;
begin
	Result.First := AFirst;
	Result.Second := ASecond;
end;

function TPairMergeComparer.Equals(const Left, Right: TPairMerge): Boolean;
begin
	Result := (Left.First = Right.First) and (Left.Second = Right.Second);
end;

function TPairMergeComparer.GetHashCode(const Value: TPairMerge): Integer;
type
	TPairAsBytes = packed record
		First, Second: Integer;
	end;
var
	PairData: TPairAsBytes;
begin
	PairData.First := Value.First;
	PairData.Second := Value.Second;
	// It calls the optimized Delphi hash on the 8 bytes of our pair.
	// NOTE: Using BobJenkinsHash here dramatically improves performance for TDictionary lookups.
	// This replaces the manual arithmetic hash with Delphi's built-in, highly optimized 32-bit
	// Jenkins hash (used internally for strings and records). The change significantly reduces
	// collisions and CPU cost during BPE merge iterations.
	Result := THashBobJenkins.GetHashValue(PairData, SizeOf(PairData));
end;

function ConcatBytes(const A, B: TBytes): TBytes;
begin
	SetLength(Result, Length(A) + Length(B));
	if Length(A) > 0 then
		Move(A[0], Result[0], Length(A));
	if Length(B) > 0 then
		Move(B[0], Result[Length(A)], Length(B));
end;

function RotateLeft32(x: Cardinal; n: Integer): Cardinal; inline;
begin
	Result := (x shl n) or (x shr (32 - n));
end;

{ Simple Max-Heap Class }

constructor TMaxHeap.Create(const ABackingMap: TDictionary<TPairMerge, Int64>);
begin
	inherited Create;
	FBackingMap := ABackingMap;
	SetLength(FHeap, 0);
	// Build initial heap from map
	for var Pair in FBackingMap.Keys do
		if FBackingMap[Pair] > 0 then
			Insert(FBackingMap[Pair], Pair);
end;

destructor TMaxHeap.Destroy;
begin
	SetLength(FHeap, 0);
	inherited;
end;

// ... (Implement heap helpers: Parent = Index div 2, etc. Standard binary heap ops)
function TMaxHeap.Parent(Index: Integer): Integer;
begin
	Result := (Index - 1) div 2;
end;

function TMaxHeap.LeftChild(Index: Integer): Integer;
begin
	Result := (2 * Index) + 1;
end;

function TMaxHeap.RightChild(Index: Integer): Integer;
begin
	Result := (2 * Index) + 2;
end;

procedure TMaxHeap.Swap(Index1, Index2: Integer);
var
	Temp: THeapNode;
begin
	Temp := FHeap[Index1];
	FHeap[Index1] := FHeap[Index2];
	FHeap[Index2] := Temp;
end;

procedure TMaxHeap.HeapifyUp(Index: Integer);
var
	ParentIdx: Integer;
begin
	while Index > 0 do
	begin
		ParentIdx := Parent(Index);
		if FHeap[ParentIdx].Count >= FHeap[Index].Count then
			Break;
		Swap(Index, ParentIdx);
		Index := ParentIdx;
	end;
end;

procedure TMaxHeap.HeapifyDown(Index: Integer);
var
	Largest, Left, Right: Integer;
begin
	Largest := Index;
	Left := LeftChild(Index);
	Right := RightChild(Index);

	if (Left < Length(FHeap)) and (FHeap[Left].Count > FHeap[Largest].Count) then
		Largest := Left;

	if (Right < Length(FHeap)) and (FHeap[Right].Count > FHeap[Largest].Count) then
		Largest := Right;

	if Largest <> Index then
	begin
		Swap(Index, Largest);
		HeapifyDown(Largest);
	end;
end;

procedure TMaxHeap.Insert(const ACount: Int64; const APair: TPairMerge);
var
	Idx: Integer;
begin
	Idx := Length(FHeap);
	SetLength(FHeap, Idx + 1);
	FHeap[Idx] := THeapNode.Create(ACount, APair);
	FBackingMap.AddOrSetValue(APair, ACount); // Sync map
	HeapifyUp(Idx);
end;

function TMaxHeap.ExtractMax: THeapNode;
var
	Idx: Integer;
begin
	if IsEmpty then
		raise Exception.Create('Heap empty');

	Result := FHeap[0];
	Idx := Length(FHeap) - 1;
	FHeap[0] := FHeap[Idx];
	SetLength(FHeap, Idx);
	if not IsEmpty then
		HeapifyDown(0);

	// Remove from map if count=0 (lazy: actually remove only if extracted and invalid)
end;

function TMaxHeap.PeekMax: THeapNode;
begin
	if IsEmpty then
		raise Exception.Create('Heap empty');
	Result := FHeap[0];
end;

procedure TMaxHeap.Update(const APair: TPairMerge; const NewCount: Int64);
begin
	if not FBackingMap.ContainsKey(APair) then
		Exit;

	// If new count >0 and was in heap, but to simplify: Remove old entry if exists, insert new
	// (For efficiency, could track indices, but lazy delete on extract is fine for this scale)
	FBackingMap[APair] := NewCount;
	if NewCount <= 0 then
	begin
		// Lazy: Don't remove from heap; check validity on peek/extract
	end
	else
	begin
		// Re-insert (assumes delete not implemented; for simplicity, we can re-extract invalid on peek)
		Insert(NewCount, APair); // Note: This duplicates if not removed; better to implement delete
	end;
end;

function TMaxHeap.IsEmpty: Boolean;
begin
	Result := Length(FHeap) = 0;
end;

{ THeapNode }

class function THeapNode.Create(const ACount: Int64; const APair: TPairMerge): THeapNode;
begin
	Result.Count := ACount;
	Result.Pair := APair;
end;

{ TActivationTypeHelper }

class function TActivationTypeHelper.FromInteger(const AValue: Integer; const ADefault: TActivationType)
	 : TActivationType;
begin
	if (AValue >= Ord(Low(TActivationType))) and (AValue <= Ord(High(TActivationType))) then
		Result := TActivationType(AValue)
	else
		Result := ADefault;
end;

{ TBroadcastAxisHelper }

class function TBroadcastAxisHelper.FromInteger(const AValue: Integer; const ADefault: TBroadcastAxis = baRow)
	 : TBroadcastAxis;
begin
	if (AValue >= Ord(Low(TBroadcastAxis))) and (AValue <= Ord(High(TBroadcastAxis))) then
		Result := TBroadcastAxis(AValue)
	else
		Result := ADefault;
end;

{ DType }
function DTypeToSuffix(const D: TDType): string;
begin
	Result := CDTypeSuffix[D];
end;

function MakeSafeTensorsName(const BaseName: string; D: TDType): string;
var
	LFilename, ext: string;
begin
	// --- Correct path handling and extension logic ---
	ext := TPath.GetExtension(BaseName);
	LFilename := StringReplace(ExtractFileName(BaseName), ext, '', []);
	Result := Format('%s-%s.safetensors', [LFilename, DTypeToSuffix(D)]);
end;

end.
