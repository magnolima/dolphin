{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	Token embedding layer for PascalGPT

	Features:
	- Token embedding lookup
	- Xavier/Glorot initialization for stable training
	- Forward pass: TokenIDs → Dense vectors
	- Backward pass: Gradients → Weight updates
	- MrMath integration for optimized matrix operations

	* Tokens are treat as Trusted Boundary for sake of performance

	# PascalGPT.Embeddings v0.11.1  API: 2025-11-11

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
unit PascalGPT.Embeddings;

interface

uses
	System.Types,
	System.SysUtils,
	System.Classes,
	System.Math,
	System.Generics.Collections,
	System.Generics.Defaults,
	Matrix,
	PascalGPT.FP16Matrix,
	RandomEng,
	PascalGPT.Types,
	PascalGPT.Helpers,
	PascalGPT.Dataset,
	PascalGPT.Vocabulary;

type
	TPositionalEncoding = class
	private
		FMaxLength: Integer;
		FEmbedDim: Integer;
		FEncodings: TDoubleMatrix;
	end;

type
	TPascalGPTEmbeddings = class
	private
		FConfig: TEmbeddingConfig;
		FWeights: TFP16Matrix; // FP16 matrix: VocabSize x EmbedDim
		FWeightsDouble: TDoubleMatrix; // Persistent Double copy for optimizer
		FGradients: TDoubleMatrix; // For backpropagation
		FVocabulary: TPascalGPTVocabulary; // Reference to vocabulary
		FUpdateCount: Integer; // Training step counter
		FPositionalEncoding: TDoubleMatrix;
		FMaxSeqLength: Integer;
		FFullLogLevel: Boolean;
		// Private methods
		class var FLogger: TStringList; // Processing log
		procedure InitializeWeights(Seed: Integer = -1);
		class procedure AddToLog(const AText: string; Display: Boolean = true);
		function GetParameterCount: Integer;

		// Private helper methods
		function CreateSinusoidalPositionalEncoding(SeqLength, EmbedDim: Integer): TDoubleMatrix;
		function ApplyPositionalEncoding(const Embeddings: TDoubleMatrix; StartPosition: Integer = 0): TDoubleMatrix;
		function ComputeCosineSimilarity(const Vec1, Vec2: TArray<Double>): Double;
	public
		constructor Create(const AConfig: TEmbeddingConfig); overload;
		constructor Create(const AConfig: TEmbeddingConfig; Vocabulary: TPascalGPTVocabulary); overload;
		constructor CreateFromDataset; overload;
		destructor Destroy; override;

		// Core functionality - forward and backward passes
		function RunForwardPass(TokenId: Integer): TDoubleMatrix; overload;
		function RunForwardSequence(const TokenIds: TArray<Integer>): TDoubleMatrix;

		// Backward pass for training
		procedure Backward(TokenId: Integer; const Gradient: TDoubleMatrix); overload;
		procedure Backward(const TokenIds: TArray<Integer>; const Gradients: TDoubleMatrix); overload;
		procedure BackwardSequence(const TokenIds: TArray<Integer>; const Gradients: TDoubleMatrix);

		// Weight updates and training
		procedure UpdateWeights(LearningRate: Double);
		procedure ZeroGradients;
		procedure ApplyGradientClipping(MaxNorm: Double);

		// Utility and debugging methods
		function GetEmbedding(TokenId: Integer): TDoubleMatrix;
		function GetEmbeddingVector(TokenId: Integer): TArray<Double>;
		procedure ShowStatistics;
		procedure ShowDetailedStats;
		// Validation and testing
		function ValidateEmbeddings: Boolean;
		procedure TestForward(const TestTokenIds: TArray<Integer>);
		function ComputeSimilarity(TokenId1, TokenId2: Integer): Double;

		// Export and persistence (future expansion)
		procedure ExportWeights(const FileName: string);

		// Properties for integration
		property FullLog: Boolean read FFullLogLevel;
		property Config: TEmbeddingConfig read FConfig;
		property Weights: TFP16Matrix read FWeights write FWeights;
		property Vocabulary: TPascalGPTVocabulary read FVocabulary;
		property ParameterCount: Integer read GetParameterCount;
		property UpdateCount: Integer read FUpdateCount;
		property Gradients: TDoubleMatrix read FGradients write FGradients;

		// Positional encoding methods
		function ForwardWithPositionalEncoding(const TokenIds: TArray<Integer>): TDoubleMatrix; overload;
		function ForwardWithPositionalEncoding(TokenId: Integer; Position: Integer): TDoubleMatrix; overload;
		procedure InitializePositionalEncoding(MaxSeqLength: Integer);

		// Batch processing optimization
		function ForwardBatch(const BatchTokenIds: TArray<TArray<Integer>>; PadTokenId: Integer = 0): TDoubleMatrix;
		function ForwardBatchWithMask(const BatchTokenIds: TArray<TArray<Integer>>; PadTokenId: Integer = 0)
			 : TPair<TDoubleMatrix, TDoubleMatrix>; // Returns embeddings + mask

		// Advanced similarity and analysis
		function FindSimilarTokens(TokenId: Integer; TopK: Integer = 5): TArray<TPair<Integer, Double>>;
		function ComputeTokenSimilarityMatrix(const TokenIds: TArray<Integer>): TDoubleMatrix;
		function AnalyzeEmbeddingSpace: string; // Statistical analysis

		// Token masking and special handling
		function MaskEmbeddings(const Embeddings: TDoubleMatrix; const MaskIndices: TArray<Integer>): TDoubleMatrix;
		function ApplyDropout(const Embeddings: TDoubleMatrix; DropoutRate: Double): TDoubleMatrix;
		function GetSpecialTokenEmbedding(const TokenName: string): TDoubleMatrix; // '<PAD>', '<UNK>', etc.

		// Integration helpers
		function PrepareForTransformer(const TokenIds: TArray<Integer>; MaxSeqLength: Integer): TDoubleMatrix;
		procedure WarmupEmbeddings(NumSamples: Integer = 1000); // Pre-compute for performance
		function GetTrainableTensors: TArray<TTrainableTensor>;
		// F1: copy the trained FP64 master (FWeightsDouble) into FP16 storage before export
		procedure SyncFP16FromMaster;
		// FP64 master if training created one, else nil (then FWeights is authoritative)
		property MasterWeights: TDoubleMatrix read FWeightsDouble;
	end;

function CosineSimilarity(const Vec1, Vec2: TDoubleMatrix): Double;
function EuclideanDistance(const Vec1, Vec2: TDoubleMatrix): Double;
function XavierInitialization(Rows, Cols: Integer): Double;

implementation

uses
	PascalGPT.Storage;

{ ===============================================================================
	TPascalGPTEmbeddings Implementation
	=============================================================================== }
constructor TPascalGPTEmbeddings.Create(const AConfig: TEmbeddingConfig);
var
	TokenDict: TDictionary<Integer, string>;
begin
	inherited Create;

	// Validate early to avoid constructing wrong-sized matrices
	FConfig := AConfig;
	FLogger := AConfig.Logger;
	FConfig.Validate;

	TokenDict := TDictionary<Integer, string>.Create;
	FVocabulary := nil;

	if FConfig.LoadFromCache then
	begin
		// Load FWeights from DB; do NOT overwrite afterward
		// TPascalGPTStorage.LoadEmbeddingsFromDB(FConfig, TokenDict, FWeights);
		// TODO: Update Storage to support FP16 or load to Double then assign
		// For now, let's assume we load to a temp Double matrix and assign
		var
			TempWeights: TDoubleMatrix;
		TempWeights := nil;
		TPascalGPTStorage.LoadEmbeddingsFromDB(FConfig, TokenDict, TempWeights);
		FWeights := TFP16Matrix.Create(FConfig.VocabSize, FConfig.EmbedDim);
		FWeights.FromDoubleMatrix(TempWeights);
		TempWeights.Free;

		// Optional dictionary hookup (manage ownership!)
		if FConfig.LoadDictionary then
		begin
			if Assigned(FVocabulary) then
				FVocabulary.TokenDictionary := TokenDict
			else
				FVocabulary := TPascalGPTVocabulary.Create(TokenDict); // assumes it takes ownership
		end;

		// Sanity check shapes
		if (FWeights.Width <> FConfig.VocabSize) or (FWeights.Height <> FConfig.EmbedDim) then
			raise Exception.CreateFmt('Loaded embeddings have wrong shape: got %dx%d, expected %dx%d',
				 [FWeights.Width, FWeights.Height, FConfig.VocabSize, FConfig.EmbedDim]);

		// Create zeroed gradients with matching shape
		FGradients := TDoubleMatrix.Create(FConfig.VocabSize, FConfig.EmbedDim);
		FGradients.SetValue(0.0);

		AddToLog('Loaded embeddings from cached database.');
		AddToLog(Format('Embeddings loaded: %dx%d = %d parameters', [FConfig.VocabSize, FConfig.EmbedDim,
			 GetParameterCount]));
	end
	else
	begin
		// Fresh allocation then Xavier init
		FWeights := TFP16Matrix.Create(FConfig.VocabSize, FConfig.EmbedDim);
		FGradients := TDoubleMatrix.Create(FConfig.VocabSize, FConfig.EmbedDim);

		InitializeWeights; // uses Xavier uniform for embeddings
		AddToLog(Format('Initialized random weights (Xavier). Embeddings initialized: %dx%d = %d parameters',
			 [FConfig.VocabSize, FConfig.EmbedDim, GetParameterCount]));
	end;

	TokenDict.Free;
	FUpdateCount := 0;
end;

constructor TPascalGPTEmbeddings.CreateFromDataset;
var
	TokenDict: TDictionary<Integer, string>;
var
	TempWeights: TDoubleMatrix;
begin
	TempWeights := nil;
	TPascalGPTStorage.LoadEmbeddingsFromDB(FConfig, TokenDict, TempWeights);
	FWeights := TFP16Matrix.Create(FConfig.VocabSize, FConfig.EmbedDim);
	FWeights.FromDoubleMatrix(TempWeights);
	TempWeights.Free;

	if Assigned(FVocabulary) then
		FreeAndNil(FVocabulary);

	FVocabulary := TPascalGPTVocabulary.Create(TokenDict);
	FGradients := TDoubleMatrix.Create(FConfig.VocabSize, FConfig.EmbedDim, 0);
	FPositionalEncoding := TDoubleMatrix.Create(FConfig.MaxSeqLength, FConfig.EmbedDim, 0);

	FUpdateCount := 0;

end;

constructor TPascalGPTEmbeddings.Create(const AConfig: TEmbeddingConfig; Vocabulary: TPascalGPTVocabulary);
begin
	Create(AConfig); // Initialize base

	if AConfig.LoadFromCache then
	begin
		FVocabulary := Vocabulary; // Store reference
		Exit;
	end;

	if not Assigned(Vocabulary) then
		raise EArgumentException.Create('Vocabulary cannot be nil');

	if AConfig.VocabSize <> Vocabulary.Size then
		raise EArgumentException.CreateFmt('Config vocab size (%d) does not match vocabulary size (%d)',
			 [AConfig.VocabSize, Vocabulary.Size]);

	// NOTE: Do NOT call Create(AConfig) again here - it was already called above
	// and would leak the FWeights allocated in the first call
	FVocabulary := Vocabulary; // Store reference

	AddToLog(Format('Embeddings linked to vocabulary with %d tokens', [Vocabulary.Size]));
end;

destructor TPascalGPTEmbeddings.Destroy;
begin
	FWeights.Free;
	FWeightsDouble.Free;
	FGradients.Free;
	inherited;
end;

{ ===============================================================================
	Weight Initialization
	=============================================================================== }
procedure TPascalGPTEmbeddings.InitializeWeights(Seed: Integer = -1);
begin
	// FanIn = VocabSize (unused in torch formula), FanOut = EmbedDim
	// InitWeights treats FanOut as the scaling dimension for TorchEmbedding
	FWeights.InitWeights(FConfig.VocabSize, FConfig.EmbedDim, wimTorchEmbedding, Seed);

	ZeroGradients;
	AddToLog('Embedding Weights initialized using Torch Embedding (1/sqrt(EmbedDim)).');
end;
// begin
// // Xavier uniform for embeddings (fan_in = fan_out = EmbedDim)
// // TFP16Matrix.InitUniform takes Min/Max.
// // We need to calculate the limit manually or add Xavier support to TFP16Matrix.
// // Let's use InitUniform with calculated limit.
// var
// Limit: Double;
// Limit := Sqrt(6.0 / (FConfig.VocabSize + FConfig.EmbedDim)); // FanIn=Vocab? Or Embed? usually (Vocab+Embed)
// // Actually Xavier is typically for linear layers. For embeddings, often Uniform[-scale, scale].
// // Existing code used uiXavier enum which likely did the calculation.
// // Let's use the explicit calculation.
// FWeights.InitUniform(-Limit, Limit);
//
// ZeroGradients;
// AddToLog('Weight initialization completed');
// end;

{ ===============================================================================
	Forward Pass Implementation
	=============================================================================== }
function TPascalGPTEmbeddings.RunForwardPass(TokenId: Integer): TDoubleMatrix;
var
	i: Integer;
begin
	// Create output matrix: 1 x EmbedDim
	Result := TDoubleMatrix.Create(1, FConfig.EmbedDim);

	// Copy embedding weights for this token
	for i := 0 to FConfig.EmbedDim - 1 do
		if Assigned(FWeightsDouble) then
			Result[0, i] := FWeightsDouble[TokenId, i] // F1b: FP64 master while training
		else
			Result[0, i] := FWeights[TokenId, i]; // Implicit conversion FP16->Single->Double

	AddToLog(Format('Forward pass: token %d -> embedding vector', [TokenId]));
end;

function TPascalGPTEmbeddings.RunForwardSequence(const TokenIds: TArray<Integer>): TDoubleMatrix;
var
	Temp: TDoubleMatrix;
begin
	if Length(TokenIds) = 0 then
		raise EArgumentException.Create('TokenIds array is empty');

	// F1b: once the optimizer owns an FP64 master copy (FWeightsDouble), the lookup must read it;
	// reading the FP16 storage meant the embeddings never changed during training.
	if Assigned(FWeightsDouble) then
	begin
		Result := TDoubleMatrix.Create(FConfig.EmbedDim, Length(TokenIds));
		for var t := 0 to High(TokenIds) do
		begin
			if (TokenIds[t] < 0) or (TokenIds[t] >= FWeightsDouble.Width) then
			begin
				Result.Free;
				raise Exception.CreateFmt('RunForwardSequence: token id %d out of range (vocab %d)',
					[TokenIds[t], FWeightsDouble.Width]);
			end;
			for var d := 0 to FConfig.EmbedDim - 1 do
				Result[d, t] := FWeightsDouble[TokenIds[t], d];
		end;
		Exit;
	end;

	// MrMath's optimized col gather - single call, no loops
	// FWeights is TFP16Matrix. We added SubColMtx to extract to TDoubleMatrix.
	Temp := FWeights.SubColMtx(TokenIds);
	try
		Result := Temp.Transpose; // Caller must free this
	finally
		Temp.Free; // Free intermediate
	end;

	// AddToLog(Format('  - Forward sequence pass completed: %d tokens -> %dx%d matrix',	[Length(TokenIds), Result.Width, Result.Height]));
end;

{ ===============================================================================
	Backward Pass Implementation
	=============================================================================== }
procedure TPascalGPTEmbeddings.Backward(TokenId: Integer; const Gradient: TDoubleMatrix);
var
	i: Integer;
begin

	if (Gradient.Width <> 1) or (Gradient.Height <> FConfig.EmbedDim) then
		raise EArgumentException.CreateFmt('Gradient shape mismatch: expected 1x%d, got %dx%d',
			 [FConfig.EmbedDim, Gradient.Width, Gradient.Height]);

	// Accumulate gradients for this token
	for i := 0 to FConfig.EmbedDim - 1 do
		FGradients[TokenId, i] := FGradients[TokenId, i] + Gradient[0, i];

	AddToLog(Format('Backward pass: accumulated gradients for token %d', [TokenId]));
end;

procedure TPascalGPTEmbeddings.Backward(const TokenIds: TArray<Integer>; const Gradients: TDoubleMatrix);
var
	i, j, TokenId: Integer;
begin
	if Length(TokenIds) = 0 then
		raise EArgumentException.Create('TokenIds array is empty');

	if (Gradients.Width <> FConfig.EmbedDim) or (Gradients.Height <> Length(TokenIds)) then
		raise EArgumentException.CreateFmt('Gradients shape mismatch: expected [%dx%d], got [%dx%d]',
			 [Length(TokenIds), FConfig.EmbedDim, Gradients.Height, Gradients.Width]);

	// Accumulate gradients for each token
	for i := 0 to Length(TokenIds) - 1 do
	begin
		TokenId := TokenIds[i];
		for j := 0 to FConfig.EmbedDim - 1 do
			FGradients[TokenId, j] := FGradients[TokenId, j] + Gradients[j, i];
	end;

	// AddToLog(Format('Backward pass: accumulated gradients for %d tokens', [Length(TokenIds)]));
end;

procedure TPascalGPTEmbeddings.BackwardSequence(const TokenIds: TArray<Integer>; const Gradients: TDoubleMatrix);
begin
	// For now, same as Backward - can be enhanced for positional encoding later
	Backward(TokenIds, Gradients);
	// AddToLog('Backward sequence pass completed');
end;

{ ===============================================================================
	Training and Weight Updates
	=============================================================================== }
procedure TPascalGPTEmbeddings.UpdateWeights(LearningRate: Double);
var
	i, j: Integer;
begin
	if LearningRate <= 0 then
		raise EArgumentException.Create('Learning rate must be positive');

	// Apply gradients: weights = weights - learning_rate * gradients
	// FWeights is TFP16Matrix. FGradients is TDoubleMatrix.
	// We use AddScaled: Self := Self + Gradients * (-LearningRate)
	if Assigned(FWeightsDouble) then
	begin
		// The FP64 master is what the forward pass reads (F1b): update it, then mirror to FP16
		FWeightsDouble.AddScaledInPlace(FGradients, -LearningRate);
		FWeights.FromDoubleMatrix(FWeightsDouble);
	end
	else
		FWeights.AddScaled(FGradients, -LearningRate);

	Inc(FUpdateCount);
	AddToLog(Format('Weight update #%d completed with LR: %.6f', [FUpdateCount, LearningRate]));
end;

procedure TPascalGPTEmbeddings.ZeroGradients;
begin
	// Reset all gradients to zero
	FGradients.SetValue(0.0);
end;

procedure TPascalGPTEmbeddings.ApplyGradientClipping(MaxNorm: Double);
var
	i: Integer;
	GradNorm, Scale: Double;
	RowGradients: TDoubleMatrix;
begin
	if MaxNorm <= 0 then
		raise EArgumentException.Create('MaxNorm must be positive');

	// Apply gradient clipping per token (row-wise)
	for i := 0 to FConfig.VocabSize - 1 do
	begin
		// Calculate L2 norm of gradients for this token
		GradNorm := 0;
		for var j := 0 to FConfig.EmbedDim - 1 do
			GradNorm := GradNorm + Sqr(FGradients[i, j]);
		GradNorm := Sqrt(GradNorm);

		// Clip if necessary
		if GradNorm > MaxNorm then
		begin
			Scale := MaxNorm / GradNorm;
			for var j := 0 to FConfig.EmbedDim - 1 do
				FGradients[i, j] := FGradients[i, j] * Scale;
		end;
	end;

	AddToLog(Format('Gradient clipping applied with max norm: %.2f', [MaxNorm]));
end;

{ ===============================================================================
	Utility and Analysis Methods
	=============================================================================== }
function TPascalGPTEmbeddings.GetEmbedding(TokenId: Integer): TDoubleMatrix;
begin
	Result := RunForwardPass(TokenId);
end;

function TPascalGPTEmbeddings.GetEmbeddingVector(TokenId: Integer): TArray<Double>;
var
	i: Integer;
begin

	SetLength(Result, FConfig.EmbedDim);
	for i := 0 to FConfig.EmbedDim - 1 do
		Result[i] := FWeights[TokenId, i];
end;

function TPascalGPTEmbeddings.ComputeSimilarity(TokenId1, TokenId2: Integer): Double;
var
	Emb1, Emb2: TDoubleMatrix;
begin

	Emb1 := GetEmbedding(TokenId1);
	Emb2 := GetEmbedding(TokenId2);
	try
		Result := CosineSimilarity(Emb1, Emb2);
	finally
		Emb1.Free;
		Emb2.Free;
	end;
end;

procedure TPascalGPTEmbeddings.ShowStatistics;
var
	GradMean, GradStd: Double;
begin
	// Calculate basic statistics using MrMath
	GradMean := FGradients.GetMeanValue(False);
	GradStd := FGradients.GetStdValue(False);

	AddToLog('=== Embeddings Statistics ===');
	AddToLog(Format('Configuration: %dx%d (%d parameters)', [FConfig.VocabSize, FConfig.EmbedDim, GetParameterCount]));
	AddToLog(Format('Weight Statistics: Mean=%.6f, StdDev=%.3e', [FWeights.Mean, FWeights.StdDev]));
	AddToLog(Format('Gradient Statistics: Mean=%.6f, StdDev=%.3e', [GradMean, GradStd]));
	AddToLog(Format('Update Count: %d', [FUpdateCount]));
	if Assigned(FVocabulary) then
		AddToLog(Format('Vocabulary Integration: %d tokens', [FVocabulary.Size]))
	else
		AddToLog('Vocabulary Integration: None');
	AddToLog('');
end;

function EscapeAsciiPreview(const S: string; MaxLen: Integer = 24): string;
var
	i, count: Integer;
	c: Char;
begin
	// Show only printable ASCII; others as \xHH. Truncate long previews.
	Result := '';
	count := 0;
	for i := 1 to Length(S) do
	begin
		if count >= MaxLen then
		begin
			Result := Result + '…';
			Break;
		end;
		c := S[i];
		if (Ord(c) >= $20) and (Ord(c) <= $7E) then
		begin
			case c of
				'"':
					Result := Result + '\"';
				'\':
					Result := Result + '\\';
			else
				Result := Result + c;
			end;
		end
		else
			Result := Result + '\x' + IntToHex(Ord(c), 2);
		Inc(count);
	end;
end;

function HexOfUtf8(const S: string; MaxBytes: Integer = 16): string;
var
	B: TBytes;
	i, n: Integer;
begin
	// Hex dump of the UTF-8 bytes for auditing non-ASCII tokens.
	B := TEncoding.UTF8.GetBytes(S);
	n := Length(B);
	if n > MaxBytes then
		n := MaxBytes;
	Result := '';
	for i := 0 to n - 1 do
	begin
		if i > 0 then
			Result := Result + ' ';
		Result := Result + IntToHex(B[i], 2);
	end;
	if Length(B) > MaxBytes then
		Result := Result + ' …';
end;

procedure TPascalGPTEmbeddings.ShowDetailedStats;
begin
	ShowStatistics;
	WriteLn;
	AddToLog('=== Sample Embeddings ===');

	if Assigned(FVocabulary) then
	begin
		// Show embeddings for some common tokens
		var
		startId := Vocabulary.SpecialTokens.count + 256; // byte-level base;
		var
		endId := Min(startId + 9, FConfig.VocabSize - 1);

		for var i := startId to endId do
		begin
			var
			tokenStr := FVocabulary.GetToken(i);
			var
			asciiPrev := EscapeAsciiPreview(tokenStr, 24);
			var
			hexBytes := HexOfUtf8(tokenStr, 16);

			var
			emb := GetEmbeddingVector(i);
			AddToLog(Format('Token ascii="%s" hex=[%s] (id:%d): [%.3f, %.3f, %.3f, ...]', [asciiPrev, hexBytes, i, emb[0],
				 emb[1], emb[2]]));
		end;

	end
	else
	begin
		AddToLog('No vocabulary linked - showing token IDs only');
		for var i := 0 to Min(4, FConfig.VocabSize - 1) do
		begin
			var
			EmbVec := GetEmbeddingVector(i);
			AddToLog(Format('Token ID %d: [%.3f, %.3f, %.3f, ...]', [i, EmbVec[0], EmbVec[1], EmbVec[2]]));
		end;
	end;

end;

{ ===============================================================================
	Validation Methods
	=============================================================================== }
function TPascalGPTEmbeddings.ValidateEmbeddings: Boolean;
var
	WeightMean, WeightStd, WeightMin, WeightMax: Double;
	MeanMatrix, StdMatrix: TDoubleMatrix; // <-- Temporary holders
begin


	Result := False; // Default to false
	MeanMatrix := nil;
	StdMatrix := nil;

	// Check if FWeights is initialized BEFORE entering try block
	if not Assigned(FWeights) then
	begin
		AddToLog('Validation failed: FWeights is not initialized');
		Exit;
	end;

	try

		// Check matrix dimensions
		if (FWeights.Width <> FConfig.VocabSize) or (FWeights.Height <> FConfig.EmbedDim) then
		begin
			AddToLog('Validation failed: Weight matrix dimensions incorrect');
			Result := False;
			Exit;
		end;

		// Capture temporary matrices and free them
		// FWeights is TFP16Matrix. It has Mean() returning Single.
		// It doesn't have Mean(False) returning a matrix.
		// We need to adapt validation logic.
		WeightMean := FWeights.Mean;
		WeightStd := 0.0; // Placeholder

		// MeanMatrix := FWeights.Mean(False);
		// StdMatrix := FWeights.Std(False);

		// WeightMean := MeanMatrix.Vec[0];
		// WeightStd := StdMatrix.Vec[0];

		// Check for NaN or infinite values
		if IsNaN(WeightMean) or IsInfinite(WeightMean) or IsNaN(WeightStd) or IsInfinite(WeightStd) then
		begin
			AddToLog('Validation failed: NaN or infinite values detected');
			Result := False;
			Exit;
		end;

		// Check reasonable weight range
		if (Abs(WeightMean) > 1.0) or (WeightStd > 2.0) then
		begin
			AddToLog(Format('Warning: Unusual weight statistics - Mean: %.3f, StdDev: %.3e', [WeightMean, WeightStd]));
		end;

		if Result then
			AddToLog('Embeddings validation passed');

	except
		on E: Exception do
		begin
			AddToLog('Validation failed with exception: ' + E.Message);
			Result := False;
		end;
	end;

	// Free temporary matrices
	if Assigned(MeanMatrix) then
		MeanMatrix.Free;
	if Assigned(StdMatrix) then
		StdMatrix.Free;
end;

procedure TPascalGPTEmbeddings.TestForward(const TestTokenIds: TArray<Integer>);
var
	Output: TDoubleMatrix;
	i: Integer;
begin
	AddToLog(Format('Testing forward pass with %d tokens', [Length(TestTokenIds)]));

	try
		Output := RunForwardSequence(TestTokenIds);
		try
			AddToLog(Format('Forward test successful: Width=%d x Height=%d output', [Output.Width, Output.Height]));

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
	Export and Persistence
	=============================================================================== }
procedure TPascalGPTEmbeddings.ExportWeights(const FileName: string);
var
	Output: TStringList;
	i, j: Integer;
	TokenName: string;
begin
	Output := TStringList.Create;
	try
		Output.Add('# PascalGPT Embeddings Export');
		Output.Add(Format('# Generated: %s', [DateTimeToStr(Now)]));
		Output.Add(Format('# Configuration: %dx%d', [FConfig.VocabSize, FConfig.EmbedDim]));
		Output.Add('# Format: TokenID Token Weight0 Weight1 ... WeightN');
		Output.Add('');

		for i := 0 to FConfig.VocabSize - 1 do
		begin
			// Get token name if vocabulary is available
			if Assigned(FVocabulary) then
				TokenName := FVocabulary.GetToken(i)
			else
				TokenName := Format('Token_%d', [i]);

			// Build weight line
			var
			Line := Format('%d %s', [i, TokenName]);
			for j := 0 to FConfig.EmbedDim - 1 do
				Line := Line + Format(' %.6f', [FWeights[i, j]]);

			Output.Add(Line);
		end;

		Output.SaveToFile(FileName);
		AddToLog(Format('Weights exported to: %s', [FileName]));
	finally
		Output.Free;
	end;
end;

{ ===============================================================================
	Private Helper Methods
	=============================================================================== }
function TPascalGPTEmbeddings.GetParameterCount: Integer;
begin
	Result := FConfig.VocabSize * FConfig.EmbedDim;
end;

class procedure TPascalGPTEmbeddings.AddToLog(const AText: string; Display: Boolean = true);
begin
	if Display then
		WriteLn(AText);
	if Assigned(FLogger) then
		FLogger.Add(AText);
end;

{ ===============================================================================
	Utility Functions
	=============================================================================== }
function CosineSimilarity(const Vec1, Vec2: TDoubleMatrix): Double;
var
	DotProduct, Norm1, Norm2: Double;
begin
	// Validate dimensions
	if (Vec1.Width <> Vec2.Width) or (Vec1.Height <> Vec2.Height) then
		raise EArgumentException.Create('Vector dimensions must match');

	// Dot product
	DotProduct := Vec1.ElementWiseMult(Vec2).Sum;

	// Norms
	Norm1 := Sqrt(Vec1.ElementWiseMult(Vec1).Sum);
	Norm2 := Sqrt(Vec2.ElementWiseMult(Vec2).Sum);

	// Handle zero-norm edge case
	if (Norm1 = 0) or (Norm2 = 0) then
		Exit(0);

	Result := DotProduct / (Norm1 * Norm2);
end;

function EuclideanDistance(const Vec1, Vec2: TDoubleMatrix): Double;
begin
	// Validate dimensions
	if (Vec1.Width <> Vec2.Width) or (Vec1.Height <> Vec2.Height) then
		raise EArgumentException.Create('Vector dimensions must match');

	// Compute ||Vec1 - Vec2||
	Result := Sqrt(Vec1.Sub(Vec2).ElementWiseMult(Vec1.Sub(Vec2)).Sum);
end;

function XavierInitialization(Rows, Cols: Integer): Double;
begin
	Result := System.Sqrt(2.0 / (Rows + Cols));
end;

{ TFeedForward - Internal Embeddings Simple FF tester }
procedure TPascalGPTEmbeddings.InitializePositionalEncoding(MaxSeqLength: Integer);
begin
	FMaxSeqLength := MaxSeqLength;
	if Assigned(FPositionalEncoding) then
		FPositionalEncoding.Free;

	if FConfig.UseAbsolutePositionalEncoding then
	begin
		FPositionalEncoding := CreateSinusoidalPositionalEncoding(MaxSeqLength, FConfig.EmbedDim);
		AddToLog(Format('Positional encoding initialized for max length: %d', [MaxSeqLength]));
	end
	else
	begin
		FPositionalEncoding := nil;
		AddToLog('Absolute positional encoding disabled (UseAbsolutePositionalEncoding=False).');
	end;
end;

function TPascalGPTEmbeddings.CreateSinusoidalPositionalEncoding(SeqLength, EmbedDim: Integer): TDoubleMatrix;
var
	i, j: Integer;
	Position: Integer;
	DimIndex: Integer;
	Angle: Double;
begin
	Result := TDoubleMatrix.Create(SeqLength, EmbedDim);

	for i := 0 to SeqLength - 1 do
	begin
		Position := i;
		for j := 0 to EmbedDim - 1 do
		begin
			DimIndex := j;

			// Sinusoidal positional encoding formula
			Angle := Position / Power(10000, (2 * (DimIndex div 2)) / EmbedDim);

			if DimIndex mod 2 = 0 then
				Result[i, j] := Sin(Angle) // Even dimensions use sine
			else
				Result[i, j] := Cos(Angle); // Odd dimensions use cosine
		end;
	end;
end;

function TPascalGPTEmbeddings.ForwardWithPositionalEncoding(const TokenIds: TArray<Integer>): TDoubleMatrix;
var
	TokenEmbeddings: TDoubleMatrix;
begin
	if not Assigned(FPositionalEncoding) then
		InitializePositionalEncoding(FConfig.MaxSeqLength);

	// Get token embeddings
	TokenEmbeddings := RunForwardSequence(TokenIds);
	if FConfig.UseAbsolutePositionalEncoding then
	begin
		try
			// Apply positional encoding (returns a NEW matrix)
			Result := ApplyPositionalEncoding(TokenEmbeddings, 0);
			AddToLog(Format('Forward with positional encoding: %d tokens', [Length(TokenIds)]));
		finally
			TokenEmbeddings.Free;
		end;
	end
	else
	begin
		AddToLog(Format('Forward with absolute positional encoding disabled: %d tokens', [Length(TokenIds)]));
		Result := TokenEmbeddings; // Direct return, ownership transferred to caller
	end;
end;

function TPascalGPTEmbeddings.ForwardWithPositionalEncoding(TokenId: Integer; Position: Integer): TDoubleMatrix;
var
	TokenEmbedding: TDoubleMatrix;
	i: Integer;
begin

	if not Assigned(FPositionalEncoding) then
		InitializePositionalEncoding(FConfig.MaxSeqLength);

	if Position >= FMaxSeqLength then
		raise EArgumentOutOfRangeException.CreateFmt('Position %d exceeds max sequence length %d',
			 [Position, FMaxSeqLength]);

	// Get single token embedding
	TokenEmbedding := RunForwardPass(TokenId);
	try
		Result := TDoubleMatrix.Create(1, FConfig.EmbedDim);

		if FConfig.UseAbsolutePositionalEncoding then
		begin
			// Add positional encoding
			for i := 0 to FConfig.EmbedDim - 1 do
				Result[0, i] := TokenEmbedding[0, i] + FPositionalEncoding[Position, i];
		end
		else
		begin
			// Just copy
			for i := 0 to FConfig.EmbedDim - 1 do
				Result[0, i] := TokenEmbedding[0, i];
		end;

	finally
		TokenEmbedding.Free;
	end;
end;

function TPascalGPTEmbeddings.ApplyPositionalEncoding(const Embeddings: TDoubleMatrix; StartPosition: Integer)
	 : TDoubleMatrix;
var
	i, j: Integer;
	Position: Integer;
begin
	if not Assigned(FPositionalEncoding) then
		raise Exception.Create('Positional encoding not initialized');

	Result := TDoubleMatrix.Create(Embeddings.Width, Embeddings.Height);

	for i := 0 to Embeddings.Width - 1 do
	begin
		Position := StartPosition + i;
		if Position >= FMaxSeqLength then
			Position := FMaxSeqLength - 1; // Clamp to max length

		for j := 0 to Embeddings.Height - 1 do
			Result[i, j] := Embeddings[i, j] + FPositionalEncoding[Position, j];
	end;
end;

{ ===============================================================================
	Batch Processing Methods
	=============================================================================== }
function TPascalGPTEmbeddings.ForwardBatch(const BatchTokenIds: TArray<TArray<Integer>>; PadTokenId: Integer)
	 : TDoubleMatrix;
var
	MaxLength, BatchSize: Integer;
	PaddedBatch: TArray<TArray<Integer>>;
	AllTokens: TList<Integer>;
	i, j: Integer;
begin
	BatchSize := Length(BatchTokenIds);
	if BatchSize = 0 then
		raise EArgumentException.Create('Empty batch provided');

	// Find maximum sequence length in batch
	MaxLength := 0;
	for i := 0 to BatchSize - 1 do
		if Length(BatchTokenIds[i]) > MaxLength then
			MaxLength := Length(BatchTokenIds[i]);

	// Pad all sequences to same length
	SetLength(PaddedBatch, BatchSize);
	AllTokens := TList<Integer>.Create;
	try
		for i := 0 to BatchSize - 1 do
		begin
			SetLength(PaddedBatch[i], MaxLength);

			// Copy original tokens
			for j := 0 to Length(BatchTokenIds[i]) - 1 do
			begin
				PaddedBatch[i][j] := BatchTokenIds[i][j];
				AllTokens.Add(BatchTokenIds[i][j]);
			end;

			// Pad remaining positions
			for j := Length(BatchTokenIds[i]) to MaxLength - 1 do
			begin
				PaddedBatch[i][j] := PadTokenId;
				AllTokens.Add(PadTokenId);
			end;
		end;

		// Process all tokens at once
		Result := RunForwardSequence(AllTokens.ToArray);

		// Apply absolute positional encoding if enabled
		if FConfig.UseAbsolutePositionalEncoding then
		begin
			if not Assigned(FPositionalEncoding) then
				InitializePositionalEncoding(FConfig.MaxSeqLength);

			for i := 0 to BatchSize - 1 do
			begin
				for j := 0 to MaxLength - 1 do
				begin
					// Calculate flat index in the result matrix
					// The Result matrix is [NumTokens x EmbedDim]
					// Row index in MrMath is the second dimension (Height)
					var TokenIdx := i * MaxLength + j;
					
					// Apply positional encoding for this position
					for var d := 0 to FConfig.EmbedDim - 1 do
						Result[d, TokenIdx] := Result[d, TokenIdx] + FPositionalEncoding[j, d];
				end;
			end;
		end;

	finally
		AllTokens.Free;
	end;
end;

function TPascalGPTEmbeddings.ForwardBatchWithMask(const BatchTokenIds: TArray<TArray<Integer>>; PadTokenId: Integer)
	 : TPair<TDoubleMatrix, TDoubleMatrix>;
var
	Embeddings, Mask: TDoubleMatrix;
	BatchSize, MaxLength: Integer;
	i, j: Integer;
begin
	BatchSize := Length(BatchTokenIds);
	MaxLength := 0;

	// Find max length
	for i := 0 to BatchSize - 1 do
		if Length(BatchTokenIds[i]) > MaxLength then
			MaxLength := Length(BatchTokenIds[i]);

	// Get embeddings
	Embeddings := ForwardBatch(BatchTokenIds, PadTokenId);

	// Create attention mask (1 for real tokens, 0 for padding)
	Mask := TDoubleMatrix.Create(BatchSize, MaxLength);
	try
		for i := 0 to BatchSize - 1 do
			for j := 0 to MaxLength - 1 do
				if j < Length(BatchTokenIds[i]) then
					Mask[i, j] := 1.0
				else
					Mask[i, j] := 0.0;

		Result := TPair<TDoubleMatrix, TDoubleMatrix>.Create(Embeddings, Mask);

	except
		Mask.Free;
		raise;
	end;
end;

{ ===============================================================================
	Similarity and Analysis Methods
	=============================================================================== }
function TPascalGPTEmbeddings.FindSimilarTokens(TokenId: Integer; TopK: Integer): TArray<TPair<Integer, Double>>;
var
	TargetEmbedding: TArray<Double>;
	Similarities: TList<TPair<Integer, Double>>;
	i: Integer;
	CurrentEmbedding: TArray<Double>;
	Similarity: Double;
begin

	TargetEmbedding := GetEmbeddingVector(TokenId);

	Similarities := TList < TPair < Integer, Double >>.Create;
	try
		// Compare with all other tokens
		for i := 0 to FConfig.VocabSize - 1 do
		begin
			if i <> TokenId then
			begin
				CurrentEmbedding := GetEmbeddingVector(i);
				Similarity := ComputeCosineSimilarity(TargetEmbedding, CurrentEmbedding);
				Similarities.Add(TPair<Integer, Double>.Create(i, Similarity));
			end;
		end;

		// Sort by similarity (descending)
		Similarities.Sort(TComparer < TPair < Integer, Double >>.Construct(
			function(const A, B: TPair<Integer, Double>): Integer
			begin
				if B.Value > A.Value then
					Result := 1
				else if B.Value < A.Value then
					Result := -1
				else
					Result := 0;
			end));

		// Return top K
		SetLength(Result, Min(TopK, Similarities.count));
		for i := 0 to Length(Result) - 1 do
			Result[i] := Similarities[i];

		AddToLog(Format('Found %d similar tokens for token %d', [Length(Result), TokenId]));

	finally
		Similarities.Free;
	end;
end;

function TPascalGPTEmbeddings.ComputeTokenSimilarityMatrix(const TokenIds: TArray<Integer>): TDoubleMatrix;
var
	i, j: Integer;
	Embedding1, Embedding2: TArray<Double>;
	Similarity: Double;
begin
	Result := TDoubleMatrix.Create(Length(TokenIds), Length(TokenIds));

	for i := 0 to Length(TokenIds) - 1 do
	begin
		Embedding1 := GetEmbeddingVector(TokenIds[i]);

		for j := 0 to Length(TokenIds) - 1 do
		begin
			if i = j then
				Result[i, j] := 1.0 // Self-similarity
			else
			begin
				Embedding2 := GetEmbeddingVector(TokenIds[j]);
				Similarity := ComputeCosineSimilarity(Embedding1, Embedding2);
				Result[i, j] := Similarity;
			end;
		end;
	end;
end;

function TPascalGPTEmbeddings.ComputeCosineSimilarity(const Vec1, Vec2: TArray<Double>): Double;
var
	DotProduct, Norm1, Norm2: Double;
	i: Integer;
begin
	if Length(Vec1) <> Length(Vec2) then
		raise EArgumentException.Create('Vector dimensions must match');

	DotProduct := 0;
	Norm1 := 0;
	Norm2 := 0;

	for i := 0 to Length(Vec1) - 1 do
	begin
		DotProduct := DotProduct + Vec1[i] * Vec2[i];
		Norm1 := Norm1 + Sqr(Vec1[i]);
		Norm2 := Norm2 + Sqr(Vec2[i]);
	end;

	Norm1 := Sqrt(Norm1);
	Norm2 := Sqrt(Norm2);

	if (Norm1 = 0) or (Norm2 = 0) then
		Result := 0
	else
		Result := DotProduct / (Norm1 * Norm2);
end;

function TPascalGPTEmbeddings.AnalyzeEmbeddingSpace: string;
var
	WeightMean, WeightStd, WeightMin, WeightMax: Double;
	SampleSize: Integer;
	i, j: Integer;
	Sum, SumSquares: Double;
	count: Integer;
	Value: Double;
begin
	SampleSize := Min(1000, FConfig.VocabSize * FConfig.EmbedDim);
	Sum := 0;
	SumSquares := 0;
	count := 0;
	WeightMin := FWeights[0, 0];
	WeightMax := FWeights[0, 0];

	// Sample embedding values for statistics
	for i := 0 to Min(31, FConfig.VocabSize - 1) do
	begin
		for j := 0 to FConfig.EmbedDim - 1 do
		begin
			Value := FWeights[i, j];
			Sum := Sum + Value;
			SumSquares := SumSquares + Sqr(Value);

			if Value < WeightMin then
				WeightMin := Value;
			if Value > WeightMax then
				WeightMax := Value;

			Inc(count);
			if count >= SampleSize then
				Break;
		end;
		if count >= SampleSize then
			Break;
	end;

	WeightMean := Sum / count;
	WeightStd := Sqrt((SumSquares / count) - Sqr(WeightMean));

	Result := Format('Embedding Space Analysis:'#13#10 + 'Sample size: %d values'#13#10 + 'Mean: %.6f'#13#10 +
		 'Std Dev: %.6f'#13#10 + 'Min: %.6f'#13#10 + 'Max: %.6f'#13#10 + 'Range: %.6f',
		 [count, WeightMean, WeightStd, WeightMin, WeightMax, WeightMax - WeightMin]);
end;

{ ===============================================================================
	Token Masking and Special Handling
	=============================================================================== }
function TPascalGPTEmbeddings.MaskEmbeddings(const Embeddings: TDoubleMatrix; const MaskIndices: TArray<Integer>)
	 : TDoubleMatrix;
var
	i, j, MaskIdx: Integer;
	ShouldMask: Boolean;
begin
	Result := TDoubleMatrix.Create(Embeddings.Width, Embeddings.Height);

	// Copy embeddings
	for i := 0 to Embeddings.Width - 1 do
	begin
		// Check if this position should be masked
		ShouldMask := False;
		for MaskIdx in MaskIndices do
			if i = MaskIdx then
			begin
				ShouldMask := true;
				Break;
			end;

		for j := 0 to Embeddings.Height - 1 do
		begin
			if ShouldMask then
				Result[i, j] := 0.0 // Mask with zeros
			else
				Result[i, j] := Embeddings[i, j];
		end;
	end;
end;

function TPascalGPTEmbeddings.ApplyDropout(const Embeddings: TDoubleMatrix; DropoutRate: Double): TDoubleMatrix;
var
	i, j: Integer;
	KeepProb: Double;
begin
	if (DropoutRate <= 0) or (DropoutRate >= 1) then
	begin
		// No dropout, return copy
		Result := TDoubleMatrix.Create(Embeddings.Width, Embeddings.Height);
		for i := 0 to Embeddings.Width - 1 do
			for j := 0 to Embeddings.Height - 1 do
				Result[i, j] := Embeddings[i, j];
		Exit;
	end;

	Result := TDoubleMatrix.Create(Embeddings.Width, Embeddings.Height);
	KeepProb := 1.0 - DropoutRate;

	for i := 0 to Embeddings.Width - 1 do
		for j := 0 to Embeddings.Height - 1 do
			if Random > DropoutRate then
				Result[i, j] := Embeddings[i, j] / KeepProb // Scale by keep probability
			else
				Result[i, j] := 0.0; // Drop out
end;

function TPascalGPTEmbeddings.GetSpecialTokenEmbedding(const TokenName: string): TDoubleMatrix;
var
	TokenId: Integer;
begin
	// Map special token names to IDs
	if TokenName = '<PAD>' then
		TokenId := Ord(TSpecialToken.stPAD)
	else if TokenName = '<UNK>' then
		TokenId := Ord(TSpecialToken.stUNK)
	else if TokenName = '<BOS>' then
		TokenId := Ord(TSpecialToken.stBOS)
	else if TokenName = '<EOS>' then
		TokenId := Ord(TSpecialToken.stEOS)
	else
		raise EArgumentException.CreateFmt('Unknown special token: %s', [TokenName]);

	Result := GetEmbedding(TokenId);
end;

{ ===============================================================================
	Integration Helpers
	=============================================================================== }
function TPascalGPTEmbeddings.PrepareForTransformer(const TokenIds: TArray<Integer>; MaxSeqLength: Integer)
	 : TDoubleMatrix;
var
	PaddedTokens: TArray<Integer>;
	i: Integer;
begin
	// Pad or truncate to desired length
	SetLength(PaddedTokens, MaxSeqLength);

	for i := 0 to MaxSeqLength - 1 do
	begin
		if i < Length(TokenIds) then
			PaddedTokens[i] := TokenIds[i]
		else
			PaddedTokens[i] := Ord(TSpecialToken.stPAD); // Pad with PAD token
	end;

	// Get embeddings with positional encoding
	if Assigned(FPositionalEncoding) then
		Result := ForwardWithPositionalEncoding(PaddedTokens)
	else
		Result := RunForwardSequence(PaddedTokens);

	AddToLog(Format('Prepared sequence for transformer: %d -> %d tokens', [Length(TokenIds), MaxSeqLength]));
end;

procedure TPascalGPTEmbeddings.WarmupEmbeddings(NumSamples: Integer);
var
	i: Integer;
	TokenId: Integer;
	TestEmbedding: TDoubleMatrix;
begin
	AddToLog(Format('Warming up embeddings with %d samples...', [NumSamples]));

	for i := 0 to NumSamples - 1 do
	begin
		TokenId := Random(FConfig.VocabSize);
		TestEmbedding := GetEmbedding(TokenId);
		TestEmbedding.Free;
	end;

	AddToLog('Embedding warmup completed');
end;

procedure TPascalGPTEmbeddings.SyncFP16FromMaster;
begin
	if Assigned(FWeightsDouble) then
		FWeights.FromDoubleMatrix(FWeightsDouble);
end;

function TPascalGPTEmbeddings.GetTrainableTensors: TArray<TTrainableTensor>;
var
	Tensor: TTrainableTensor;
begin
	// Create the persistent FP64 master on first use, seeded from FP16. Later calls must NOT
	// re-copy from FP16: that would silently discard all training done so far.
	if not Assigned(FWeightsDouble) then
	begin
		FWeightsDouble := TDoubleMatrix.Create(FConfig.VocabSize, FConfig.EmbedDim);
		FWeights.ToDoubleMatrixInPlace(FWeightsDouble);
	end;

	SetLength(Result, 1);
	FillChar(Tensor, SizeOf(Tensor), 0);
	Tensor.Name := 'Embeddings.Weights';
	Tensor.Weight := FWeightsDouble;
	Tensor.Grad := FGradients;
	Tensor.d_Weight := 0;
	Tensor.d_Grad := 0;
	Tensor.WeightSize := 0;
	Tensor.IsOnGPU := False;
	Tensor.GradIsOnGPU := False;
	Result[0] := Tensor;
end;

end.
