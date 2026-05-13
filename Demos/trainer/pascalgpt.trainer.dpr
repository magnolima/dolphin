{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	PascalGPT_Demo
	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	*** Warning ***
	***  This code should be compiled for 64bit ***
	=============================================================================== }
program pascalgpt.trainer;
//
// Chroma support is used here as proof of use, right now this demo simply
// saves the embeddings into the collection, so no further use is made with that data
// If you have it installed and would like to use, go ahead with the missing implementations
{ .$DEFINE UseChromaDB }
//

uses
{$IFDEF UseFastMM}
	FastMM4,
{$ENDIF }
	Windows,
	System.SysUtils,
	System.Classes,
	System.JSON,
	System.StrUtils,
	System.IOUtils,
	System.Diagnostics,
	System.Generics.Collections,
	System.Threading,
	ShellAPI,
	Math,
	Matrix,
	pascalgpt.FP16Matrix,
	pascalgpt.CUDA,
	pascalgpt.CUDA.Kernels,
	pascalgpt.CUDA.Math,
	pascalgpt.ChromaDB,
	pascalgpt.Types,
	pascalgpt.Helpers,
	pascalgpt.Helper.Configuration,
	pascalgpt.Dataset,
	pascalgpt.DatasetUtils,
	pascalgpt.Vocabulary,
	pascalgpt.BPETokenizer,
	pascalgpt.Embeddings,
	pascalgpt.Storage,
	pascalgpt.FeedForward,
	pascalgpt.TransformerBlock,
	pascalgpt.Attention.Training,
	pascalgpt.Attention.Inference,
	pascalgpt.Optimizer,
	pascalgpt.Model,
	pascalgpt.Training,
	pascalgpt.Training.Logger,
	DataModule in 'DataModule.pas' {DM: TDataModule};

const
	MODEL_PATH = 'model';
	SYSTEM_PROMPT = {$INCLUDE 'system_prompt_model_tunning.txt'};
	LLM_DAS_MODEL = 'gpt-oss:20b-cloud';

var
	Dataset: TPascalGPTDataset;
	Vocabulary: TPascalGPTVocabulary;
	Embeddings: TPascalGPTEmbeddings;
	Model: TPascalGPTModel;
	ModelPath: String;
	EmbeddingConfig: TEmbeddingConfig;
	TransformerConfig: TTransformerConfig;
	TrainingConfig: TTrainingConfig;
	Stopwatch: TStopwatch;
	CudaAvailable: Boolean;
	IsHealthDataset: Boolean;
	Logger: TStringList;
	ConfigFile: String;
	TrainConfigFile: String;
	DatasetFilename: String;
	VocabMinFrequency: Integer;
	FullLogLevel: Boolean;
	InterruptReceived: Boolean = False;
	LNumHeads: Integer = 4;
	LEmbedDim: Integer = 128;
	LMaxSeqLength: Integer = 128;
	LNumLayers: Integer = 4;
	LDropoutRate: Single = 0.0;
	LInitScale: Single = 0.02;

procedure DisplayHelp;
begin
	Writeln('Dolphin 🐬 PascalGPT Demo - Usage:');
	Writeln('  PascalGPT_Demo.exe [options] <dataset_filename>');
	Writeln('');
	Writeln('Options:');
	Writeln('  -c <file>       Load configuration from JSON file (default: config.json)');
	Writeln('  -train <file>   Load training configuration overrides from JSON file');
	Writeln('  -listgpu        List available CUDA GPUs and exit');
	Writeln('');
	Writeln('Example:');
	Writeln('  PascalGPT_Demo.exe -c config.debug.json -train config.train.json dataset.txt');
	Writeln('');
end;

procedure AddToLog(const AText: string); overload;
begin
	Writeln(AText);
	if Assigned(Logger) then
		Logger.Add(AText);
end;

// Ctrl+C interrupt handler
function ConsoleCtrlHandler(dwCtrlType: DWORD): BOOL; stdcall;
begin
	Result := False; // Allow default handler to run
	if (dwCtrlType = CTRL_C_EVENT) or (dwCtrlType = CTRL_BREAK_EVENT) then
	begin
		if not InterruptReceived then
		begin
			InterruptReceived := True;
			Writeln('');
			Writeln('*** Interrupt received (Ctrl+C) - Stopping training...');
			Writeln('*** Please wait for the current step to finish for a clean exit...');
		end;
		Result := True; // Signal we handled it (prevents immediate process kill)
	end;
end;

procedure CreateModelPath;
var
	destconfig: string;
begin
	// we are going to copy the current config.json to the model folder
	// next time if user chooses to continue the training that config will be used
	// instead of the .\config.json, however we are using the {datasetname}.json
	// this is due config.json into the model is already the expected file name for the safetensor
	ForceDirectories(ModelPath);
	destconfig := TPath.Combine(ModelPath, Dataset.DatasetName + '.json');
	if not FileExists(destconfig) then
		TFile.Copy(ConfigFile, destconfig);
	// default is the same but for continuation to training we should use the configuration model
	// into the folder
	ConfigFile := destconfig;
end;

function PrepareCorpusPipeline: Boolean;
begin

	Result := False;
	if DatasetFilename = '' then
	begin
		AddToLog('Error, missing dataset file name (text file)');
		exit;
	end
	else
	begin
		Stopwatch.Start;

		if FileExists(DatasetFilename) then
		begin

			Dataset.DatasetName := ExtractFileName(DatasetFilename);
			Dataset.DatasetName := StringReplace(Dataset.DatasetName, TPath.GetExtension(Dataset.DatasetName), '', []);
			ModelPath := '.' + TPath.DirectorySeparatorChar + MODEL_PATH + TPath.DirectorySeparatorChar + Dataset.DatasetName
				 + TPath.DirectorySeparatorChar;
			//

			CreateModelPath();

			// init logger for console visualization - this will be overwrited when the train itself starts
			// but prevent the console get a blank page
			var
			LogFileName := Format('%straining_%s_%s.jsonl', [ModelPath, FormatDateTime('yyyymmdd_hhnnss', Now),
				 Dataset.DatasetName]);
			var
			FTrainingLogger := TTrainingLogger.Create(LogFileName, 10);
			TrainingConfig.DatasetName := ExtractFileName(DatasetFilename);
			FTrainingLogger.LogMetadata(TrainingConfig, EmbeddingConfig.VocabSize, EmbeddingConfig.EmbedDim,
				 TransformerConfig.NumLayers, TransformerConfig.NumHeads, TransformerConfig.MaxSeqLength);
			FTrainingLogger.Free;

			Dataset.LoadFromTextFile(DatasetFilename, TrainingConfig.CSVTextColumn);
			AddToLog(Format('Successfully processed %d examples', [Dataset.Examples.Count]));
			AddToLog(Format('Final vocabulary size: %d unique words', [Dataset.UniqueWords]));
			AddToLog(Format('Total words processed: %d', [Dataset.TotalWords]));
			if Dataset.TotalWords > MIN_BPE_TOTAL_WORDS then
			begin
				// Display text type diverstiy
				TPascalGPTDatasetUtils.Logger := Logger;
				var
				CorpusDiversity := TPascalGPTDatasetUtils.AnalyzeCorpusDiversity(Dataset.TotalWords, Dataset.UniqueWords);
				AddToLog(Format('* Corpus Diversity: β=%0.2f %s - %s', [CorpusDiversity.BetaValue, CorpusDiversity.Description,
					 CorpusDiversity.Classification]));
			end
			else
			begin
				Stopwatch.Stop;
				AddToLog(Format(' >> Total words processed are insufficient, minimum: %d. Operation aborted.',
					 [MIN_BPE_TOTAL_WORDS]));
				exit;
			end
		end
		else
		begin
			Stopwatch.Stop;
			AddToLog('Dataset file doesn''t exists');
			exit;
		end;
	end;

	AddToLog(Format('Dataset stats: samples=%d | vocab_types=%d | tokens=%d', [Dataset.ExampleCount, Dataset.UniqueWords,
		 Dataset.TotalWords]));

	AddToLog(' -> Building vocabulary');
	var
		MinFrequency: Integer := 0; // 0 = exaustive run / 1 = strict / 2 ... well, this affects the merge

	Vocabulary := TPascalGPTVocabulary.CreateFromDataset(Dataset, MinFrequency, EmbeddingConfig.VocabSize);

	// Early exit for TokenizerOnly objective
	if TrainingConfig.TrainingObjective = toTokenizerOnly then
	begin
		AddToLog('');
		AddToLog('Training objective reached: TokenizerOnly');
		AddToLog('Exporting tokenizer files...');
		TPascalGPTStorage.ExportHFVocabMerges(ModelPath);
		AddToLog('Exported: vocab.json, merges.txt');
		AddToLog('Pipeline terminated successfully.');
		AddToLog('=================================');
		Result := True;
		exit;
	end;

	// For sentence embeddings: skip corpus processing, just load pairs
	if TrainingConfig.TrainingObjective = toSentenceEmbeddings then
	begin
		AddToLog('');
		AddToLog('Training objective: Sentence Embeddings');
		AddToLog(Format('Loading sentence pairs from: %s', [DatasetFilename]));

		// Pairs will be loaded in TrainingModel() when needed
		// Just set up basic dataset name for model path
		Dataset.DatasetName := ExtractFileName(DatasetFilename);
		Dataset.DatasetName := StringReplace(Dataset.DatasetName, TPath.GetExtension(Dataset.DatasetName), '', []);

		// Result := True; // REMOVED: Correction for Issue in ValidateEmbeddings() line 613, FWeights are not initialized.
		// Exit;
	end;

	AddToLog(' -> Creating embeddings');
	// Embeddings configuration
	// Update EmbeddingConfig with vocabulary size
	EmbeddingConfig.VocabSize := Vocabulary.Size;
	EmbeddingConfig.Source := DatasetFilename; // Ensure source is set to current dataset
	Vocabulary.ShowDetailedStats;
	// Embeddings configuration already loaded

	EmbeddingConfig.LoadFromCache := False; // force create new cache database
	AddToLog(' -> Initializing and running embeddings');
	Embeddings := TPascalGPTEmbeddings.Create(EmbeddingConfig, Vocabulary);

	Embeddings.ShowDetailedStats();
	Result := True;
end;

function CheckForEmbeddingsExists: Boolean;
var
	LEmbeddingConfig: TEmbeddingConfig;
begin
	Result := False;
	if TPascalGPTStorage.VerifyCachedEmbeddings(LEmbeddingConfig) then
	begin
		Writeln('Existing embeddings found.');
		Writeln('  VocabSize: ', LEmbeddingConfig.VocabSize);
		Writeln('  EmbedDim: ', LEmbeddingConfig.EmbedDim);
		Writeln('  MaxSeqLength: ', LEmbeddingConfig.MaxSeqLength);
		Writeln('  ActivationType: ', ActivationTypeToString(LEmbeddingConfig.ActivationType));
		Writeln('  BroadcastAxis: ', BroadcastAxisToString(LEmbeddingConfig.BroadcastAxis));
		Writeln('  InitScale: ', Format('%0.5f', [LEmbeddingConfig.InitScale]));
		Writeln('  Source: ', LEmbeddingConfig.Source);
		Writeln('  ModelStage: ', LEmbeddingConfig.ModelStage);
		Writeln('');
		Write('Continue for Model and Training (yes)? (Y/N) ');
		var
			resp: string := 'Y';
		Readln(resp);
		if resp.IsEmpty then
			resp := 'Y';
		if SameText(resp, 'Y') then
		begin
			// Set parameters from cached information - copy FIRST, then set flags
			EmbeddingConfig := LEmbeddingConfig;
			EmbeddingConfig.LoadFromCache := True; // load trained embeddings
			EmbeddingConfig.LoadDictionary := True; // load token dictionary

			// Load the original dataset for training
			if not FileExists(LEmbeddingConfig.Source) then
			begin
				Writeln(Format('Error: Original dataset file not found: %s', [LEmbeddingConfig.Source]));
				Writeln('Cannot proceed with training without the dataset.');
				Result := False;
				exit;
			end;

			// When loading from cache, skip text file processing entirely
			// We only need DatasetName (for logging) - sequences are cached
			Dataset.DatasetName := ChangeFileExt(ExtractFileName(LEmbeddingConfig.Source), '');
			ModelPath := '.' + TPath.DirectorySeparatorChar + MODEL_PATH + TPath.DirectorySeparatorChar + Dataset.DatasetName
				 + TPath.DirectorySeparatorChar;

			// Try recreate the model path and load the current configuration
			// We are continuing to train and model phase so we load and overwrite current config
			// with the model's folder
			CreateModelPath;
			// ConfigFile here already has a diferent path and name set in CreateModelPath
			LoadConfigurations(ConfigFile, TrainConfigFile, EmbeddingConfig, TransformerConfig, TrainingConfig, VocabMinFrequency,
				FullLogLevel);
      AddToLog('Reloaded configuration from: '+ConfigFile);

			AddToLog(Format(' - Using cached data for: %s', [Dataset.DatasetName]));

			// Create Vocabulary - it will be loaded from token dictionary via Embeddings
			// The Embeddings constructor will create the Vocabulary with token dictionary when LoadDictionary=true
			AddToLog('Creating Vocabulary from cached token dictionary...');
			Vocabulary := TPascalGPTVocabulary.Create;

			// Create Embeddings with LoadFromCache - this will load both embeddings and vocabulary
			AddToLog('Loading Embeddings from cache...');
			Embeddings := TPascalGPTEmbeddings.Create(EmbeddingConfig);

			// Get the vocabulary from embeddings (it was created during embeddings load)
			if Assigned(Embeddings.Vocabulary) then
			begin
				Vocabulary.Free;
				Vocabulary := Embeddings.Vocabulary;
				AddToLog(Format('Vocabulary loaded: %d tokens', [Vocabulary.Size]));
			end
			else
			begin
				AddToLog('Warning: Vocabulary not loaded from embeddings cache');
			end;
			// Preserve fields from the loaded config before recreating - pushes
			var
			LUseBias := TransformerConfig.UseBias;
			var
			LUseRoPE := TransformerConfig.UseRoPE;
			var
			LUseAbsolutePositionalEncoding := TransformerConfig.UseAbsolutePositionalEncoding;
			var
			LHiddenDim := TransformerConfig.HiddenDim; // Preserve the exact value from config.json

			TransformerConfig := TTransformerConfig.Create(EmbeddingConfig.EmbedDim, // EmbedDim
				 LNumHeads, // NumHeads
				 LHiddenDim, // HiddenDim - exact value from config, not EmbedDim*4
				 EmbeddingConfig.MaxSeqLength, // MaxSeqLength
				 LNumLayers, // NumLayers
				 EmbeddingConfig.ActivationType,
				 Logger);
			// and pops
			TransformerConfig.UseRoPE := LUseRoPE;
			TransformerConfig.UseAbsolutePositionalEncoding := LUseAbsolutePositionalEncoding;
			TransformerConfig.UseBias := LUseBias;
			// Keep APE/RoPE coherent even when embedding metadata comes from cache.
			if TransformerConfig.UseRoPE then
			begin
				TransformerConfig.UseAbsolutePositionalEncoding := False;
				EmbeddingConfig.UseAbsolutePositionalEncoding := False;
			end
			else if not TransformerConfig.UseAbsolutePositionalEncoding then
			begin
				// Smart fallback:
				// both disabled => prefer RoPE only when head dim supports pairwise rotation.
				if (TransformerConfig.NumHeads > 0) and ((EmbeddingConfig.EmbedDim mod TransformerConfig.NumHeads) = 0) and
					 (((EmbeddingConfig.EmbedDim div TransformerConfig.NumHeads) mod 2) = 0) then
				begin
					TransformerConfig.UseRoPE := True;
					TransformerConfig.UseAbsolutePositionalEncoding := False;
					EmbeddingConfig.UseAbsolutePositionalEncoding := False;
				end
				else
				begin
					TransformerConfig.UseAbsolutePositionalEncoding := True;
					EmbeddingConfig.UseAbsolutePositionalEncoding := True;
				end;
			end
			else
				EmbeddingConfig.UseAbsolutePositionalEncoding := TransformerConfig.UseAbsolutePositionalEncoding;
			Result := True;
			exit;
		end;
		Writeln('Resetting current dataset information. Starting new process.');
	end
	else
		Writeln('No existing embedding data found. Starting new process.');
	TPascalGPTStorage.ResetCachedDatabases;
	TPascalGPTStorage.TryCreateEmbeddingCache(EmbeddingConfig);
	EmbeddingConfig.LoadFromCache := False;
	Writeln('Tables cleared. Starting new embedding process.');

end;

procedure CheckForCuda;
var
	CUDADeviceInfo: TCUDADeviceInfo;
const
	GIGABYTE = 1073741824;
begin
	CudaAvailable := False;
	try
		TCUDAContext.TargetDeviceIndex := TrainingConfig.DefaultGPUIndex;
		TCUDAContext.Initialize;
		CudaAvailable := TCUDAContext.IsCUDAAvailable;
		if CudaAvailable then
		begin
			CUDADeviceInfo := TCUDAContext.GetDeviceInfo;
			AddToLog(Format('%s', [CUDADeviceInfo.DeviceName]));
			AddToLog(Format(' * CUDA Version: %d - CUDA Cores %d', [CUDADeviceInfo.DriverVersion div 1000,
				 CUDADeviceInfo.CUDACoresCount]));
			AddToLog(Format(' * VRAM Free/Total: %0.1f/%1.f GB', [CUDADeviceInfo.FreeMemory / GIGABYTE,
				 CUDADeviceInfo.TotalMemory / GIGABYTE]));
			AddToLog(Format(' * Compute Capability: %d.%d', [CUDADeviceInfo.ComputeCapabilityMajor,
				 CUDADeviceInfo.ComputeCapabilityMinor]));
			AddToLog(Format(' * Multi Processor Count: %d', [CUDADeviceInfo.MultiProcessorCount]));
			AddToLog(Format(' * Max Threads Per Block: %d ', [CUDADeviceInfo.MaxThreadsPerBlock]));
			AddToLog(Format(' * MaxThreads Per MultiProcessor: %d', [CUDADeviceInfo.MaxThreadsPerMultiProcessor]));
			AddToLog(Format(' * Warp Size: %d', [CUDADeviceInfo.WarpSize]));
			AddToLog(' * Calculations are being performed by the GPU');
		end
		else
			AddToLog('CUDA is not installed or not available.');
	except
		AddToLog('Error trying to initialize CUDA.');
	end;
end;

{$IFDEF LLMTUNNING}

function LLMFallback(const Prompt: string): string;
begin
	Writeln('');
	Writeln('--- LLM Optimizer Triggered ---');

	// DM.LLMOptimizer.SystemPrompt.Add(SYSTEM_PROMPT);
	Writeln('Waiting for LLM (' + DM.LLMOptimizer.Model + ') response...');
	// Capture the JSON result from the LLM
	DM.LLMOptimizer.AddMessage(SYSTEM_PROMPT, 'system');
	Result := DM.LLMOptimizer.AddMessageAndRun(Prompt, 'user', []);

	Writeln('--- LLM Optimizer Response ---');
	Writeln(Result);
	Writeln('------------------------------');
	Writeln('');
end;
{$ENDIF}

procedure TrainingModel();
var
	TrainData, ValData: TArray<TArray<Integer>>;
	trainer: TPascalGPTTrainer;

	function SafeMaxSeqLen: Integer;
	begin
		// Prefer model's configured maximum. If not available, fall back to 128.
{$IF DECLARED(TransformerConfig)}
		Result := TransformerConfig.MaxSeqLength;
{$ELSE}
		Result := 128;
{$IFEND}
	end;

// Build training/validation sequences from the real dataset using BPE tokens
	procedure PrepareTrainingData(const ValidationSplit: Single);
	var
		Indices, TrainIdx, ValIdx: TArray<Integer>;
		AggTrain, AggVal: TSanitizeAgg;
		Seed: Integer;
		EffectiveChunkLen, EffectiveChunkStride: Integer;
	begin
		if (Dataset = nil) then
			raise Exception.Create('* PrepareTrainingData: Dataset is nil');

		if (Vocabulary = nil) then
			raise Exception.Create('* PrepareTrainingData: Vocabulary is nil');

		if Dataset.Examples.Count = 0 then
			raise Exception.Create('* PrepareTrainingData: Dataset has no examples');

		AddToLog(Format(' - Preparing training data for %d examples', [Dataset.Examples.Count]));

		case TrainingConfig.SequenceMode of
			TSequenceMode.smChunk:
				begin
					AddToLog(' - Training Seq Mode: Chunk');
					AddToLog(' - Training Chunk Len: ' + TrainingConfig.ChunkLen.ToString);
					AddToLog(' - Training Chunk Stride: ' + TrainingConfig.ChunkStride.ToString);
				end;
			TSequenceMode.smTruncate:
				AddToLog(' - Training Seq Mode: Truncate');
			TSequenceMode.smPacked:
				AddToLog(' - Training Seq Mode: Packed (stream)');
		end;

		// Resolve effective chunk parameters
		if TrainingConfig.SequenceMode = smChunk then
		begin
			EffectiveChunkLen := TrainingConfig.ChunkLen;
			if EffectiveChunkLen <= 0 then
				EffectiveChunkLen := SafeMaxSeqLen; // default to MaxSeqLength

			EffectiveChunkStride := TrainingConfig.ChunkStride;
			if EffectiveChunkStride <= 0 then
				EffectiveChunkStride := EffectiveChunkLen; // no overlap by default

			AddToLog(Format(' - Chunk Length: %d | Chunk Stride: %d', [EffectiveChunkLen, EffectiveChunkStride]));
		end
		else
		begin
			EffectiveChunkLen := SafeMaxSeqLen;
			EffectiveChunkStride := SafeMaxSeqLen;
		end;

		// Step 1: Create shuffled indices (reproducible with seed)
		Seed := 1337; // Fixed seed for reproducibility
		Indices := BuildShuffledIndices(Dataset.Examples.Count, Seed);

		// Step 2: Split indices into Train/Val (BEFORE tokenization/chunking)
		SplitIndices(Indices, ValidationSplit, TrainIdx, ValIdx);

		AddToLog(Format(' - Split: %d training, %d validation examples', [Length(TrainIdx), Length(ValIdx)]));

		// Step 3: Sanitize sequences separately for Train and Val (with interrupt support)
		AddToLog(' - Sanitizing training sequences...');
		SanitizeSequencesByIndex(Dataset, Vocabulary, SafeMaxSeqLen, TrainIdx, TrainData, AggTrain,
			 TrainingConfig.SequenceMode, EffectiveChunkLen, EffectiveChunkStride, 5000, AddToLog,
			function: Boolean
			begin
				Result := InterruptReceived;
			end);

		if InterruptReceived then
		begin
			AddToLog('*** Training aborted during data preparation.');
			exit;
		end;

		AddToLog(' - Sanitizing validation sequences...');
		SanitizeSequencesByIndex(Dataset, Vocabulary, SafeMaxSeqLen, ValIdx, ValData, AggVal, TrainingConfig.SequenceMode,
			 EffectiveChunkLen, EffectiveChunkStride, 5000, AddToLog,
			function: Boolean
			begin
				Result := InterruptReceived;
			end);

		if InterruptReceived then
		begin
			AddToLog('*** Training aborted during data preparation.');
			exit;
		end;

		AddToLog(Format(' - Final: %d train sequences, %d val sequences', [Length(TrainData), Length(ValData)]));
	end;

begin
	// Model must exist here
	if Model = nil then
		raise Exception.Create('Training(): Model is nil. Create model before calling Training.');

	AddToLog('');

	AddToLog('=============================================');
	AddToLog('Training Configuration:');
	AddToLog(Format(' >> Epochs: %d | BatchSize: %d', [TrainingConfig.Epochs, TrainingConfig.BatchSize]));
	AddToLog(Format(' >> AutoBatchSize: %s | MicroBatchSize: %d | MicroBatchMaxTokens: %d', [BoolToStr(TrainingConfig.AutoBatchSize, True),
		 TrainingConfig.MicroBatchSize, TrainingConfig.MicroBatchMaxTokens]));
	AddToLog(Format(' >> GradientAccumulationSteps: %d', [TrainingConfig.GradientAccumulationSteps]));
	AddToLog(Format(' >> GradientClipNorm: %.3f', [TrainingConfig.GradientClipNorm]));
	AddToLog(Format(' >> LogEveryNSteps: %d', [TrainingConfig.LogEveryNSteps]));

	// Show parameter overrides dynamically against the original variables parsed from JSON
	if SafeMaxSeqLen <> LMaxSeqLength then
		AddToLog(Format(' >> MaxSeqLength: %d -> now is %d', [LMaxSeqLength, SafeMaxSeqLen]))
	else
		AddToLog(Format(' >> MaxSeqLength (eff.): %d', [SafeMaxSeqLen]));

	if TransformerConfig.EmbedDim <> LEmbedDim then
		AddToLog(Format(' >> EmbedDim: %d -> now is %d', [LEmbedDim, TransformerConfig.EmbedDim]))
	else
		AddToLog(Format(' >> EmbedDim (eff.): %d', [TransformerConfig.EmbedDim]));

	if TransformerConfig.HiddenDim <> (LEmbedDim * 4) then
		AddToLog(Format(' >> HiddenDim: Configured %d -> now is %d', [LEmbedDim * 4, TransformerConfig.HiddenDim]))
	else
		AddToLog(Format(' >> HiddenDim (eff.): %d', [TransformerConfig.HiddenDim]));

	if Dataset.Examples.Count > 0 then
		AddToLog(Format(' >> Examples: %d', [Dataset.Examples.Count]))
	else
		AddToLog(' >> Examples: (from cache)');
	AddToLog(Format(' >> ValidationSplit: %.2f', [TrainingConfig.ValidationSplit]));
	AddToLog(Format(' >> VocabSize (eff.): %d', [Vocabulary.Size]));
{$IF DECLARED(TTrainingConfig.LRDecayRate)}
	AddToLog(Format(' >> LRDecayRate: %.3f', [TrainingConfig.LRDecayRate]));
{$IFEND}
	// Build TrainData / ValData from real dataset tokens
	AddToLog('');
	if not IsHealthDataset then
	begin
		var
		Loaded := False;
		if EmbeddingConfig.LoadFromCache then
			Loaded := TPascalGPTStorage.LoadTrainingSequences(TrainData, ValData);

		if not Loaded then
		begin
			PrepareTrainingData(TrainingConfig.ValidationSplit);
			AddToLog('* Caching sanitized sequences...');
			TPascalGPTStorage.StoreTrainingSequences(TrainData, ValData);
		end
		else
			AddToLog(Format('* Cached sequences loaded: %d train, %d val', [Length(TrainData), Length(ValData)]));

		AddToLog('');
	end;
	AddToLog(Format('* Training Started with data size: %d', [Length(TrainData)]));

	// Set dataset name for training logger
	TrainingConfig.DatasetName := Dataset.DatasetName;

	// Create trainer bound to the already-built model
	trainer := TPascalGPTTrainer.Create(Model, TrainingConfig, TransformerConfig.MaxSeqLength, TransformerConfig.EmbedDim,
		 TransformerConfig.NumLayers, TransformerConfig.NumHeads, Vocabulary.Size);
	trainer.Vocabulary := Vocabulary; // Needed for sentence embedding tokenization
	trainer.FullLog := True;
	// Setup interruption callback
	// Note: Callbacks is a record property, so we must read-modify-write
	var
	LCallbacks := trainer.Callbacks;
	LCallbacks.ShouldStop := function: Boolean
		begin
			Result := InterruptReceived;
		end;

	LCallbacks.OnEpochEnd :=
		procedure(Epoch: Integer; AvgLoss: Double)
		begin
			// The OnBatchEnd already handles caching if SaveEveryNSteps is active, 
			// but we keep this here as a guaranteed snapshot per Epoch if needed or if SaveEveryNSteps=0
			if TrainingConfig.SaveEveryNSteps = 0 then
			begin
				var
				LTempWeights := Embeddings.Weights.ToDoubleMatrix;
				try
					TPascalGPTStorage.StoreEmbeddingsToCache(EmbeddingConfig, Vocabulary.TokenDictionary, LTempWeights);
				finally
					LTempWeights.Free;
				end;
				AddToLog(Format(' * Exporting embeddings epoch %d to NPY', [Epoch]));
				TPascalGPTStorage.ExportEmbeddingsToNPY(ModelPath + 'Embeddings.npy');
			end;
		end;

	LCallbacks.OnBatchEnd :=
		procedure(Epoch, Batch: Integer; Loss: Double)
		begin
			if (TrainingConfig.SaveEveryNSteps > 0) and (Batch > 0) and ((Batch mod TrainingConfig.SaveEveryNSteps) = 0) then
			begin
				var
				LTempWeights := Embeddings.Weights.ToDoubleMatrix;
				try
					TPascalGPTStorage.StoreEmbeddingsToCache(EmbeddingConfig, Vocabulary.TokenDictionary, LTempWeights);
				finally
					LTempWeights.Free;
				end;
				AddToLog(Format(' * Exporting embeddings epoch %d step %d to NPY', [Epoch, Batch]));
				TPascalGPTStorage.ExportEmbeddingsToNPY(ModelPath + 'Embeddings.npy');

				// Skip saving safetensors if the objective is just sentence embeddings
				if TrainingConfig.TrainingObjective <> toSentenceEmbeddings then
				begin
					AddToLog(Format(' * Exporting model safetensors epoch %d step %d', [Epoch, Batch]));

				var
					Filename := MakeSafeTensorsName(Dataset.DatasetName, TDType.dtF32);
					Filename := Model.SaveSafetensors(Model.ModelPath + Filename);

				SaveConfigJSONSaveTensors(Model.ModelPath + 'config.json', EmbeddingConfig, TransformerConfig);

				end;
			end;
		end;

{$IFDEF LLMTUNNING}
	if TrainingConfig.UseLLMOptimizer then
	begin
		AddToLog('');
		AddToLog('* Starting local LLM with model: "' + LLM_DAS_MODEL + '", please wait... ');
		AddToLog('');
		DM := TDM.Create(nil);
		DM.LLMOptimizer.Model := LLM_DAS_MODEL;
		LCallbacks.OnLLMOptimize := TLLMOptimizeCallback(
			function(const Prompt: string): string
			begin
				Result := LLMFallback(Prompt);
			end);

	end;
{$ENDIF}
	trainer.Callbacks := LCallbacks;

	try
		// Route based on training objective
		if TrainingConfig.TrainingObjective = toSentenceEmbeddings then
		begin
			// For sentence embeddings: load pairs from JSONL instead of tokenized sequences
			AddToLog('* Training objective: Sentence Embeddings');
			AddToLog(Format('* Loading sentence pairs from: %s', [DatasetFilename]));

			var
			SentencePairs := LoadSentencePairsFromJSONL(DatasetFilename, nil);
			AddToLog(Format('* Loaded %d sentence pairs', [Length(SentencePairs)]));

			// Pass pairs to trainer
			trainer.SetSentencePairs(SentencePairs, []); // Empty validation for now

			AddToLog('* Starting sentence embedding training...');
			trainer.train([], []); // Pass empty token arrays
		end
		else
		begin
			// Standard language modeling training
			trainer.train(TrainData, ValData);
		end;
	finally
		trainer.Free;
	end;

end;

procedure CopyCaches(const Filename, ModelFolder: String);
var
	DestPath: string;
begin
	if FileExists(Filename) then
	begin
		DestPath := TPath.Combine(ModelFolder, Filename);
		DestPath := StringReplace(DestPath, '.cached', PASCALGPT_RAW_EXT, []);
		if FileExists(DestPath) then
			TFile.Delete(DestPath);
		TFile.Copy(Filename, DestPath);
	end;
end;

procedure GenerateModelAndTraining(ALoadFromCache: Boolean);
begin

{$IFDEF DEBUG}
	if Assigned(Vocabulary) and Assigned(Vocabulary.BPEProcessor) then
	begin
		AddToLog('Testing BPE Vocabulary encoding/decoding');
		var
		Str := 'PascalGPT testing encoding.';
		AddToLog(Format('Encoding: %s', [Str]));
		var
		BPETest := Vocabulary.BPEProcessor.Encode(Str);
		var
			codedStr: string := '';

		for var sToken in BPETest do
			codedStr := codedStr + '["' + IntToStr(sToken) + '"] ';

		AddToLog('BPE string encoded: ' + codedStr);
		AddToLog('BPE string decoded: ' + Vocabulary.BPEProcessor.Decode(BPETest));
	end
	else
		AddToLog('Skipping BPE test (Vocabulary loaded from cache).');
{$ENDIF}
	AddToLog('=== Building full PascalGPT model... ===');

	EmbeddingConfig.LoadFromCache := ALoadFromCache;

	Model := TPascalGPTModel.Create(TransformerConfig, EmbeddingConfig, Vocabulary, Embeddings);
	Model.ModelPath := ModelPath;
	try
		Model.ShowStatistics;
		//
		// Train...
		TrainingModel();
		//
		// Save model on completion or graceful interrupt (after safe-point stop)
		if InterruptReceived then
			AddToLog('*** Training interrupted - saving current model state...');

		AddToLog('Updating embedding cache and exporting NPY...');
		TPascalGPTStorage.UpdateCachedEmbeddingsMeta(EmbeddingConfig);
		var
		LTempWeights := Embeddings.Weights.ToDoubleMatrix;
		try
			TPascalGPTStorage.StoreEmbeddingsToCache(EmbeddingConfig, Vocabulary.TokenDictionary, LTempWeights);
		finally
			LTempWeights.Free;
		end;
		TPascalGPTStorage.ExportEmbeddingsToNPY(ModelPath + 'Embeddings.npy');

		AddToLog('Exporting to Safetensors...');

		var
		Filename := MakeSafeTensorsName(Dataset.DatasetName, TDType.dtF32);
		Filename := Model.SaveSafetensors(Model.ModelPath + Filename);

		SaveConfigJSONSaveTensors(Model.ModelPath + 'config.json', EmbeddingConfig, TransformerConfig);

		if Filename <> '' then
			AddToLog(Format('* Model saved successfully: "%s"', [Filename]));

	finally
		// Cleanup CUDA resources when model training is done or interrupted
		if TCUDAContext.IsCUDAAvailable then
		begin
			AddToLog('Releasing CUDA memory pool...');
			TCUDAMath.ClearMemoryPool;
		end;

		// Cleanup Storage connections
		AddToLog('Closing database connections...');
		TPascalGPTStorage.CloseDatabases;

		// Only move cached files if training completed successfully
		if not InterruptReceived then
		begin
			// Move cached files to model output folder with .pgpt extension
			AddToLog('Packaging model artifacts...');
			CopyCaches(WORDSFREQUENCY_DB, Model.ModelPath);
			CopyCaches(EMBEDDINGS_DB, Model.ModelPath);
			CopyCaches(TOKENIZATION_DB, Model.ModelPath);
			AddToLog('Model packaging complete.');
		end
		else
		begin
			AddToLog('*** Training interrupted - cache files left in working directory.');
		end;

		if Assigned(Model) then
		begin
			Model.Free;
			Model := nil;
		end;

	end;

end;

{ Test CUDA math }
procedure TestCUDACorrectness;
var
	A, B, C_CPU, C_GPU: TDoubleMatrix;
	// CUDAMathConfig: TCUDAMathConfig;
begin
	A := TDoubleMatrix.CreateRand(512, 512);
	B := TDoubleMatrix.CreateRand(512, 512);
	C_CPU := TCUDAMath.MatMulCPU(A, B, False);
	C_GPU := TCUDAMath.MatMulCUDA(A, B, False);

	AddToLog(TCUDAMath.GetPerformanceStats);
	TCUDAKernelManager.UnloadKernels;
end;

// Be aware the version of Chroma DB API used during the initial development
// was v2, this can be changed in the lib unit constant
//
procedure StoreToChromaDB();
var
	Collection: String;
	ChromaDocument: TChromaDocument;
	ChromaDB: TChromaClient;
	ChromaDBHost: String;
	ChromaDBPort: Word;
	CollectionFound: Boolean;
begin
	ChromaDBHost := 'http://localhost';
	// ChromaDBHost := 'localhost';
	ChromaDBPort := 8000;

	if not TChromaClient.IsChromaServerAlive(ChromaDBHost, ChromaDBPort) then
	begin
		AddToLog(Format('* Error: Chroma DB server API V2 is not not running at %s:%d', [ChromaDBHost, ChromaDBPort]));
		exit;
	end;

	ChromaDB := TChromaClient.Create(nil, ChromaDBHost, ChromaDBPort);

	Collection := ExtractFileName(Dataset.SourceFileName);
	Collection := StringReplace(Collection, ExtractFileExt(Collection), '', []);

	try
		var
			Collections: TArray<string>;

		CollectionFound := False;
		Collections := ChromaDB.ListCollections;
		for var collectiondb in Collections do
		begin

			if collectiondb = Collection then
			begin
				CollectionFound := True;
				Writeln('  * Collection already exists (to be deleted): ', collectiondb);
			end
			else
				Writeln('  - Collection found: ', collectiondb);

		end;

		if CollectionFound then
			ChromaDB.DeleteCollection(Collection);

		ChromaDB.CreateCollection(Collection, cmCosine);

		var
			Docs: TArray<TChromaDocument>;
		var
			EmbDim: Integer;
		var
			VocabSize: Integer;
		VocabSize := Vocabulary.Size;

		// Sanity check: width must match vocabulary size
		if Embeddings.Weights.Width <> VocabSize then
			raise Exception.CreateFmt('Embedding matrix width (%d) does not match vocabulary size (%d)',
				 [Embeddings.Weights.Width, VocabSize]);

		// Each embedding has EmbDim components (height = embedding dimension)
		EmbDim := Embeddings.Weights.Height;

		SetLength(Docs, VocabSize);

		// Iterate over vocabulary to create one document per token
		for var i := 0 to VocabSize - 1 do
		begin
			// Create a column vector [EmbDim x 1]
			var
			TokenVec := TFP16Matrix.Create(EmbDim, 1);

			// Copy the embedding: token = column i, dimension = row k
			for var k := 0 to EmbDim - 1 do
				TokenVec[k, 0] := Embeddings.Weights[i, k];

			// Recover the string token
			var
			TokenStr := Vocabulary.GetToken(i);

			// Metadata (ownership is transferred to Chroma document)
			var
			Meta := TJSONObject.Create;
			Meta.AddPair('token', TokenStr);
			Meta.AddPair('index', i);
			Meta.AddPair('source', ExtractFileName(Dataset.SourceFileName));

			Docs[i] := TChromaDocument.Create(TokenVec, Meta, ChromaDB.GetUUIDString);
		end;

		// Insert all documents synchronously to ensure memory safety
		AddToLog(Format(' -> Inserting %d embeddings into ChromaDB collection "%s"...', [Length(Docs), Collection]));
		if ChromaDB.Insert(Collection, Docs) then
			AddToLog(' -> Success!')
		else
			AddToLog(' -> Failed to insert documents.');

		// Cleanup:
		// 1. Matrices must be freed manually as TChromaDocument does not own them and Insert only reads them.
		// 2. Metadata (TJSONObject) is ownership-transferred to the internal TJSONArray inside Insert method (and freed there),
		// so we should NOT free metadata here to avoid double-free errors.
		for var i := 0 to High(Docs) do
			if Assigned(Docs[i].Embedding) then
				Docs[i].Embedding.Free;

	finally
		ChromaDB.Free;
	end;

end;

procedure InitNewModel;
begin
	IsHealthDataset := False;
	AddToLog('1. Loading dataset and generating frequency words database: ' + ParamStr(1));
	//
	// Setup dataset and create Embeddings
	if PrepareCorpusPipeline() then
	begin
		// Early exit if objective was TokenizerOnly (no embeddings created)
		if TrainingConfig.TrainingObjective = toTokenizerOnly then
			exit;

		AddToLog('2. Validate embeddings');
		var
		ValidEmbeddings := Embeddings.ValidateEmbeddings();
		AddToLog(Format('Validation passed: %s', [BoolToStr(ValidEmbeddings, True)]));
		AddToLog('3. Tokenization quick tests: skipped');

		// This will be move to after the model training
		AddToLog('4. Storage session');
		AddToLog(' 4.1 Saving Embedding to database');
		TPascalGPTStorage.UpdateCachedEmbeddingsMeta(EmbeddingConfig);
		var
		LTempWeights := Embeddings.Weights.ToDoubleMatrix;
		try
			TPascalGPTStorage.StoreEmbeddingsToCache(EmbeddingConfig, Embeddings.Vocabulary.TokenDictionary, LTempWeights);
		finally
			LTempWeights.Free;
		end;

		// TPascalGPTStorage.ShowFirstEmbeddings();		// Display the top 5 embeddings from the database persistence

		AddToLog(' 4.2 Exporting HuggingFace Vocabulary and Merges');
		// Parameter is a Folder name
		TPascalGPTStorage.ExportHFVocabMerges(ModelPath);

		AddToLog(' 4.3 Exporting embeddings to numpy NPY ');
		TPascalGPTStorage.ExportEmbeddingsToNPY(ModelPath + 'Embeddings.npy');

		// Early exit for EmbeddingsOnly objective
		if TrainingConfig.TrainingObjective = toEmbeddingsOnly then
		begin
			AddToLog('');
			AddToLog('Training objective reached: EmbeddingsOnly');
			AddToLog('Exported:');
			AddToLog('  - embeddings.npy');
			AddToLog('  - embeddings.cached (SQLite)');
			AddToLog('  - vocab.json, merges.txt');
			AddToLog('Pipeline terminated successfully.');
			AddToLog('================================');
			exit;
		end;

{$IFDEF UseChromaDB}
		AddToLog(' 4.4 Storing embeddings to Chroma DB (localhost)');
		StoreToChromaDB();
{$ENDIF}
		TPascalGPTStorage.CloseDatabase(TDatabaseType.dtTokens);
		TPascalGPTStorage.CloseDatabase(TDatabaseType.dtEmbeddings);

		//
		AddToLog('5. Setting up configurations');

	end;
end;

// GPU VRAM estimation function - estimates memory requirements before training
// NOTE: Training can FLATTEN the batch into a single long sequence
// (EffectiveSeqLen = BatchSize * MaxSeqLength). This estimator reflects that behavior.
function EstimateVRAMUsage(const VocabSize, EmbedDim, HiddenDim, NumLayers, NumHeads, MaxSeqLength, BatchSize: Integer;
UseTrueBatch, UseCausalMask, UseGPUTraining: Boolean; out EstimatedGB: Double): Boolean;
const
	GIGABYTE = 1073741824;
	CUDA_OVERHEAD_GB = 2.0; // CUDA context + cuBLAS workspace
	BYTES_PER_PARAM = 16; // FP32 weights (4) + grads (4) + Adam m,v (8)
	BYTES_PER_ACT = 4; // GPU activations use Float32
	POOL_OVERHEAD_FRACTION = 0.20; // Memory pool high-water overhead (buffers retained)
var
	NumParams: Int64;
	StateMemoryBytes: Int64;
	ActivationMemoryBytes: Int64;
	BackwardMemoryBytes: Int64;
	EffectiveSeqLen: Int64;
	HeadDim: Int64;
	AttnCacheBytes: Int64;
	AttnMaskBytes: Int64;
	AttnWorkBytes: Int64;
	AttnBackwardBytes: Int64;
	FFCacheBytes: Int64;
	FFBackwardBytes: Int64;
	BlockCacheBytes: Int64;
	PoolOverheadBytes: Int64;
	TotalBytesNeeded: Int64;
	CUDADeviceInfo: TCUDADeviceInfo;
	AvailableVRAM: Double;
begin
	Result := True;

	// Calculate parameter count:
	// Embeddings: Vocab x Embed
	// Per Layer: Attention (4 x Embed^2) + FFN (2 x Embed x Hidden) + LayerNorms (4 x Embed)
	NumParams := Int64(VocabSize) * EmbedDim; // Token embeddings
	NumParams := NumParams + (Int64(MaxSeqLength) * EmbedDim); // Position embeddings
	NumParams := NumParams + (Int64(NumLayers) * (4 * Int64(EmbedDim) * EmbedDim + // Attention: Q, K, V, Out
		 2 * Int64(EmbedDim) * HiddenDim + // FFN: up + down projections
		 4 * EmbedDim // LayerNorms: gamma + beta x 2
		 ));
	NumParams := NumParams + (Int64(VocabSize) * EmbedDim); // Output projection (unembedding)

	// Model states: weights + gradients + Adam optimizer (m, v)
	StateMemoryBytes := NumParams * BYTES_PER_PARAM;

	// Effective sequence length
	if UseTrueBatch then
		EffectiveSeqLen := MaxSeqLength
	else
		EffectiveSeqLen := Int64(BatchSize) * MaxSeqLength;
	if NumHeads > 0 then
		HeadDim := (Int64(EmbedDim) + NumHeads - 1) div NumHeads
	else
		HeadDim := EmbedDim;

	// Attention caches per layer:
	// - Q, K, V, ConcatOut: 4 * [SeqEff x EmbedDim]
	// - Per-head Softmax cache: NumHeads * [SeqEff x SeqEff]
	AttnCacheBytes := Int64(NumLayers) * ((4 * EffectiveSeqLen * EmbedDim) * BYTES_PER_ACT +
		 (Int64(NumHeads) * EffectiveSeqLen * EffectiveSeqLen) * BYTES_PER_ACT);

	// Causal masks per layer (cached on GPU)
	// Forward uses additive mask; backward uses multiplicative mask.
	if UseCausalMask then
		AttnMaskBytes := Int64(NumLayers) * (2 * EffectiveSeqLen * EffectiveSeqLen) * BYTES_PER_ACT
	else
		AttnMaskBytes := 0;

	// Attention workspace per layer (scores + softmax + per-head projections)
	AttnWorkBytes := Int64(NumLayers) * ((2 * EffectiveSeqLen * EffectiveSeqLen) * BYTES_PER_ACT +
	// scores + softmax (one head)
		 (4 * EffectiveSeqLen * HeadDim) * BYTES_PER_ACT // Qh, Kh, Vh, HeadOut
		 );

	// FeedForward caches per layer (GPU forward cache for backward)
	// Input: [SeqEff x EmbedDim], PreAct + Hidden: 2 * [SeqEff x HiddenDim]
	FFCacheBytes := Int64(NumLayers) * (EffectiveSeqLen * (EmbedDim + 2 * HiddenDim)) * BYTES_PER_ACT;

	// Transformer block caches per layer (LayerNorm + Residual)
	// Input, LN1, Residual1, LN2: 4 * [SeqEff x EmbedDim]
	// Mean/Rstd caches for LN1/LN2: 4 * [SeqEff x 1]
	BlockCacheBytes := Int64(NumLayers) * ((4 * EffectiveSeqLen * EmbedDim) * BYTES_PER_ACT + (4 * EffectiveSeqLen) *
		 BYTES_PER_ACT);

	// Backward workspace (GPU-resident path)
	// Includes large temporary buffers retained by the memory pool.
	if UseGPUTraining then
	begin
		AttnBackwardBytes := Int64(NumLayers) * ((4 * EffectiveSeqLen * EmbedDim) * BYTES_PER_ACT +
		// dGradConcat + dQ/dK/dV
			 (4 * EffectiveSeqLen * HeadDim) * BYTES_PER_ACT + // dQh/dKh/dVh/dHeadOut
			 (2 * EffectiveSeqLen * EffectiveSeqLen) * BYTES_PER_ACT + // dSoftmaxGrad + dScores
			 (4 * Int64(EmbedDim) * EmbedDim) * BYTES_PER_ACT // temp dWq/dWk/dWv/dWo
			 );
		FFBackwardBytes := Int64(NumLayers) * ((2 * EffectiveSeqLen * HiddenDim) * BYTES_PER_ACT + // dHidden + dPreAct
			 (EffectiveSeqLen * EmbedDim) * BYTES_PER_ACT + // dInput
			 (2 * Int64(EmbedDim) * HiddenDim) * BYTES_PER_ACT // temp dW1/dW2
			 );
	end
	else
	begin
		AttnBackwardBytes := 0;
		FFBackwardBytes := 0;
	end;

	ActivationMemoryBytes := AttnCacheBytes + AttnMaskBytes + AttnWorkBytes + FFCacheBytes + BlockCacheBytes +
		 AttnBackwardBytes + FFBackwardBytes;

	// Memory pool keeps freed buffers; add overhead for high-water allocations.
	PoolOverheadBytes := Trunc(ActivationMemoryBytes * POOL_OVERHEAD_FRACTION);

	TotalBytesNeeded := StateMemoryBytes + ActivationMemoryBytes + PoolOverheadBytes;
	EstimatedGB := (TotalBytesNeeded / GIGABYTE) + CUDA_OVERHEAD_GB;

	// Log the estimation breakdown
	AddToLog('');
	AddToLog(Format('  Parameters: %s', [FormatFloat('#,##0', NumParams)]));
	AddToLog(Format('  Model States: %.2f GB (weights + grads + Adam)', [StateMemoryBytes / GIGABYTE]));
	if UseTrueBatch then
		AddToLog(Format('  Effective SeqLen: %s (true-batch, seq=%d)', [IntToStr(EffectiveSeqLen), MaxSeqLength]))
	else
		AddToLog(Format('  Effective SeqLen: %s (flattened, batch=%d x seq=%d)', [IntToStr(EffectiveSeqLen), BatchSize,
			 MaxSeqLength]));
	AddToLog(Format('  Attention Cache: %.2f GB (QKV+Concat + per-head softmax)', [AttnCacheBytes / GIGABYTE]));
	AddToLog(Format('  Attention Mask: %.2f GB (causal mask per layer)', [AttnMaskBytes / GIGABYTE]));
	AddToLog(Format('  Attention Work: %.2f GB (scores + per-head workspace)', [AttnWorkBytes / GIGABYTE]));
	if UseGPUTraining then
	begin
		AddToLog(Format('  Attention Backward: %.2f GB (dQ/dK/dV + temp grads)', [AttnBackwardBytes / GIGABYTE]));
		AddToLog(Format('  FFN Backward: %.2f GB (dHidden + temp grads)', [FFBackwardBytes / GIGABYTE]));
	end;
	AddToLog(Format('  FFN Cache: %.2f GB (input + preact + hidden)', [FFCacheBytes / GIGABYTE]));
	AddToLog(Format('  Block Cache: %.2f GB (LN/residual caches)', [BlockCacheBytes / GIGABYTE]));
	AddToLog(Format('  Activations Total: %.2f GB', [ActivationMemoryBytes / GIGABYTE]));
	AddToLog(Format('  Pool Overhead: %.2f GB (%.0f%%)', [PoolOverheadBytes / GIGABYTE, POOL_OVERHEAD_FRACTION * 100]));
	AddToLog(Format('  CUDA Overhead: %.1f GB', [CUDA_OVERHEAD_GB]));
	AddToLog(Format('  >> Total Estimated: %.2f GB', [EstimatedGB]));

	// Check against available VRAM if CUDA is available
	if TCUDAContext.IsCUDAAvailable then
	begin
		CUDADeviceInfo := TCUDAContext.GetDeviceInfo;
		AvailableVRAM := CUDADeviceInfo.FreeMemory / GIGABYTE;
		AddToLog(Format('  >> Available VRAM: %.2f GB', [AvailableVRAM]));

		if EstimatedGB > AvailableVRAM then
		begin
			AddToLog('');
			AddToLog('*** WARNING: Estimated VRAM exceeds available memory! ***');
			AddToLog('*** Training may fail with Out-of-Memory error. ***');
			AddToLog('*** Consider reducing: BatchSize, MaxSeqLength, or NumLayers ***');
			Result := False;
		end
		else if EstimatedGB > (AvailableVRAM * 0.9) then
		begin
			AddToLog('');
			AddToLog('* CAUTION: Memory usage will be >90% of available VRAM.');
			AddToLog('* Training may be unstable. Consider smaller batch size.');
		end
		else
			AddToLog('  >> Memory check: OK');
	end
	else
		AddToLog('  (CUDA not available - cannot verify against GPU memory)');

	AddToLog('===========================');
	AddToLog('');
end;

(* ******************************************************
	// Main Program
	****************************************************** *)
procedure Main;
begin

	// Initialize config objects with defaults (will be overwritten by LoadConfigurations)
	EmbeddingConfig := TEmbeddingConfig.Default;
	EmbeddingConfig.Logger := Logger; // Assign logger manually as Default returns nil

	TransformerConfig := TTransformerConfig.Default;
	TransformerConfig.Logger := Logger;

	TrainingConfig := TTrainingConfig.Default;
	TrainingConfig.Logger := Logger;

	// Check for GPU acceleation (Nvidia CUDA)
	CheckForCuda();

	// Load configurations - look for 'config.json'
	LoadConfigurations(ConfigFile, TrainConfigFile, EmbeddingConfig, TransformerConfig, TrainingConfig, VocabMinFrequency,
		 FullLogLevel);

	LNumHeads := TransformerConfig.NumHeads;
	LEmbedDim := EmbeddingConfig.EmbedDim;
	LMaxSeqLength := EmbeddingConfig.MaxSeqLength;
	LNumLayers := TransformerConfig.NumLayers;
	LDropoutRate := TrainingConfig.DropoutRate;
	LInitScale := TransformerConfig.FFInitScale;

	if TrainingConfig.UseLLMOptimizer then
	begin
		var
		resp := '';
		Writeln('');
		Writeln('Attention: LLM Optimizer is enabled for model: "' + LLM_DAS_MODEL);
		Write('* Trust its proposals for tuning hyperparameters (Y/N, default N)? ');
		Readln(resp);
		resp := Trim(LowerCase(resp));

		if (resp = 'y') or (resp = 'yes') then
			AddToLog('LLM Optimizer confirmed by user.')
		else
		begin
			TrainingConfig.UseLLMOptimizer := False;
			AddToLog('LLM Optimizer disabled. Running with preset configuration values.');
		end;
	end;

	AddToLog('');
	AddToLog('* Model Configuration Loaded: ' + TrainingConfig.Description);
	AddToLog('  Log Level: ' + IfThen(FullLogLevel, 'full', 'normal'));
	AddToLog('  Vocabulary Size: ' + IntToStr(EmbeddingConfig.VocabSize));
	AddToLog('  Embedding Dim: ' + IntToStr(EmbeddingConfig.EmbedDim));
	AddToLog('  Embedding MaxSeq: ' + IntToStr(EmbeddingConfig.MaxSeqLength));
	AddToLog('  Transformer Layers: ' + IntToStr(TransformerConfig.NumLayers));
	AddToLog('  Transformer Heads: ' + IntToStr(TransformerConfig.NumHeads));
	AddToLog('  Transformer Dim: ' + IntToStr(TransformerConfig.EmbedDim));
	AddToLog('  Transformer MaxSeq: ' + IntToStr(TransformerConfig.MaxSeqLength));
	AddToLog('  Training Epochs: ' + IntToStr(TrainingConfig.Epochs));
	if TransformerConfig.UseRoPE then
		AddToLog('  Using RoPE: YES');
	if TransformerConfig.UseAbsolutePositionalEncoding then
		AddToLog('  Using Absolute Positional Encoding: YES');
	if TransformerConfig.UsePreNorm then
		AddToLog('  Using Pre-Normalization: YES')
	else
		AddToLog('  Using Post-Normalization: YES');

	//
	AddToLog(Format('  Initial Scale: %0.5f', [LInitScale]));
	AddToLog(Format('  Learning rate: %0.5f', [TrainingConfig.LearningRate]));
	case TrainingConfig.TrainingObjective of
		TTrainingObjective.toFullModel:
			AddToLog('  Training Objective: Full Model');
		TTrainingObjective.toTokenizerOnly:
			AddToLog('  Training Objective: Tokenizer Only');
		TTrainingObjective.toEmbeddingsOnly:
			AddToLog('  Training Objective: Embeddings Only');
		TTrainingObjective.toPretrainOnly:
			AddToLog('  Training Objective: Pretrain Only ');
		TTrainingObjective.toFineTune:
			AddToLog('  Training Objective: Fine Tune');
		TTrainingObjective.toSentenceEmbeddings:
			AddToLog('  Training Objective: Sentence Embeddings');
	end;
	AddToLog('');
	if CudaAvailable then
	begin
		// Initialization setup for CUDA usage
		var cfg: TCUDAMathConfig;

		//
		// You can force all tensors to CUDA, if you know it can fit memory
		//
		cfg := TCUDAMathConfig.Default;
		cfg.ForceCUDA := true;
		TCUDAMath.Config := cfg; //TCUDAMathConfig.Default;

		TCUDAKernelManager.Init(PASCALGPT_MATH_PTX);
		if not TCUDAKernelManager.LoadKernels then
		begin
			AddToLog('Error loading math kernel');
			exit;
		end;
		// Initialize CUDA Math and Memory Pool
		TCUDAMath.Initialize;
		// TestCUDACorrectness;

		AddToLog('Estimated VRAM Usage for the current configuration ');
		//
		// *** VRAM Check Before Training ***
		var
			EstimatedGB: Double;
		var
			VRAMCheckPassed: Boolean;
		var
			SeqLenEstimate: Integer;
			// Effective sequence length is governed by Transformer max length and dataset mode.
		SeqLenEstimate := TransformerConfig.MaxSeqLength;
		case TrainingConfig.SequenceMode of
			smChunk:
				if (TrainingConfig.ChunkLen > 0) and (TrainingConfig.ChunkLen < SeqLenEstimate) then
					SeqLenEstimate := TrainingConfig.ChunkLen;
			smPacked, smTruncate:
				begin
					// Packed and Truncate use SafeMaxSeqLen = TransformerConfig.MaxSeqLength
					// SeqLenEstimate := TransformerConfig.MaxSeqLength;
				end;
		end;

		VRAMCheckPassed := EstimateVRAMUsage(EmbeddingConfig.VocabSize, EmbeddingConfig.EmbedDim,
			 TransformerConfig.HiddenDim, TransformerConfig.NumLayers, TransformerConfig.NumHeads, SeqLenEstimate,
			 TrainingConfig.BatchSize, TrainingConfig.UseTrueBatch, TransformerConfig.UseCausalMask,
			 TrainingConfig.UseGPUTraining, EstimatedGB);

		if not VRAMCheckPassed then
		begin
			Write('VRAM insufficient. Continue anyway? (Y/N) [N]: ');
			var
				resp: string := '';
			Readln(resp);
			if not SameText(resp, 'Y') then
			begin
				AddToLog('*** Training aborted by user - insufficient VRAM.');
				exit;
			end;
			AddToLog('* User chose to proceed despite VRAM warning.');
		end;

	end;

	// Even if set UseAbsolutePositionalEncoding: true in the JSON, setting UseRoPE: true will override it to false.
	if TransformerConfig.UseRoPE then
		AddToLog('  Using RoPE encoding')
	else
		AddToLog('  Using Absolute Positional encoding');

	if ConfigFile <> '' then
		AddToLog('  Config File: ' + ConfigFile);
	if TrainConfigFile <> '' then
		AddToLog('  Train Config File: ' + TrainConfigFile);
	AddToLog('  Dataset: ' + DatasetFilename);
	AddToLog('');

	{ *** start the engines *** }
	Stopwatch := TStopwatch.Create;

	Dataset := TPascalGPTDataset.Create;
	Dataset.Logger := Logger;

	// Check if embeddings data already exists
	IsHealthDataset := False;
	try
		if CheckForEmbeddingsExists() then
		begin
			EmbeddingConfig.LoadDictionary := False; // not needed during training process
			Vocabulary := TPascalGPTVocabulary.Create;
		end
		else
		begin
			// Start from scratch
			InitNewModel;
		end;

		// Skip model creation for objectives that don't require Transformer
		// (TokenizerOnly and EmbeddingsOnly should have exited early, but guard anyway)
		if TrainingConfig.TrainingObjective in [toTokenizerOnly, toEmbeddingsOnly] then
		begin
			AddToLog('Skipping model creation (objective does not require Transformer)');
			exit;
		end;

		TransformerConfig.EmbedDim := LEmbedDim;
		// HiddenDim is kept as loaded from config.json (do not override with EmbedDim * 4)
		TransformerConfig.NumHeads := LNumHeads;
		TransformerConfig.MaxSeqLength := LMaxSeqLength;
		TransformerConfig.FFActivation := TActivationType.actGELU;
		TransformerConfig.Logger := Logger;
		TransformerConfig.IsCUDAAvailable := CudaAvailable;
		TransformerConfig.Create(TransformerConfig);

		//
		// *** Creating and Training Model ***
		// Install Ctrl+C handler for graceful CUDA cleanup
		SetConsoleCtrlHandler(@ConsoleCtrlHandler, True);
		GenerateModelAndTraining(EmbeddingConfig.LoadFromCache);
		//

	finally

		AddToLog(Format('Total processing time: %.2f seconds', [Stopwatch.Elapsed.TotalSeconds]));
		Stopwatch.Stop;

{$IFDEF USELOG}
		Logger.SaveToFile('pascalgpt-pipeline.log');
		Logger.Free;
{$ENDIF}
		Writeln('[Cleanup] Freeing Embeddings...');
		Embeddings.Free;
		Writeln('[Cleanup] Freeing Vocabulary...');
		Vocabulary.Free;
		Writeln('[Cleanup] Freeing Dataset...');
		Dataset.Free;
		Writeln('[Cleanup] Done.');
	end;
end;

function RunWindowCommand(const ACommandLine: string): string;
var
	SI: TStartUpInfo;
	PI: TProcessInformation;
begin
	FillChar(SI, SizeOf(SI), 0);
	SI.cb := SizeOf(SI);
	SI.dwFlags := STARTF_USESHOWWINDOW;
	SI.wShowWindow := SW_SHOWNORMAL; // Use SW_HIDE to run hidden

	// Windows creates the process and returns control to Delphi immediately
	if CreateProcess(nil, PChar(ACommandLine), nil, nil, False, 0, nil, nil, SI, PI) then
	begin
		// Closing handles immediately frees this application from any link to the child process
		CloseHandle(PI.hProcess);
		CloseHandle(PI.hThread);
	end;
end;

procedure HasLogServer;
var
	logserver: string;
begin

	var
	path := ExtractFilePath(ParamStr(0));
	logserver := TPath.Combine(path, 'logserver' + TPath.DirectorySeparatorChar + 'logserver.exe');

	if not FileExists(logserver) then
		exit;

	var
		resp: string := 'Y';
	var
		Model: string;

	Model := ExtractFileName(ParamStr(1));
	Model := StringReplace(Model, ExtractFileExt(Model), '', []);
	var
	logserver_param := MODEL_PATH + TPath.DirectorySeparatorChar + Model;
	Writeln('Logserver is ready for: ' + logserver_param);

	Write('Start Logserver for "' + ParamStr(1) + '" (Y/N)? ');
	Readln(resp);
	if SameText(resp, 'Y') then
	begin
		var
		run := logserver + ' ' + path + logserver_param;

		//
		ForceDirectories(path + logserver_param);

		var
		AppOutput := RunWindowCommand(run);
		var
		Result := TEncoding.ANSI.GetString(TEncoding.GetEncoding(850).GetBytes(string(AppOutput)));
		Writeln(Result);
		run := path + 'logserver' + TPath.DirectorySeparatorChar + 'index.html';
		ShellExecute(0, 'open', PChar(run), nil, nil, SW_SHOWNORMAL);
	end;
end;

begin

{$IFDEF DEBUG}
	ReportMemoryLeaksOnShutdown := True;
{$ENDIF}
	SetConsoleOutputCP(CP_UTF8);
{$IFDEF USELOG}
	Logger := TStringList.Create;
{$ELSE}
	Logger := nil;
{$ENDIF}
	Writeln('Dolphin 🐬 PascalGPT Trainer Demo 1.0 - 23-02-26');
	Writeln('');

	// Parse CLI arguments
	ConfigFile := 'config.json';
	TrainConfigFile := '';
	DatasetFilename := '';
	var
	i := 1;
	while i <= ParamCount do
	begin
		if (ParamStr(i) = '-c') and (i < ParamCount) then
		begin
			ConfigFile := ParamStr(i + 1);
			Inc(i, 2);
		end
		else if (ParamStr(i) = '-train') and (i < ParamCount) then
		begin
			TrainConfigFile := ParamStr(i + 1);
			Inc(i, 2);
		end
		else if (SameText(ParamStr(i), '-listgpu')) or (SameText(ParamStr(i), '--listgpu')) then
		begin
			TCUDAContext.Initialize;
			if TCUDAContext.IsCUDAAvailable then
			begin
				Writeln('Available CUDA Devices: ', TCUDAContext.GetDeviceCount);
				for var j := 0 to TCUDAContext.GetDeviceCount - 1 do
				begin
					var info := TCUDAContext.GetDeviceInfo(j);
					Writeln(Format(' [%d] %s (Compute %d.%d, %.1f GB VRAM)', [j, info.DeviceName, info.ComputeCapabilityMajor, info.ComputeCapabilityMinor, info.TotalMemory / 1073741824.0]));
				end;
			end
			else
				Writeln('CUDA is not available.');
			ExitCode := 0;
			Halt(0);
		end
		else
		begin
			// Assume it's the dataset filename if it's not a flag
			if DatasetFilename = '' then
				DatasetFilename := ParamStr(i);
			Inc(i);
		end;
	end;

	if not FileExists(DatasetFilename) then
	begin
		Writeln('Dataset file "' + DatasetFilename + '" not found.');
		ExitCode := 1;
		exit;
	end;

	Writeln('- Using configuration file: ' + ConfigFile);

	// 1. Eliminates the " ramp - up " cost.Keeps all CPUs with A thread ready.
	TThreadPool.Default.SetMinWorkerThreads(System.CPUCount - 1);

	// 2. Prevents Delphi from trying to
	// do more things at the same time than the hardware supports.
	// For pure mathematical calculation, 1 thread per logical CPU is the physical gain limit.
	TThreadPool.Default.SetMaxWorkerThreads(System.CPUCount - 1);
	Writeln('====== HARDWARE DETAILS ======');
	Writeln('CPU ThreadPool Diag');
	Writeln('System CPU Count: ' + System.CPUCount.ToString);
	Writeln('Min Worker Threads: ' + TThreadPool.Default.MinWorkerThreads.ToString);
	Writeln('Max Worker Threads: ' + TThreadPool.Default.MaxWorkerThreads.ToString);

	FormatSettings.DecimalSeparator := '.';

	AddToLog('');

	HasLogServer();

	try
		Main();

		if not InterruptReceived then
			Readln;

	finally
		if Assigned(DM) then
			DM.Free;
	end;

end.
