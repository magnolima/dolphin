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
	ParityProbe in 'ParityProbe.pas',
	TrainerCheckpoint in 'TrainerCheckpoint.pas';

const
	MODEL_PATH = 'model';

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
	Logger: TStringList;
	ConfigFile: String;
	TrainConfigFile: String;
	DatasetFilename: String;
	VocabMinFrequency: Integer;
	FullLogLevel: Boolean;
	InterruptReceived: Boolean = False;
	NonInteractive: Boolean = False; // -y : never wait for console input
	ResumeFromCache: Boolean = False; // -resume : reuse cached embeddings/sequences without asking
	ForceDevice: string = ''; // -cpu / -gpu : overrides Training.UseGPUTraining of the loaded configuration
	ProbeSequences: TArray<TArray<Integer>>; // Phase 0 parity probe input (picked from validation data)
	ResumeCheckpoint: Boolean = False; // S9: this run continues from model\<dataset>\cache\checkpoint.bin
	ResumeInfo: TCheckpointInfo;

procedure DisplayHelp;
begin
	Writeln('Dolphin 🐬 PascalGPT Demo - Usage:');
	Writeln('  PascalGPT_Demo.exe [options] <dataset_filename>');
	Writeln('');
	Writeln('Options:');
	Writeln('  -c <file>       Load configuration from JSON file (default: config.json)');
	Writeln('  -train <file>   Load training configuration overrides from JSON file');
	Writeln('  -listgpu        List available CUDA GPUs and exit');
	Writeln('  -y              Non-interactive: never prompt (new run unless -resume, no logserver)');
	Writeln('  -resume         Continue this dataset''s interrupted run (model\<dataset>\cache\checkpoint.bin) without asking');
	Writeln('  -cpu | -gpu     Train on the CPU / the GPU, whatever Training.UseGPUTraining says');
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

// -cpu / -gpu win over Training.UseGPUTraining of whatever configuration was loaded (also on resume)
procedure ApplyDeviceOverride;
begin
	if ForceDevice = '' then
		Exit;
	TrainingConfig.UseGPUTraining := ForceDevice = 'gpu';
	AddToLog(Format(' - Command line -%s: UseGPUTraining = %s', [ForceDevice, BoolToStr(TrainingConfig.UseGPUTraining, True)]));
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

function CheckpointPath: string;
begin
	Result := TPath.Combine(TPascalGPTStorage.CacheDir, CHECKPOINT_FILE);
end;

// Overwrite = new run: the model folder keeps the config of the run that produced it, so a later
// resume rebuilds exactly that model.
procedure CreateModelPath(Overwrite: Boolean = False);
var
	destconfig: string;
begin
	// we are going to copy the current config.json to the model folder
	// next time if user chooses to continue the training that config will be used
	// instead of the .\config.json, however we are using the {datasetname}.json
	// this is due config.json into the model is already the expected file name for the safetensor
	ForceDirectories(ModelPath);
	destconfig := TPath.Combine(ModelPath, Dataset.DatasetName + '.json');
	if not SameFileName(ExpandFileName(ConfigFile), ExpandFileName(destconfig)) then
		if Overwrite or not FileExists(destconfig) then
			TFile.Copy(ConfigFile, destconfig, True);
	// default is the same but for continuation to training we should use the configuration model
	// into the folder
	ConfigFile := destconfig;
end;

// Phase 3: Hugging Face files. tokenizer.json (+ vocab.json/merges.txt, tokenizer configs) from the BPE
// processor, Dolphin's own ids for sample texts (tokenizer_probe.json, checked by
// Demos\trainer\parity\hf_check.py) and the modeling code that config.json's auto_map points to.
procedure ExportHFFiles(const OutDir: string);
const
	HF_FILES: array [0 .. 1] of string = ('configuration_pascalgpt.py', 'modeling_pascalgpt.py');
var
	Duplicates, i, Step: Integer;
	Samples: TArray<string>;
	SrcDir, FileName: string;
begin
	if not Assigned(Vocabulary) or not Assigned(Vocabulary.BPEProcessor) then
	begin
		AddToLog('* HF export skipped: no BPE vocabulary in memory');
		Exit;
	end;
	Duplicates := Vocabulary.BPEProcessor.ExportHFTokenizer(OutDir, TransformerConfig.MaxSeqLength);
	if Duplicates > 0 then
		AddToLog(Format('* WARNING: %d token ids duplicate the bytes of another id and are missing from tokenizer.json',
			[Duplicates]));
	AddToLog('* Exported HF tokenizer: tokenizer.json, tokenizer_config.json, special_tokens_map.json, vocab.json, merges.txt');

	Samples := nil;
	if Assigned(Dataset) and (Dataset.ExampleCount > 0) then
	begin
		Step := Dataset.ExampleCount div 300;
		if Step < 1 then
			Step := 1;
		i := 0;
		while (i < Dataset.ExampleCount) and (Length(Samples) < 300) do
		begin
			Samples := Samples + [Dataset.GetExample(i).Text];
			Inc(i, Step);
		end;
	end;
	try
		RunTokenizerProbe(Vocabulary, Samples, OutDir,
			procedure(const Msg: string)
			begin
				AddToLog(Msg);
			end);
	except
		on E: Exception do
			AddToLog('* Tokenizer probe failed: ' + E.ClassName + ': ' + E.Message);
	end;

	// build_trainer.bat copies Python\hf\*.py to <exe folder>\hf
	SrcDir := TPath.Combine(ExtractFilePath(ParamStr(0)), 'hf');
	for FileName in HF_FILES do
		if FileExists(TPath.Combine(SrcDir, FileName)) then
			TFile.Copy(TPath.Combine(SrcDir, FileName), TPath.Combine(OutDir, FileName), True)
		else
			AddToLog('* HF modeling file not found (run build_trainer.bat): ' + TPath.Combine(SrcDir, FileName));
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
		if FileExists(DatasetFilename) then
		begin

			Dataset.DatasetName := ExtractFileName(DatasetFilename);
			Dataset.DatasetName := StringReplace(Dataset.DatasetName, TPath.GetExtension(Dataset.DatasetName), '', []);
			ModelPath := '.' + TPath.DirectorySeparatorChar + MODEL_PATH + TPath.DirectorySeparatorChar + Dataset.DatasetName
				 + TPath.DirectorySeparatorChar;
			//

			CreateModelPath(True);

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

	// S6: Vocabulary.MinFrequency from the config (it used to be ignored: always 0). Pairs seen fewer
	// times are not merged; 0 = merge until the vocabulary target is reached.
	AddToLog(Format(' -> Building vocabulary (MinFrequency %d)', [VocabMinFrequency]));
	Vocabulary := TPascalGPTVocabulary.CreateFromDataset(Dataset, VocabMinFrequency, EmbeddingConfig.VocabSize);

	// Early exit for TokenizerOnly objective
	if TrainingConfig.TrainingObjective = toTokenizerOnly then
	begin
		AddToLog('');
		AddToLog('Training objective reached: TokenizerOnly');
		AddToLog('Exporting tokenizer files...');
		ExportHFFiles(ModelPath);
		AddToLog('Pipeline terminated successfully.');
		AddToLog('=================================');
		Result := True;
		exit;
	end;

	// Sentence embeddings still build the vocabulary and embeddings here; the pairs are loaded in TrainingModel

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

// Resume this dataset's interrupted run when its checkpoint matches (asks unless -y/-resume); otherwise
// clear this model's cache. True = resuming (vocabulary, embeddings and configs reloaded).
function TryResumeRun: Boolean;
var
	LEmbeddingConfig: TEmbeddingConfig;
	MetaJSON, WhyNot: string;
	Saved: TCheckpointInfo;
begin
	Result := False;
	ResumeCheckpoint := False;
	// S9: the cache folder is this model's own (model\<dataset>\cache\). A run resumes only from a
	// checkpoint that belongs to it; otherwise this model's cache is wiped and the run starts from zero.
	WhyNot := '';
	if not TPascalGPTStorage.VerifyCachedEmbeddings(LEmbeddingConfig) then
		WhyNot := 'no cached run'
	else if not (TPascalGPTModel.ReadCheckpointMeta(CheckpointPath, MetaJSON) and
		TCheckpointInfo.FromJSON(MetaJSON, Saved)) then
		WhyNot := 'no checkpoint (the previous run completed, or stopped before its first save)'
	else if not FileExists(LEmbeddingConfig.Source) then
		WhyNot := 'its dataset file is gone (' + LEmbeddingConfig.Source + ')'
	else if LEmbeddingConfig.EmbedDim <> EmbeddingConfig.EmbedDim then
		WhyNot := Format('EmbedDim changed in the config (cache %d, config %d)', [LEmbeddingConfig.EmbedDim,
			EmbeddingConfig.EmbedDim])
	else
		WhyNot := CheckpointMismatch(Saved, CheckpointIdentity(DatasetFilename, LEmbeddingConfig, TransformerConfig,
			TrainingConfig.Epochs));
	if WhyNot <> '' then
	begin
		if WhyNot <> 'no cached run' then
			Writeln('Cached run for this dataset can''t be resumed: ' + WhyNot + '.');
	end
	else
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
		Writeln(Format('  Checkpoint: epoch %d/%d, step %d (%s, saved %s)', [Saved.Epoch, Saved.Epochs,
			Saved.NextBatch + 1, Saved.Reason, Saved.SavedAt]));
		Writeln('');
		var
			resp: string := 'Y';
		if NonInteractive or ResumeFromCache then
		begin
			resp := IfThen(ResumeFromCache, 'Y', 'N');
			Writeln('Resume this run (yes)? (Y/N) ' + resp + ' [from command line]');
		end
		else
		begin
			Write('Resume this run (yes)? (Y/N) ');
			Readln(resp);
			if resp.IsEmpty then
				resp := 'Y';
		end;
		if SameText(resp, 'Y') then
		begin
			// Set parameters from cached information - copy FIRST, then set flags
			EmbeddingConfig := LEmbeddingConfig;
			EmbeddingConfig.LoadFromCache := True; // load trained embeddings
			EmbeddingConfig.LoadDictionary := True; // load token dictionary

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
			ApplyDeviceOverride;
			AddToLog('Reloaded configuration from: ' + ConfigFile);
			// The config holds the vocabulary *target*; the cache holds the real one. Keep the cached
			// fields, or the embeddings load with the wrong shape.
			EmbeddingConfig.VocabSize := LEmbeddingConfig.VocabSize;
			EmbeddingConfig.Source := LEmbeddingConfig.Source;
			EmbeddingConfig.LoadFromCache := True;
			EmbeddingConfig.LoadDictionary := True;
			ResumeCheckpoint := True;
			ResumeInfo := Saved;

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
			// F29: TransformerConfig is the reloaded one as is. It used to be rebuilt here with
			// TTransformerConfig.Create(...), which reset UsePreNorm, UseCausalMask, FFInitScale and DropoutRate
			// to defaults and switched a no-positional-encoding config to RoPE, so a resumed run could train a
			// different architecture than the one it started.
			Result := True;
			exit;
		end;
		Writeln('Resume declined. Starting a new run.');
	end;
	Writeln('Starting from zero: this model''s cache is cleared (' + TPascalGPTStorage.CacheDir + ').');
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

procedure TrainingModel();
var
	TrainData, ValData: TArray<TArray<Integer>>;
	trainer: TPascalGPTTrainer;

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
				EffectiveChunkLen := TransformerConfig.MaxSeqLength; // default to MaxSeqLength

			EffectiveChunkStride := TrainingConfig.ChunkStride;
			if EffectiveChunkStride <= 0 then
				EffectiveChunkStride := EffectiveChunkLen; // no overlap by default

			AddToLog(Format(' - Chunk Length: %d | Chunk Stride: %d', [EffectiveChunkLen, EffectiveChunkStride]));
		end
		else
		begin
			EffectiveChunkLen := TransformerConfig.MaxSeqLength;
			EffectiveChunkStride := TransformerConfig.MaxSeqLength;
		end;

		// Step 1: Create shuffled indices (reproducible with seed)
		Seed := 1337; // Fixed seed for reproducibility
		Indices := BuildShuffledIndices(Dataset.Examples.Count, Seed);

		// Step 2: Split indices into Train/Val (BEFORE tokenization/chunking)
		SplitIndices(Indices, ValidationSplit, TrainIdx, ValIdx);

		AddToLog(Format(' - Split: %d training, %d validation examples', [Length(TrainIdx), Length(ValIdx)]));

		// Step 3: Sanitize sequences separately for Train and Val (with interrupt support)
		AddToLog(' - Sanitizing training sequences...');
		SanitizeSequencesByIndex(Dataset, Vocabulary, TransformerConfig.MaxSeqLength, TrainIdx, TrainData, AggTrain,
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
		SanitizeSequencesByIndex(Dataset, Vocabulary, TransformerConfig.MaxSeqLength, ValIdx, ValData, AggVal, TrainingConfig.SequenceMode,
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

	AddToLog(Format(' >> MaxSeqLength: %d | EmbedDim: %d | HiddenDim: %d', [TransformerConfig.MaxSeqLength,
		TransformerConfig.EmbedDim, TransformerConfig.HiddenDim]));

	if Dataset.Examples.Count > 0 then
		AddToLog(Format(' >> Examples: %d', [Dataset.Examples.Count]))
	else
		AddToLog(' >> Examples: (from cache)');
	AddToLog(Format(' >> ValidationSplit: %.2f', [TrainingConfig.ValidationSplit]));
	AddToLog(Format(' >> VocabSize (eff.): %d', [Vocabulary.Size]));
	AddToLog(Format(' >> LRDecayRate: %.3f', [TrainingConfig.LRDecayRate]));
	AddToLog(' >> ShuffleEachEpoch: ' + BoolToStr(TrainingConfig.ShuffleEachEpoch, True));
	// Build TrainData / ValData from real dataset tokens
	AddToLog('');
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
	// Phase 0: keep a few held-out sequences (different lengths) for the post-export parity probe
	if Length(ValData) > 0 then
		ProbeSequences := PickProbeSequences(ValData, 4, 8)
	else
		ProbeSequences := PickProbeSequences(TrainData, 4, 8);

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
	// Test hook: DOLPHIN_STOP_AFTER_STEPS=N behaves like Ctrl+C after N training steps (resume tests)
	var
	StopAfter := StrToIntDef(GetEnvironmentVariable('DOLPHIN_STOP_AFTER_STEPS'), 0);
	var
	StepsSeen := 0;
	LCallbacks.ShouldStop := function: Boolean
		begin
			Inc(StepsSeen);
			if (StopAfter > 0) and (StepsSeen = StopAfter) and not InterruptReceived then
			begin
				Writeln(Format('*** DOLPHIN_STOP_AFTER_STEPS=%d reached - stopping as if Ctrl+C', [StopAfter]));
				InterruptReceived := True;
			end;
			Result := InterruptReceived;
		end;

	LCallbacks.OnEpochEnd :=
		procedure(Epoch: Integer; AvgLoss: Double)
		var
			LTempWeights: TDoubleMatrix;
		begin
			// Snapshot of the trained embeddings (FP64 master; the FP16 copy is only synced at the end)
			if Assigned(Embeddings.MasterWeights) then
				TPascalGPTStorage.StoreEmbeddingsToCache(EmbeddingConfig, Vocabulary.TokenDictionary, Embeddings.MasterWeights)
			else
			begin
				LTempWeights := Embeddings.Weights.ToDoubleMatrix;
				try
					TPascalGPTStorage.StoreEmbeddingsToCache(EmbeddingConfig, Vocabulary.TokenDictionary, LTempWeights);
				finally
					LTempWeights.Free;
				end;
			end;
			AddToLog(Format(' * Exporting embeddings epoch %d to NPY', [Epoch]));
			TPascalGPTStorage.ExportEmbeddingsToNPY(ModelPath + 'Embeddings.npy');
		end;

	// S9: resume checkpoint (weights + position) into this model's cache folder
	LCallbacks.OnCheckpoint :=
		procedure(Epoch, NextBatch: Integer; Reason: string)
		var
			Info: TCheckpointInfo;
			SW: TStopwatch;
		begin
			Info := CheckpointIdentity(DatasetFilename, EmbeddingConfig, TransformerConfig, TrainingConfig.Epochs);
			Info.Epoch := Epoch;
			Info.NextBatch := NextBatch;
			Info.Reason := Reason;
			SW := TStopwatch.StartNew;
			try
				Model.SaveCheckpoint(CheckpointPath, Info.ToJSON);
				AddToLog(Format(' * Checkpoint saved (%s): resume at epoch %d step %d [%.2f s]', [Reason, Epoch, NextBatch + 1,
					SW.Elapsed.TotalSeconds]));
			except
				on E: Exception do
					AddToLog(' * Checkpoint save failed: ' + E.Message);
			end;
		end;

	trainer.Callbacks := LCallbacks;
	if ResumeCheckpoint then
	begin
		trainer.ResumeEpoch := ResumeInfo.Epoch;
		trainer.ResumeBatch := ResumeInfo.NextBatch;
	end;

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
	if FileExists(TPascalGPTStorage.DBFile(Filename)) then
	begin
		DestPath := TPath.Combine(ModelFolder, Filename);
		DestPath := StringReplace(DestPath, '.cached', PASCALGPT_RAW_EXT, []);
		if FileExists(DestPath) then
			TFile.Delete(DestPath);
		TFile.Copy(TPascalGPTStorage.DBFile(Filename), DestPath);
	end;
end;

// Export after training (completed or interrupted): embeddings cache/NPY, model.safetensors + config.json,
// HF files, and the parity probe (Dolphin's own logits for held-out sequences, checked by
// Demos\trainer\parity\parity_check.py).
procedure ExportTrainedModel;
begin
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

	// 'model.safetensors' is the only name transformers' from_pretrained loads (and what the
	// runner and finetuner demos look for); float32 is recorded in config.json's torch_dtype.
	var
	Filename := Model.SaveSafetensors(Model.ModelPath + 'model.safetensors');

	SaveConfigJSONSaveTensors(Model.ModelPath + 'config.json', EmbeddingConfig, TransformerConfig);
	ExportHFFiles(Model.ModelPath); // again at the end: a resumed run may not have passed step 4.2

	if Filename <> '' then
		AddToLog(Format('* Model saved successfully: "%s"', [Filename]));

	// Phase 0: dump Dolphin's own logits/loss for held-out sequences next to the exported model,
	// so Demos\trainer\parity\parity_check.py can compare them against an independent reference.
	if (Filename <> '') and (TrainingConfig.TrainingObjective <> toSentenceEmbeddings) and (Length(ProbeSequences) > 0) then
	begin
		try
			RunParityProbe(Model, ProbeSequences, Model.ModelPath, ExtractFileName(Filename),
				procedure(const Msg: string)
				begin
					AddToLog(Msg);
				end);
		except
			on E: Exception do
				AddToLog('* Parity probe failed: ' + E.ClassName + ': ' + E.Message);
		end;
	end;
end;

procedure GenerateModelAndTraining(ALoadFromCache: Boolean);
begin
	AddToLog('=== Building full PascalGPT model... ===');

	EmbeddingConfig.LoadFromCache := ALoadFromCache;

	Model := TPascalGPTModel.Create(TransformerConfig, EmbeddingConfig, Vocabulary, Embeddings);
	// F17: the model owns its embedding layer. On resume it adopts the cached Embeddings object; on a
	// new run it builds its own, and the pipeline's copy is never trained (saving that copy put
	// untrained values in embeddings.db and Embeddings.npy). From here on Embeddings is the model's
	// layer and is freed by the model, never here.
	if Model.EmbeddingLayer <> Embeddings then
		Embeddings.Free;
	Embeddings := Model.EmbeddingLayer;
	Model.ModelPath := ModelPath;
	try
		Model.ShowStatistics;
		// S9: continue from the checkpoint (weights; the position is passed to the trainer)
		if ResumeCheckpoint then
		begin
			if not Model.LoadCheckpoint(CheckpointPath) then
				raise Exception.Create('Checkpoint does not match this model; run again without -resume to start from zero.');
			AddToLog(Format('* Weights restored from %s (epoch %d, step %d)', [CheckpointPath, ResumeInfo.Epoch,
				ResumeInfo.NextBatch + 1]));
		end;
		//
		// Train...
		TrainingModel();
		// A completed run has nothing to resume: drop its checkpoint so the next run starts from zero
		if (not InterruptReceived) and FileExists(CheckpointPath) then
		begin
			TFile.Delete(CheckpointPath);
			AddToLog('* Run complete: checkpoint removed.');
		end;
		//
		if InterruptReceived then
			AddToLog('*** Training interrupted - saving current model state...');
		ExportTrainedModel;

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
			AddToLog('*** Training interrupted - checkpoint kept in ' + TPascalGPTStorage.CacheDir +
				'; run the same dataset again (or with -resume) to continue.');
		end;

		if Assigned(Model) then
		begin
			Embeddings := nil; // owned by the model (F17)
			Model.Free;
			Model := nil;
		end;

	end;

end;

// Be aware the version of Chroma DB API used during the initial development
// was v2, this can be changed in the lib unit constant
//
procedure StoreToChromaDB();
var
	Collection: String;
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

// New run: corpus -> vocabulary -> embeddings (+ tokenizer/embedding exports). False = stop.
function InitNewModel: Boolean;
begin
	AddToLog('1. Loading dataset and generating frequency words database: ' + DatasetFilename);
	Result := PrepareCorpusPipeline();
	if Result then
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

		AddToLog(' 4.2 Exporting HuggingFace tokenizer');
		ExportHFFiles(ModelPath);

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
			AddToLog('  - tokenizer.json, vocab.json, merges.txt (Hugging Face)');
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

	// Parameter count (S8: positions are sinusoidal, not parameters; biases included). VocabSize is the
	// configured target: the BPE vocabulary can only be smaller, so this is an upper bound.
	NumParams := Int64(VocabSize) * EmbedDim; // Token embeddings
	NumParams := NumParams + (Int64(NumLayers) * (4 * (Int64(EmbedDim) * EmbedDim + EmbedDim) + // Q, K, V, Out + biases
		 2 * Int64(EmbedDim) * HiddenDim + HiddenDim + EmbedDim + // FFN up + down + biases
		 4 * EmbedDim // LayerNorms: gamma + beta x 2
		 ));
	NumParams := NumParams + 2 * EmbedDim; // final LayerNorm
	NumParams := NumParams + (Int64(VocabSize) * EmbedDim) + VocabSize; // Output projection + bias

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
	// Main Program: stages
	****************************************************** *)

procedure LogConfiguration;
begin
	AddToLog('');
	AddToLog('* Model Configuration Loaded: ' + TrainingConfig.Description);
	AddToLog('  Log Level: ' + IfThen(FullLogLevel, 'full', 'normal'));
	AddToLog('  Vocabulary Size: ' + IntToStr(EmbeddingConfig.VocabSize));
	AddToLog('  Vocabulary MinFrequency: ' + IntToStr(VocabMinFrequency));
	AddToLog('  Embedding Dim: ' + IntToStr(EmbeddingConfig.EmbedDim));
	AddToLog('  Embedding MaxSeq: ' + IntToStr(EmbeddingConfig.MaxSeqLength));
	AddToLog('  Transformer Layers: ' + IntToStr(TransformerConfig.NumLayers));
	AddToLog('  Transformer Heads: ' + IntToStr(TransformerConfig.NumHeads));
	AddToLog('  Transformer Hidden Dim: ' + IntToStr(TransformerConfig.HiddenDim));
	AddToLog('  Training Epochs: ' + IntToStr(TrainingConfig.Epochs));
	if TransformerConfig.UseRoPE then
		AddToLog('  Positional encoding: RoPE')
	else if EmbeddingConfig.UseAbsolutePositionalEncoding then
		AddToLog('  Positional encoding: absolute (sinusoidal)')
	else
		AddToLog('  Positional encoding: none');
	AddToLog('  Normalization: ' + IfThen(TransformerConfig.UsePreNorm, 'pre-norm', 'post-norm'));
	AddToLog(Format('  Initial Scale: %0.5f', [TransformerConfig.FFInitScale]));
	AddToLog(Format('  Learning rate: %0.5f', [TrainingConfig.LearningRate]));
	case TrainingConfig.TrainingObjective of
		TTrainingObjective.toFullModel:
			AddToLog('  Training Objective: Full Model');
		TTrainingObjective.toTokenizerOnly:
			AddToLog('  Training Objective: Tokenizer Only');
		TTrainingObjective.toEmbeddingsOnly:
			AddToLog('  Training Objective: Embeddings Only');
		TTrainingObjective.toFineTune:
			begin
				AddToLog('  Training Objective: Fine Tune');
				// S10: kept as is (decision 4), but say what it does
				AddToLog('  * Note: this demo loads no base weights for FineTune, it trains from scratch.' +
					' Use Demos\finetuner to fine-tune a trained model.');
			end;
		TTrainingObjective.toSentenceEmbeddings:
			AddToLog('  Training Objective: Sentence Embeddings');
	end;
	if ConfigFile <> '' then
		AddToLog('  Config File: ' + ConfigFile);
	if TrainConfigFile <> '' then
		AddToLog('  Train Config File: ' + TrainConfigFile);
	AddToLog('  Dataset: ' + DatasetFilename);
	AddToLog('');
end;

// CUDA kernels and the VRAM estimate. False = stop (kernels missing, or the user declined).
function SetupCUDA: Boolean;
var
	Cfg: TCUDAMathConfig;
	EstimatedGB: Double;
	SeqLenEstimate: Integer;
	Resp: string;
begin
	Result := True;
	if not CudaAvailable then
		Exit;

	// Every op large enough goes to the GPU; CPU-mode runs clear ForceCUDA again in the trainer (F13)
	Cfg := TCUDAMathConfig.Default;
	Cfg.ForceCUDA := True;
	TCUDAMath.Config := Cfg;
	TCUDAKernelManager.Init(PASCALGPT_MATH_PTX);
	if not TCUDAKernelManager.LoadKernels then
	begin
		AddToLog('Error loading math kernel');
		Exit(False);
	end;
	TCUDAMath.Initialize;

	AddToLog('Estimated VRAM Usage for the current configuration ');
	SeqLenEstimate := TransformerConfig.MaxSeqLength;
	if (TrainingConfig.SequenceMode = smChunk) and (TrainingConfig.ChunkLen > 0) and
		(TrainingConfig.ChunkLen < SeqLenEstimate) then
		SeqLenEstimate := TrainingConfig.ChunkLen;
	if EstimateVRAMUsage(EmbeddingConfig.VocabSize, EmbeddingConfig.EmbedDim, TransformerConfig.HiddenDim,
		TransformerConfig.NumLayers, TransformerConfig.NumHeads, SeqLenEstimate, TrainingConfig.BatchSize,
		TrainingConfig.UseTrueBatch, TransformerConfig.UseCausalMask, TrainingConfig.UseGPUTraining, EstimatedGB) then
		Exit;

	if NonInteractive then
	begin
		AddToLog('* VRAM estimate exceeds free memory; continuing anyway (non-interactive run).');
		Exit;
	end;
	Write('VRAM insufficient. Continue anyway? (Y/N) [N]: ');
	Resp := '';
	Readln(Resp);
	Result := SameText(Resp, 'Y');
	if Result then
		AddToLog('* User chose to proceed despite VRAM warning.')
	else
		AddToLog('*** Training aborted by user - insufficient VRAM.');
end;

procedure Main;
begin
	// Defaults, then config.json (+ -train overrides)
	EmbeddingConfig := TEmbeddingConfig.Default;
	EmbeddingConfig.Logger := Logger;
	TransformerConfig := TTransformerConfig.Default;
	TransformerConfig.Logger := Logger;
	TrainingConfig := TTrainingConfig.Default;
	TrainingConfig.Logger := Logger;

	CheckForCuda();
	LoadConfigurations(ConfigFile, TrainConfigFile, EmbeddingConfig, TransformerConfig, TrainingConfig, VocabMinFrequency,
		FullLogLevel);
	ApplyDeviceOverride;
	LogConfiguration;
	if not SetupCUDA then
		Exit;

	Stopwatch := TStopwatch.StartNew; // also times resumed runs
	Dataset := TPascalGPTDataset.Create;
	Dataset.Logger := Logger;

	// S9: this model's caches live in model\<dataset>\cache\, never shared with other datasets
	TPascalGPTStorage.SetCacheDir(CacheFolderFor(ModelFolderFor(DatasetFilename, MODEL_PATH)));
	try
		// Data: resume this dataset's interrupted run, or build vocabulary + embeddings from the corpus
		if TryResumeRun() then
			EmbeddingConfig.LoadDictionary := False // S1: the cached vocabulary is kept
		else if not InitNewModel then
			Exit;

		if TrainingConfig.TrainingObjective in [toTokenizerOnly, toEmbeddingsOnly] then
		begin
			AddToLog('Skipping model creation (objective does not require Transformer)');
			Exit;
		end;

		// The transformer is built on the embedding layer: same width and context
		TransformerConfig.EmbedDim := EmbeddingConfig.EmbedDim;
		TransformerConfig.MaxSeqLength := EmbeddingConfig.MaxSeqLength;
		TransformerConfig.Logger := Logger;
		TransformerConfig.IsCUDAAvailable := CudaAvailable;

		// Model, training, export. Ctrl+C stops at the next step and still exports.
		SetConsoleCtrlHandler(@ConsoleCtrlHandler, True);
		GenerateModelAndTraining(EmbeddingConfig.LoadFromCache);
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

// Starts a program and returns at once (the child keeps running on its own)
procedure StartDetached(const ACommandLine: string);
var
	SI: TStartUpInfo;
	PI: TProcessInformation;
begin
	FillChar(SI, SizeOf(SI), 0);
	SI.cb := SizeOf(SI);
	SI.dwFlags := STARTF_USESHOWWINDOW;
	SI.wShowWindow := SW_SHOWNORMAL;
	if CreateProcess(nil, PChar(ACommandLine), nil, nil, False, 0, nil, nil, SI, PI) then
	begin
		CloseHandle(PI.hProcess);
		CloseHandle(PI.hThread);
	end;
end;

// Optional: offer to start <exe folder>\logserver\logserver.exe for this model's folder
procedure HasLogServer;
var
	ExeDir, LogServer, ModelFolder, Resp: string;
begin
	ExeDir := ExtractFilePath(ParamStr(0));
	LogServer := TPath.Combine(ExeDir, 'logserver' + TPath.DirectorySeparatorChar + 'logserver.exe');
	if NonInteractive or not FileExists(LogServer) then
		Exit;

	ModelFolder := MODEL_PATH + TPath.DirectorySeparatorChar + ChangeFileExt(ExtractFileName(DatasetFilename), '');
	Writeln('Logserver is ready for: ' + ModelFolder);
	Write('Start Logserver for "' + DatasetFilename + '" (Y/N)? ');
	Resp := '';
	Readln(Resp);
	if SameText(Resp, 'Y') then
	begin
		ForceDirectories(ExeDir + ModelFolder);
		StartDetached(LogServer + ' ' + ExeDir + ModelFolder);
		ShellExecute(0, 'open', PChar(ExeDir + 'logserver' + TPath.DirectorySeparatorChar + 'index.html'), nil, nil,
			SW_SHOWNORMAL);
	end;
end;

procedure ListGPUs;
begin
	TCUDAContext.Initialize;
	if not TCUDAContext.IsCUDAAvailable then
	begin
		Writeln('CUDA is not available.');
		Exit;
	end;
	Writeln('Available CUDA Devices: ', TCUDAContext.GetDeviceCount);
	for var j := 0 to TCUDAContext.GetDeviceCount - 1 do
	begin
		var
		Info := TCUDAContext.GetDeviceInfo(j);
		Writeln(Format(' [%d] %s (Compute %d.%d, %.1f GB VRAM)', [j, Info.DeviceName, Info.ComputeCapabilityMajor,
			Info.ComputeCapabilityMinor, Info.TotalMemory / 1073741824.0]));
	end;
end;

// False = nothing to run (help, -listgpu, or no dataset); ExitCode is set
function ParseCommandLine: Boolean;
var
	i: Integer;
	Arg: string;
begin
	Result := False;
	ConfigFile := 'config.json';
	TrainConfigFile := '';
	DatasetFilename := '';
	i := 1;
	while i <= ParamCount do
	begin
		Arg := ParamStr(i);
		if (Arg = '-c') and (i < ParamCount) then
		begin
			ConfigFile := ParamStr(i + 1);
			Inc(i);
		end
		else if (Arg = '-train') and (i < ParamCount) then
		begin
			TrainConfigFile := ParamStr(i + 1);
			Inc(i);
		end
		else if SameText(Arg, '-y') or SameText(Arg, '--yes') then
			NonInteractive := True
		else if SameText(Arg, '-resume') or SameText(Arg, '--resume') then
			ResumeFromCache := True
		else if SameText(Arg, '-cpu') or SameText(Arg, '-gpu') then
			ForceDevice := LowerCase(Arg.Substring(1))
		else if SameText(Arg, '-h') or SameText(Arg, '--help') then
		begin
			DisplayHelp;
			Exit;
		end
		else if SameText(Arg, '-listgpu') or SameText(Arg, '--listgpu') then
		begin
			ListGPUs;
			Exit;
		end
		else if DatasetFilename = '' then
			DatasetFilename := Arg; // the first non-flag argument is the dataset
		Inc(i);
	end;

	// ExtractFileName/ExtractFilePath only split on '\': normalise "datasets/x.txt" style paths
	if DatasetFilename <> '' then
		DatasetFilename := ExpandFileName(StringReplace(DatasetFilename, '/', '\', [rfReplaceAll]));
	if not FileExists(DatasetFilename) then
	begin
		Writeln('Dataset file "' + DatasetFilename + '" not found.');
		ExitCode := 1;
		Exit;
	end;
	Result := True;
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

	if not ParseCommandLine then
		Exit;
	Writeln('- Using configuration file: ' + ConfigFile);

	// One worker per logical CPU (minus one), all kept ready: no thread ramp-up, no oversubscription
	TThreadPool.Default.SetMinWorkerThreads(System.CPUCount - 1);
	TThreadPool.Default.SetMaxWorkerThreads(System.CPUCount - 1);
	Writeln('====== HARDWARE DETAILS ======');
	Writeln('CPU ThreadPool Diag');
	Writeln('System CPU Count: ' + System.CPUCount.ToString);
	Writeln('Min Worker Threads: ' + TThreadPool.Default.MinWorkerThreads.ToString);
	Writeln('Max Worker Threads: ' + TThreadPool.Default.MaxWorkerThreads.ToString);

	FormatSettings.DecimalSeparator := '.';
	AddToLog('');
	HasLogServer();

	Main();
	if not (InterruptReceived or NonInteractive) then
		Readln;
end.
