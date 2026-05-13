{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	
	PascalGPT Finetuner
	Dedicated application for fine-tuning models on instruction-following datasets.

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	*** Warning ***
	*** This code should be compiled for 64bit ***
	=============================================================================== }
program pascalgpt.finetuner;

{$APPTYPE CONSOLE}

uses
{$IFDEF UseFastMM}
	FastMM4,
{$ENDIF }
{$IFDEF WIN64}
	Windows,
{$ENDIF}
	System.SysUtils,
	System.Types,
	System.Classes,
	System.JSON,
	System.StrUtils,
	System.IOUtils,
	System.Diagnostics,
	System.Generics.Collections,
	Math,
	Matrix,
	pascalgpt.FP16Matrix,
	pascalgpt.CUDA,
	pascalgpt.CUDA.Math,
	pascalgpt.Types,
	pascalgpt.Helpers,
	pascalgpt.Helper.Configuration,
	pascalgpt.Vocabulary,
	pascalgpt.Embeddings,
	pascalgpt.TransformerBlock,
	pascalgpt.Model,
	pascalgpt.Training,
	pascalgpt.Training.Logger,
	PascalGPT.InstructionData,
	PascalGPT.Instructor;

const
	MODEL_PATH = 'model';

var
	Vocabulary: TPascalGPTVocabulary;
	Embeddings: TPascalGPTEmbeddings;
	Model: TPascalGPTModel;
	Instructor: TPascalGPTInstructor;
	InstructionData: TInstructionDataset;
	ModelPath: String;
	InstructionConfig: TInstructionConfig;
	Stopwatch: TStopwatch;
	CudaAvailable: Boolean;

	Logger: TStringList;
	CurrentConfigFilename: string;
	DatasetFilename: string;
	InterruptReceived: Boolean = False;

procedure DisplayHelp;
begin
	Writeln('Dolphin 🐬 PascalGPT Instructor - Usage:');
	Writeln('  pascalgpt.instructor.exe [options] <instruction_dataset.json>');
	Writeln('');
	Writeln('Options:');
	Writeln('  -c <file>       Load configuration from JSON file (default: instruction.json)');
	Writeln('');
	Writeln('Example:');
	Writeln('  pascalgpt.instructor.exe -c my_instruction_config.json');
	Writeln('');
end;

procedure _AddToLog(const AText: string);
begin
	Writeln(AText);
	if Assigned(Logger) then
		Logger.Add(AText);
end;

{$IFDEF WIN64}
function ConsoleCtrlHandler(dwCtrlType: DWORD): boolean; stdcall;
begin
	Result := False;
	if (dwCtrlType = CTRL_C_EVENT) or (dwCtrlType = CTRL_BREAK_EVENT) then
	begin
		if not InterruptReceived then
		begin
			InterruptReceived := True;
			Writeln('');
			Writeln('*** Interrupt received (Ctrl+C) - Stopping instruction tuning...');
			Writeln('*** Please wait for the current step to finish for a clean exit...');
		end;
		Result := True;
	end;
end;
{$ENDIF}

procedure CheckForCuda;
var
	CUDADeviceInfo: TCUDADeviceInfo;
const
	GIGABYTE = 1073741824;
begin
	CudaAvailable := False;
	try
		TCUDAContext.Initialize;
		CudaAvailable := TCUDAContext.IsCUDAAvailable;
		if CudaAvailable then
		begin
			CUDADeviceInfo := TCUDAContext.GetDeviceInfo;
			_AddToLog(Format('%s', [CUDADeviceInfo.DeviceName]));
			_AddToLog(Format(' * CUDA Version: %d - CUDA Cores %d', [CUDADeviceInfo.DriverVersion div 1000,
				 CUDADeviceInfo.CUDACoresCount]));
			_AddToLog(Format(' * VRAM Free/Total: %0.1f/%1.f GB', [CUDADeviceInfo.FreeMemory / GIGABYTE,
				 CUDADeviceInfo.TotalMemory / GIGABYTE]));
			_AddToLog(' * Calculations are being performed by the GPU');
		end
		else
			_AddToLog('CUDA is not installed or not available. Using CPU.');
	except
		_AddToLog('Error trying to initialize CUDA.');
	end;
end;

function LoadExistingModel: Boolean;
var
	WeightsPath: string;
	EmbedCfg: TEmbeddingConfig;
	TransCfg: TTransformerConfig;
begin
	Result := False;

	// Use the safetensors path from config; derive ModelPath from its directory
	if InstructionConfig.InputSafetensors <> '' then
	begin
		WeightsPath := InstructionConfig.InputSafetensors;
		ModelPath := ExtractFilePath(WeightsPath);
	end
	else
	begin
		// Fallback: derive path from dataset name
		var BaseName := ChangeFileExt(ExtractFileName(DatasetFilename), '');
		ModelPath := '.' + TPath.DirectorySeparatorChar + MODEL_PATH + TPath.DirectorySeparatorChar + BaseName + TPath.DirectorySeparatorChar;
		WeightsPath := TPath.Combine(ModelPath, 'model.safetensors');
	end;

	if not FileExists(WeightsPath) then
	begin
		Writeln(Format('Error: Base model not found at %s. You must pre-train a model first or specify a valid InputSafetensors in config.', [WeightsPath]));
		Exit;
	end;

	// Build EmbeddingConfig for loading from the .db cache produced by the trainer
	EmbedCfg := TEmbeddingConfig.Default;
	EmbedCfg.LoadFromCache := True;
	EmbedCfg.LoadDictionary := True;
	EmbedCfg.Logger := Logger;

	// Build TransformerConfig from InstructionConfig (must match the base model architecture)
	TransCfg := TTransformerConfig.Default;
	TransCfg.EmbedDim    := InstructionConfig.EmbedDim;
	TransCfg.MaxSeqLength := InstructionConfig.MaxSeqLength;
	TransCfg.NumHeads    := InstructionConfig.NumHeads;
	TransCfg.NumLayers   := InstructionConfig.NumLayers;
	TransCfg.HiddenDim   := InstructionConfig.HiddenDim;
	if TransCfg.HiddenDim <= 0 then
		raise Exception.Create('InstructionConfig.HiddenDim must be explicitly set (or present as n_inner in config.json).');
	TransCfg.FFActivation := InstructionConfig.ActivationType;
	TransCfg.UseRoPE     := InstructionConfig.UseRoPE;
	TransCfg.UseAbsolutePositionalEncoding := InstructionConfig.UseAbsolutePositionalEncoding;
	TransCfg.UseBias     := InstructionConfig.UseBias;
	TransCfg.DropoutRate := InstructionConfig.DropoutRate;
	TransCfg.Logger      := Logger;

	_AddToLog('Loading existing model from cache: ' + ModelPath);

	// TPascalGPTEmbeddings loads vocabulary internally from the DB when LoadFromCache=True
	Embeddings := TPascalGPTEmbeddings.Create(EmbedCfg);
	if not Assigned(Embeddings.Vocabulary) then
	begin
		Writeln('Error: Could not load vocabulary from embedding cache.');
		Exit;
	end;
	Vocabulary := Embeddings.Vocabulary;
	_AddToLog(Format('Loaded %d tokens in vocabulary.', [Vocabulary.Size]));

	// Create model (same pattern as pascalgpt.trainer.dpr)
	Model := TPascalGPTModel.Create(TransCfg, EmbedCfg, Vocabulary, Embeddings);

	// LoadSafetensors is a procedure; wrap in try/except to detect failures
	_AddToLog('Loading weights from SafeTensors...');
	try
		Model.LoadSafetensors(WeightsPath);
	except
		on E: Exception do
		begin
			Writeln('Error: Failed to load model weights: ' + E.Message);
			Exit;
		end;
	end;

	Result := True;
end;

procedure RunInstructionTuning;
var
	Tokens, Targets: TArray<Integer>;
	BatchInputs, BatchTargets: TArray<TArray<Integer>>;
	i: Integer;
	Callbacks: TTrainingCallbacks;
	TrainCfg: TTrainingConfig;  // Built from InstructionConfig
begin
	_AddToLog('Preparing instruction dataset...');

	InstructionData := TInstructionDataset.Create(Logger);

	// Simple extension check
	if SameText(ExtractFileExt(DatasetFilename), '.jsonl') then
		InstructionData.LoadFromJSONLine(DatasetFilename)
	else
		InstructionData.LoadFromJSONArray(DatasetFilename);

	if Length(InstructionData.Examples) = 0 then
	begin
		_AddToLog('Error: No instructions loaded. Aborting.');
		Exit;
	end;

	_AddToLog('Tokenizing instruction pairs and creating masks...');

	SetLength(BatchInputs, Length(InstructionData.Examples));
	SetLength(BatchTargets, Length(InstructionData.Examples));

	for i := 0 to High(InstructionData.Examples) do
	begin
		InstructionData.TokenizeExample(InstructionData.Examples[i], Vocabulary,
			InstructionConfig.MaxSeqLength, Tokens, Targets);
		BatchInputs[i] := Tokens;
		BatchTargets[i] := Targets;
	end;

	_AddToLog(Format('Ready for tuning. Number of sequences: %d', [Length(BatchInputs)]));

	// Build TTrainingConfig from InstructionConfig
	TrainCfg := TTrainingConfig.Default;
	TrainCfg.LearningRate           := InstructionConfig.LearningRate;
	TrainCfg.LRDecayRate            := InstructionConfig.LRDecayRate;
	TrainCfg.Epochs                 := InstructionConfig.Epochs;
	TrainCfg.BatchSize              := Max(1, InstructionConfig.BatchSize);
	TrainCfg.GradientClipNorm       := InstructionConfig.GradientClipNorm;
	TrainCfg.WeightDecay            := InstructionConfig.WeightDecay;
	TrainCfg.DropoutRate            := InstructionConfig.DropoutRate;
	TrainCfg.LossScaling            := InstructionConfig.LossScaling;
	TrainCfg.UseGPUTraining         := CudaAvailable and InstructionConfig.UseGPUTraining;
	TrainCfg.UseGPULoss             := CudaAvailable and InstructionConfig.UseGPULoss;
	TrainCfg.UseMixedPrecision      := InstructionConfig.UseMixedPrecision;
	TrainCfg.CacheClearEveryNSteps  := InstructionConfig.CacheClearEveryNSteps;
	// Instruction tuning always uses one sequence at a time (no true batch packing)
	TrainCfg.UseTrueBatch           := False;
	TrainCfg.Logger                 := Logger;

	Instructor := TPascalGPTInstructor.Create(Model, TrainCfg);

	Callbacks.OnEpochStart := procedure(Epoch: Integer)
		begin
			if InterruptReceived then
				_AddToLog('Interrupt requested. Will stop at end of epoch or step.');
		end;

	Callbacks.ShouldStop := function: Boolean
		begin
			Result := InterruptReceived;
		end;

	Callbacks.OnEpochEnd := procedure(Epoch: Integer; Loss: Double)
		begin
			_AddToLog(Format('Epoch %d completed. Loss: %.4f', [Epoch, Loss]));

			if InstructionConfig.SaveModelEveryEpoch then
			begin
				var SaveTime := FormatDateTime('mmdd_hhnn', Now);
				var SavePath := TPath.Combine(ModelPath, Format('model_instruct_ep%d_%s.safetensors', [Epoch, SaveTime]));
				_AddToLog('Saving epoch checkpoint to ' + SavePath);
				Model.SaveSafetensors(SavePath);
			end;
		end;

	Instructor.Callbacks := Callbacks;
	Instructor.FullLog := True;

	_AddToLog('Starting Instruction Tuning Loop...');
	Instructor.Train(BatchInputs, BatchTargets);

	if not InterruptReceived then
	begin
		_AddToLog('Instruction Tuning Completed Successfully!');
		// Use OutputSafetensors from config if specified, otherwise default filename
		var FinalPath := InstructionConfig.OutputSafetensors;
		if FinalPath = '' then
			FinalPath := TPath.Combine(ModelPath, 'model_instruct_final.safetensors');
		_AddToLog('Saving final tuned model to ' + FinalPath);
		Model.SaveSafetensors(FinalPath);
	end;

	Instructor.Free;
	InstructionData.Free;
end;

procedure ProcessCommandLine;
var
	i: Integer;
begin
	CurrentConfigFilename := 'instruction.json';
	DatasetFilename := '';

	i := 1;
	while i <= ParamCount do
	begin
		if ParamStr(i) = '-h' then
		begin
			DisplayHelp;
			Halt(0);
		end
		else if ParamStr(i) = '-c' then
		begin
			Inc(i);
			if i <= ParamCount then
				CurrentConfigFilename := ParamStr(i);
		end
		else if not ParamStr(i).StartsWith('-') then
		begin
			if DatasetFilename = '' then
				DatasetFilename := ParamStr(i);
		end;
		Inc(i);
	end;

	if (DatasetFilename = '') and (CurrentConfigFilename = '') then
	begin
		DisplayHelp;
		Writeln('Error: You must provide a dataset filename or a configuration file.');
		Halt(1);
	end;
end;

begin
	try
		Writeln('================================================================');
		Writeln(' Dolphin PascalGPT Instructor v1.0 - Instruction Tuning Tool');
		Writeln('================================================================');
		
		SetConsoleCtrlHandler(@ConsoleCtrlHandler, True);

		Logger := TStringList.Create;
		Stopwatch := TStopwatch.Create;
		
		ProcessCommandLine;

		if not LoadInstructConfiguration(CurrentConfigFilename, InstructionConfig) then
		begin
			Writeln('Error: Could not load configuration ' + CurrentConfigFilename);
			Halt(1);
		end;

		// If dataset was not on the command line, take it from config
		if DatasetFilename = '' then
			DatasetFilename := InstructionConfig.DatasetFile;

		if (DatasetFilename = '') or not FileExists(DatasetFilename) then
		begin
			Writeln('Error: Dataset file not found or not specified: ' + DatasetFilename);
			Halt(1);
		end;

		CheckForCuda;
		
		if LoadExistingModel then
		begin
			RunInstructionTuning;
			Model.Free;
			Embeddings.Free;
			Vocabulary.Free;
		end;

		Writeln('Finished.');
		Logger.Free;
	except
		on E: Exception do
			Writeln(E.ClassName, ': ', E.Message);
	end;
end.
