{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	PascalGPT Runner Demo – simple CLI prompter using Generation API

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(rows, cols). Source:	https://github.com/mikerabat/mrmath/wiki
	=============================================================================== }

program pascalgpt.runner;
{$DEFINE LLMTUNNING}
{$APPTYPE CONSOLE}
{$R *.res}

uses
	System.SysUtils,
	System.Classes,
	System.Generics.Collections,
	System.StrUtils,
	System.IOUtils,
	System.JSON,
	Matrix,
	pascalgpt.Types,
	pascalgpt.CUDA,
	pascalgpt.FP16Matrix,
	pascalgpt.Model,
	pascalgpt.Vocabulary,
	pascalgpt.Helper.Configuration,
	pascalgpt.Helpers,
	pascalgpt.IO.SafeTensors,
	pascalgpt.BPETokenizer,
	pascalgpt.Generation,
	pascalgpt.Storage;

type
	TRunnerContext = class
	private
		FModel: TPascalGPTModel;
		FVocab: TPascalGPTVocabulary;
		FFormat: (mdCache, mdSafeTensor);
		FConfig: TTransformerConfig;
		FEmbedConfig: TEmbeddingConfig;
		FGenerator: TPascalGPTGenerator; // generation helper
		FBPEProcessor: TBPEProcessor;
		function LoadConfigHF(const FileName: string): Boolean;
		function LoadConfigNative(const FileName: string): Boolean;
		procedure DetectAndLoadConfig(const ModelDir: string);
		procedure LoadVocabulary(const ModelDir: string);
	public
		constructor Create;
		destructor Destroy; override;
		procedure LoadModel(const Path: string);
		procedure GeneratePrompt(const Prompt: string; const Config: TGenerationConfig);
		procedure Infer(const Prompt: string; MaxTokens: Integer = 50);
	end;

function GetArgValue(const Key: string): string;
var
	I: Integer;
begin
	Result := '';
	for I := 1 to ParamCount - 1 do
		if SameText(ParamStr(I), Key) then
			Exit(ParamStr(I + 1));
end;

function HasArg(const Key: string): Boolean;
var
	I: Integer;
begin
	Result := False;
	for I := 1 to ParamCount do
		if SameText(ParamStr(I), Key) then
			Exit(True);
end;

function CheckForCuda: Boolean;
var
	CUDADeviceInfo: TCUDADeviceInfo;
const
	GIGABYTE = 1073741824;
begin
	Result := False;
	try
		TCUDAContext.Initialize;
		Result := TCUDAContext.IsCUDAAvailable;
		if Result then
		begin
			CUDADeviceInfo := TCUDAContext.GetDeviceInfo;
			WriteLn(Format('%s', [CUDADeviceInfo.DeviceName]));
			WriteLn(Format(' * CUDA Version: %d - CUDA Cores %d', [CUDADeviceInfo.DriverVersion div 1000,
				 CUDADeviceInfo.CUDACoresCount]));
			WriteLn(Format(' * VRAM Free/Total: %0.1f/%1.f GB', [CUDADeviceInfo.FreeMemory / GIGABYTE,
				 CUDADeviceInfo.TotalMemory / GIGABYTE]));
			WriteLn('');
		end
		else
			WriteLn('CUDA is not installed or not available.');
	except
		WriteLn('Error trying to initialize CUDA.');
	end;
end;

{ TRunnerContext }

constructor TRunnerContext.Create;
begin
	inherited;
	FModel := nil;
	FVocab := nil;
	FGenerator := nil;
	FBPEProcessor := nil;
end;

destructor TRunnerContext.Destroy;
begin
	FGenerator.Free;
	FModel.Free;
	FVocab.Free;
	FBPEProcessor.Free;
	inherited;
end;

function TRunnerContext.LoadConfigHF(const FileName: string): Boolean;
var
	JSON: TJSONObject;
	Content: string;
begin
	Result := False;
	try
		Content := TFile.ReadAllText(FileName);
		JSON := TJSONObject.ParseJSONValue(Content) as TJSONObject;
		if JSON = nil then
			Exit;
		try
			// Map HF config to PascalGPT config
			if not JSON.TryGetValue<Integer>('n_embd', FConfig.EmbedDim) then
				JSON.TryGetValue<Integer>('hidden_size', FConfig.EmbedDim);
			FConfig.HiddenDim := FConfig.EmbedDim * 4;
			JSON.TryGetValue<Integer>('n_inner', FConfig.HiddenDim);
			JSON.TryGetValue<Integer>('n_layer', FConfig.NumLayers);
			JSON.TryGetValue<Integer>('n_head', FConfig.NumHeads);
			JSON.TryGetValue<Integer>('n_positions', FConfig.MaxSeqLength);
			// Embedding config
			FEmbedConfig.EmbedDim := FConfig.EmbedDim;
			FEmbedConfig.MaxSeqLength := FConfig.MaxSeqLength;
			JSON.TryGetValue<Integer>('vocab_size', FEmbedConfig.VocabSize);
			Result := True;
			WriteLn('Loaded HF config: ', FileName);
		finally
			JSON.Free;
		end;
	except
		on E: Exception do
			WriteLn('Error loading HF config: ', E.Message);
	end;
end;

function TRunnerContext.LoadConfigNative(const FileName: string): Boolean;
var
	TrainingConfig: TTrainingConfig;
	MinFreq: Integer;
	FullLog: Boolean;
begin
	Result := False;
	try
		LoadConfigurations(FileName, '', FEmbedConfig, FConfig, TrainingConfig, MinFreq, FullLog);
		Result := True;
		WriteLn('Loaded native config: ', FileName);
	except
		on E: Exception do
			WriteLn('Error loading native config: ', E.Message);
	end;
end;

procedure TRunnerContext.DetectAndLoadConfig(const ModelDir: string);
var
	ConfigPath: string;
begin
	ConfigPath := TPath.Combine(ModelDir, 'config.json');
	if not FileExists(ConfigPath) then
		raise Exception.Create('config.json not found in ' + ModelDir);
	if not LoadConfigHF(ConfigPath) or (FConfig.NumLayers = 0) then
		if LoadConfigNative(ConfigPath) then
			raise Exception.Create('Failed to parse config.json');
	if FEmbedConfig.VocabSize = 0 then
		FEmbedConfig.VocabSize := 10000;
		
	// Initialize all missing config fields with defaults for inference
	// These are required for validation but not present in HF configs
	FEmbedConfig.InitScale := 0.02; // Xavier init scale (not used in inference but required for validation)
	FEmbedConfig.ActivationType := actGELU;
	FEmbedConfig.BroadcastAxis := baRow;
	FEmbedConfig.UseAbsolutePositionalEncoding := true; // Default to absolute encoding
	
	// Initialize transformer config defaults
	FConfig.DropoutRate := 0.0; // No dropout for inference
	FConfig.FFActivation := actGELU; // Default activation
	FConfig.FFDropoutRate := 0.0;
	FConfig.FFInitScale := 0.02;
	FConfig.UsePreNorm := true; // Modern transformer architecture
	FConfig.UseCausalMask := true; // Autoregressive generation
	FConfig.Temperature := 1.0;
	FConfig.UseRoPE := false; // Default to no rotary embeddings
	FConfig.UseAbsolutePositionalEncoding := true;
	FConfig.UseBias := true; // Default to using bias in linear layers
	
	// CUDA  is a hardware dependent, disable it by force false
  TCUDAContext.Initialize;
	FConfig.IsCUDAAvailable := TCUDAContext.IsCUDAAvailable;
end;

procedure TRunnerContext.LoadVocabulary(const ModelDir: string);
var
	CachePath, BPEPath: string;
begin
	CachePath := TPath.Combine(ModelDir, TOKENIZATION_DB);
	if FileExists(CachePath) then
	begin
		WriteLn('Loading vocabulary from cache: ', CachePath);
		
		// Initialize database connection before model creation
		TPascalGPTStorage.TryCreateEmbeddingCache(FEmbedConfig);
		
		// Load from SQLite cache via Storage
		FEmbedConfig.LoadFromCache := True;
		FEmbedConfig.LoadDictionary := True; // Load token dictionary from embeddings table
		FVocab := nil; // Model will create it from cache
		Exit;
	end;

(*
	// Priority 1: Native PascalGPT cache (.pgpt files)
	CachePath := TPath.Combine(ModelDir, TOKENIZATION_DB);
	if FileExists(CachePath) then
	begin
		WriteLn('Loading vocabulary from cache: ', CachePath);
		// Load from SQLite cache via Storage
		FEmbedConfig.LoadFromCache := True;
		FVocab := nil; // Model will create it from cache
		Exit;
	end;

	// Also check for old .cached extension
	CachePath := TPath.Combine(ModelDir, TOKENIZATION_DB);
	if FileExists(CachePath) then
	begin
		WriteLn('Loading vocabulary from cache: ', CachePath);
		FEmbedConfig.LoadFromCache := True;
		FVocab := nil;
		Exit;
	end;

	// Priority 2: Text-based vocab files
	FVocab := TPascalGPTVocabulary.Create;
	FEmbedConfig.LoadFromCache := False;

	BPEPath := TPath.Combine(ModelDir, 'vocab.json');
	if FileExists(BPEPath) then
	begin
		WriteLn('Loading vocabulary from: ', BPEPath);
		FVocab.LoadBPEModel(BPEPath);
		Exit;
	end;

	BPEPath := TPath.Combine(ModelDir, 'tokenizer.model');
	if FileExists(BPEPath) then
	begin
		WriteLn('Loading vocabulary from: ', BPEPath);
		FVocab.LoadBPEModel(BPEPath);
		Exit;
	end;

	// HuggingFace Convention
	BPEPath := TPath.Combine(ModelDir, 'vocab.json');
	if FileExists(BPEPath) then
	begin
		var MergesPath := TPath.Combine(ModelDir, 'merges.txt');
		if FileExists(MergesPath) then
		begin
			WriteLn('Found vocab.json and merges.txt (HuggingFace format).');
			WriteLn('Native loading not yet implemented. Use .pgpt cache from trainer.');
		end
		else
			WriteLn('Found vocab.json but missing merges.txt.');
	end;
*)
	WriteLn('WARNING: No vocabulary files found. Vocabulary may be empty.');
end;

procedure TRunnerContext.LoadModel(const Path: string);
var
	Ext, BasePath, SafeTensorFile: string;
begin
	Ext := ExtractFileExt(Path).ToLower;

	// Determine BasePath and SafeTensorFile
	if Ext = '.safetensors' then
	begin
		SafeTensorFile := Path;
		BasePath := ExtractFilePath(Path);
	end
	else if DirectoryExists(Path) then
	begin
		BasePath := Path;
		SafeTensorFile := TPath.Combine(Path, 'model.safetensors');
	end
	else
	begin
		// Assume Path is a base name without extension
		BasePath := ExtractFilePath(Path);
		if BasePath = '' then
			BasePath := '.';
		SafeTensorFile := Path + '.safetensors';
		if not FileExists(SafeTensorFile) then
			SafeTensorFile := TPath.Combine(BasePath, 'model.safetensors');
	end;

	// Validate: Safetensors is REQUIRED for inference
	if not FileExists(SafeTensorFile) then
		raise Exception.CreateFmt('Safetensors file not found: %s. Cannot run inference without weights.', [SafeTensorFile]);

	if BasePath = '' then
		BasePath := ExtractFilePath(SafeTensorFile);
	if BasePath = '' then
		BasePath := '.';

	// Load configuration
	DetectAndLoadConfig(BasePath);

	// Load vocabulary (sets FVocab and FEmbedConfig.LoadFromCache)
	LoadVocabulary(BasePath);

	// Initialize model structure
	WriteLn('Initializing Model...');
	FModel := TPascalGPTModel.Create(FConfig, FEmbedConfig, FVocab);

	// If vocabulary was loaded from cache, retrieve it from model
	if FVocab = nil then
		FVocab := FModel.Vocabulary;

	// Load trained weights from Safetensors
	WriteLn('Loading Weights from Safetensors...');
	FModel.LoadSafetensors(SafeTensorFile);

	// Create BPE Processor
	if Assigned(FVocab) and Assigned(FVocab.Frequencies) then
		FBPEProcessor := TBPEProcessor.Create(FVocab.Frequencies)
	else
		raise Exception.Create('Vocabulary or frequencies not available. Cannot create BPE processor.');

	// Create generation helper
	FGenerator := TPascalGPTGenerator.Create(FModel, FBPEProcessor);

	WriteLn('Model loaded successfully.');
	FModel.ShowStatistics;
end;

procedure TRunnerContext.GeneratePrompt(const Prompt: string; const Config: TGenerationConfig);
var
	OnToken: TProc<string>;
begin
	if FGenerator = nil then
		raise Exception.Create('Generator not initialized');
	OnToken := procedure(TokenStr: string)
		begin
			Write(TokenStr);
		end;
	FGenerator.GenerateStream(Prompt, Config, OnToken);
	WriteLn;
end;

procedure TRunnerContext.Infer(const Prompt: string; MaxTokens: Integer);
var
	Cfg: TGenerationConfig;
begin
	Cfg := TGenerationConfig.Default;
	Cfg.MaxTokens := MaxTokens;
	GeneratePrompt(Prompt, Cfg);
end;

procedure PrintHelp;
begin
	WriteLn('PascalGPT Runner - CLI Text Generation');
	WriteLn('Usage: pascalgpt.runner --model <path> [options]');
	WriteLn('       pascalgpt.runner infer --model <path> --prompt "Text" [options]');
	WriteLn('');
	WriteLn('Modes:');
	WriteLn('  (default)   Interactive REPL - type prompts, get responses');
	WriteLn('  infer       One-shot generation with --prompt');
	WriteLn('');
	WriteLn('Options:');
	WriteLn('  --model <path>     Path to model folder or .safetensors file (required)');
	WriteLn('  --prompt "Text"    Prompt text (for infer mode)');
	WriteLn('  --topk N           Top-K sampling (default: 50)');
	WriteLn('  --topp P           Top-P (nucleus) sampling (default: 0.9)');
	WriteLn('  --temp T           Temperature (default: 0.8)');
	WriteLn('  --max-tokens N     Max tokens to generate (default: 100)');
end;

function ParseGenerationConfig: TGenerationConfig;
var
	Val: string;
begin
	Result := TGenerationConfig.Default;

	Val := GetArgValue('--topk');
	if Val <> '' then
		Result.TopK := StrToIntDef(Val, Result.TopK);

	Val := GetArgValue('--topp');
	if Val <> '' then
		Result.TopP := StrToFloatDef(Val, Result.TopP);

	Val := GetArgValue('--temp');
	if Val <> '' then
		Result.Temperature := StrToFloatDef(Val, Result.Temperature);

	Val := GetArgValue('--max-tokens');
	if Val <> '' then
		Result.MaxTokens := StrToIntDef(Val, Result.MaxTokens);
end;

var
	runner: TRunnerContext;
	Cmd, ModelPath, Prompt: string;
	Cfg: TGenerationConfig;
	IsInferMode: Boolean;

begin
	// Check for --model anywhere in params
	ModelPath := GetArgValue('--model');

	if (ParamCount < 1) or (ModelPath = '') then
	begin
		PrintHelp;
		Exit;
	end;

	// Determine mode: 'infer' command or default interactive
	Cmd := ParamStr(1).ToLower;
	IsInferMode := (Cmd = 'infer');

	// Parse generation config from CLI
	Cfg := ParseGenerationConfig;

	runner := TRunnerContext.Create;
	try
		runner.LoadModel(ModelPath);

		if IsInferMode then
		begin
			// One-shot inference mode
			Prompt := GetArgValue('--prompt');
			if Prompt = '' then
				Prompt := 'Hello world';
			runner.GeneratePrompt(Prompt, Cfg);
		end
		else
		begin
			// Interactive REPL mode (default)
			WriteLn('Interactive mode. Type "exit" or "quit" to leave.');
			while True do
			begin
				Write('> ');
				Readln(Prompt);
				if Trim(Prompt) = '' then
					Continue;
				if SameText(Prompt, 'exit') or SameText(Prompt, 'quit') then
					Break;
				runner.GeneratePrompt(Prompt, Cfg);
			end;
		end;
	except
		on E: Exception do
			WriteLn('Error: ', E.Message);
	end;
	runner.Free;

end.
