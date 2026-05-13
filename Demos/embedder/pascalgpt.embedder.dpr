{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	
	PascalGPT Embedder
	Dedicated CLI tool for extracting Sentence Embeddings for RAG Knowledge Bases.

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	*** Warning ***
	*** This code should be compiled for 64bit ***
	=============================================================================== }
program pascalgpt.embedder;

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
	pascalgpt.SentenceEmbeddings;

type
	TEmbedderConfig = record
		ModelSafetensors: string;
		VocabularyFile: string;
		DatasetFile: string;
		OutputVectors: string;
		ChunkSize: Integer;
		ChunkStride: Integer;
		UseGPU: Boolean;
		Transformer: TTransformerConfig;
		SentenceEmbedding: TSentenceEmbeddingConfig;
	end;

var
	Vocabulary: TPascalGPTVocabulary;
	Embeddings: TPascalGPTEmbeddings;
	Model: TPascalGPTModel;
	SentenceEmbedder: TPascalGPTSentenceEmbeddings;
	EmbedderConfig: TEmbedderConfig;
	Stopwatch: TStopwatch;
	CudaAvailable: Boolean;

	Logger: TStringList;
	CurrentConfigFilename: string;
	InterruptReceived: Boolean = False;

procedure DisplayHelp;
begin
	Writeln('Dolphin 🐬 PascalGPT Embedder - Extractor Tool');
	Writeln('  pascalgpt.embedder.exe -c <embedder.json>');
	Writeln('');
	Writeln('Options:');
	Writeln('  -c <file>       Load configuration from JSON file (default: embedder.json)');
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
			Writeln('*** Interrupt received (Ctrl+C) - Stopping embedding generation...');
			Writeln('*** Please wait for the current batch to finish...');
		end;
		Result := True;
	end;
end;
{$ENDIF}

function LoadEmbedderConfiguration(const ConfigFile: string; out Config: TEmbedderConfig): boolean;
var
	JSONText: string;
	JSONRoot, GenObj, TransObj, SentEmbedObj: TJSONObject;
begin
	Result := False;
	if not FileExists(ConfigFile) then Exit;

	try
		JSONText := TFile.ReadAllText(ConfigFile);
		JSONRoot := TJSONObject.ParseJSONValue(JSONText) as TJSONObject;
		if JSONRoot = nil then Exit;

		try
			// Defaults
			Config.ModelSafetensors := '';
			Config.VocabularyFile := '';
			Config.DatasetFile := '';
			Config.OutputVectors := 'embeddings.csv';
			Config.ChunkSize := 512;
			Config.ChunkStride := 384;
			Config.UseGPU := True;
			Config.Transformer := TTransformerConfig.Default;
			Config.SentenceEmbedding := TSentenceEmbeddingConfig.Default;

			GenObj := JSONRoot.GetValue<TJSONObject>('General');
			if GenObj <> nil then
			begin
				Config.ModelSafetensors := GenObj.GetValue<string>('ModelSafetensors', Config.ModelSafetensors);
				Config.VocabularyFile := GenObj.GetValue<string>('VocabularyFile', Config.VocabularyFile);
				Config.DatasetFile := GenObj.GetValue<string>('DatasetFile', Config.DatasetFile);
				Config.OutputVectors := GenObj.GetValue<string>('OutputVectors', Config.OutputVectors);
				Config.ChunkSize := GenObj.GetValue<Integer>('ChunkSize', Config.ChunkSize);
				Config.ChunkStride := GenObj.GetValue<Integer>('ChunkStride', Config.ChunkStride);
				Config.UseGPU := GenObj.GetValue<Boolean>('UseGPU', Config.UseGPU);
			end;

			TransObj := JSONRoot.GetValue<TJSONObject>('Transformer');
			if TransObj <> nil then
			begin
				Config.Transformer.MaxSeqLength := TransObj.GetValue<Integer>('MaxSeqLength', Config.Transformer.MaxSeqLength);
				Config.Transformer.UseRoPE := TransObj.GetValue<boolean>('UseRoPE', Config.Transformer.UseRoPE);
				Config.Transformer.UseAbsolutePositionalEncoding := TransObj.GetValue<boolean>('UseAbsolutePositionalEncoding', Config.Transformer.UseAbsolutePositionalEncoding);
			end;

			SentEmbedObj := JSONRoot.GetValue<TJSONObject>('SentenceEmbedding');
			if SentEmbedObj <> nil then
			begin
				var PoolingStr := SentEmbedObj.GetValue<string>('Pooling', 'mean');
				if SameText(PoolingStr, 'mean') then
					Config.SentenceEmbedding.Pooling := psMean
				else if SameText(PoolingStr, 'lasttoken') then
					Config.SentenceEmbedding.Pooling := psLastToken
				else if SameText(PoolingStr, 'cls') then
					Config.SentenceEmbedding.Pooling := psclsToken;

				Config.SentenceEmbedding.Normalize := SentEmbedObj.GetValue<boolean>('Normalize', Config.SentenceEmbedding.Normalize);
				Config.SentenceEmbedding.Temperature := SentEmbedObj.GetValue<Double>('Temperature', Config.SentenceEmbedding.Temperature);
				Config.SentenceEmbedding.SymmetricLoss := SentEmbedObj.GetValue<boolean>('SymmetricLoss', Config.SentenceEmbedding.SymmetricLoss);
			end;

			Result := True;
		finally
			JSONRoot.Free;
		end;
	except
		on E: Exception do
		begin
			Writeln('Error loading JSON configuration: ' + E.Message);
			Result := False;
		end;
	end;
end;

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
			_AddToLog(Format(' * GPU Compute mode active'));
		end
		else
			_AddToLog('CUDA is not installed or not available. Using CPU.');
	except
		_AddToLog('Error trying to initialize CUDA.');
	end;
end;

function LoadExistingModel: Boolean;
var
	EmbedCfg: TEmbeddingConfig;
	TransCfg: TTransformerConfig;
begin
	Result := False;
	if not FileExists(EmbedderConfig.ModelSafetensors) then
	begin
		Writeln(Format('Error: Base model not found at %s.', [EmbedderConfig.ModelSafetensors]));
		Exit;
	end;
	if not FileExists(EmbedderConfig.VocabularyFile) then
	begin
		Writeln(Format('Error: Vocabulary not found at %s.', [EmbedderConfig.VocabularyFile]));
		Exit;
	end;

	_AddToLog('Loading Vocabulary: ' + EmbedderConfig.VocabularyFile);
	Vocabulary := TPascalGPTVocabulary.Create;
	Vocabulary.LoadFromJSON(EmbedderConfig.VocabularyFile);
	_AddToLog(Format('Loaded %d tokens in vocabulary.', [Vocabulary.Size]));

	// Read architecture from safetensors HF-style config if available
	var ConfigPath := ExtractFilePath(EmbedderConfig.ModelSafetensors) + 'config.json';
	
	// Create temporary InstructionConfig to reuse ParseSafetensorsConfig
	var TempConfig: TInstructionConfig;
	TempConfig.EmbedDim := 128;
	TempConfig.HiddenDim := 512;
	TempConfig.NumLayers := 4;
	TempConfig.NumHeads := 4;
	TempConfig.MaxSeqLength := EmbedderConfig.Transformer.MaxSeqLength;
	
	if FileExists(ConfigPath) then
	begin
		// Since ParseSafetensorsConfig is not public in configuration.pas, we parse manually here
		var JText := TFile.ReadAllText(ConfigPath);
		var JRoot := TJSONObject.ParseJSONValue(JText) as TJSONObject;
		if Assigned(JRoot) then
		begin
			TempConfig.EmbedDim    := JRoot.GetValue<Integer>('n_embd', TempConfig.EmbedDim);
			TempConfig.HiddenDim   := JRoot.GetValue<Integer>('n_inner', TempConfig.HiddenDim);
			TempConfig.NumLayers   := JRoot.GetValue<Integer>('n_layer', TempConfig.NumLayers);
			TempConfig.NumHeads    := JRoot.GetValue<Integer>('n_head', TempConfig.NumHeads);
			// MaxSeqLength is already taken from embedder.json
			JRoot.Free;
		end;
	end
	else
		Writeln('Warning: config.json not found next to safetensors. Using default architecture.');

	EmbedCfg := TEmbeddingConfig.Default;
	EmbedCfg.LoadFromCache := False;
	EmbedCfg.EmbedDim := TempConfig.EmbedDim;
	EmbedCfg.VocabSize := Vocabulary.Size;
	EmbedCfg.MaxSeqLength := EmbedderConfig.Transformer.MaxSeqLength;
	EmbedCfg.Logger := Logger;

	TransCfg := TTransformerConfig.Default;
	TransCfg.EmbedDim    := TempConfig.EmbedDim;
	TransCfg.MaxSeqLength := EmbedderConfig.Transformer.MaxSeqLength;
	TransCfg.NumHeads    := TempConfig.NumHeads;
	TransCfg.NumLayers   := TempConfig.NumLayers;
	TransCfg.HiddenDim   := TempConfig.HiddenDim;
	TransCfg.UseRoPE     := EmbedderConfig.Transformer.UseRoPE;
	TransCfg.UseAbsolutePositionalEncoding := EmbedderConfig.Transformer.UseAbsolutePositionalEncoding;
	TransCfg.Logger      := Logger;

	_AddToLog('Creating Embeddings and Model structure...');
	Embeddings := TPascalGPTEmbeddings.Create(EmbedCfg, Vocabulary);
	Model := TPascalGPTModel.Create(TransCfg, EmbedCfg, Vocabulary, Embeddings);
	Model.SetUseGPU(CudaAvailable and EmbedderConfig.UseGPU);

	_AddToLog('Loading weights from SafeTensors...');
	try
		Model.LoadSafetensors(EmbedderConfig.ModelSafetensors);
	except
		on E: Exception do
		begin
			Writeln('Error: Failed to load model weights: ' + E.Message);
			Exit;
		end;
	end;

	SentenceEmbedder := TPascalGPTSentenceEmbeddings.Create(EmbedderConfig.SentenceEmbedding, Logger);

	Result := True;
end;

// Simple implementation for sliding window chunking over raw tokens
function TokenizeAndChunkText(const Text: string; Vocab: TPascalGPTVocabulary; ChunkSize, ChunkStride: Integer): TArray<TArray<Integer>>;
var
	AllTokens: TArray<Integer>;
	i, TokensLen, NumChunks, StartIdx, Len: Integer;
begin
	AllTokens := Vocab.Tokenize(Text);
	TokensLen := Length(AllTokens);
	
	if TokensLen = 0 then
	begin
		SetLength(Result, 0);
		Exit;
	end;
	
	if ChunkStride <= 0 then ChunkStride := ChunkSize;
	
	NumChunks := Ceil((TokensLen - ChunkSize) / ChunkStride) + 1;
	if NumChunks < 1 then NumChunks := 1;
	
	SetLength(Result, NumChunks);
	
	for i := 0 to NumChunks - 1 do
	begin
		StartIdx := i * ChunkStride;
		Len := Min(ChunkSize, TokensLen - StartIdx);
		SetLength(Result[i], Len);
		Move(AllTokens[StartIdx], Result[i][0], Len * SizeOf(Integer));
	end;
end;

function FloatArrayToStr(const Matrix: TDoubleMatrix; ColumnIdx: Integer): string;
var
	SB: TStringBuilder;
	i: Integer;
begin
	SB := TStringBuilder.Create;
	try
		for i := 0 to Matrix.Width - 1 do
		begin
			if i > 0 then SB.Append(',');
			// FloatToStr uses regional settings, converting dot so it parses properly is important
			SB.Append(FormatFloat('0.00000000', Matrix[i, ColumnIdx]));
		end;
		Result := SB.ToString;
	finally
		SB.Free;
	end;
end;

procedure RunEmbeddingGeneration;
var
	Ext: string;
	Lines: TStringList;
	i, ChunkIdx: Integer;
	Chunks: TArray<TArray<Integer>>;
	OutputBatch: TArray<TArray<Integer>>;
	VectorOut: TStringList;
	HiddenStates, PooledVectors: TDoubleMatrix;
	OriginalText, ChunkText: string;
begin
	_AddToLog('Reading Knowledge Base: ' + EmbedderConfig.DatasetFile);
	Ext := LowerCase(ExtractFileExt(EmbedderConfig.DatasetFile));
	
	Lines := TStringList.Create;
	VectorOut := TStringList.Create;
	try
		Lines.LoadFromFile(EmbedderConfig.DatasetFile, TEncoding.UTF8);
		
		VectorOut.Add('chunk_id,text,embedding');
		
		_AddToLog(Format('Processing %d entries...', [Lines.Count]));
		
		// For simplicity we process 1 sequence at a time (batch size 1)
		// True batched inference could speed this up
		SetLength(OutputBatch, 1);
		
		for i := 0 to Lines.Count - 1 do
		begin
			if InterruptReceived then Break;
			
			OriginalText := Lines[i].Trim;
			if OriginalText = '' then Continue;
			
			// If CSV/JSONL, we assume 1 line = 1 document, no chunking
			if (Ext = '.csv') or (Ext = '.jsonl') then
			begin
				SetLength(Chunks, 1);
				Chunks[0] := Vocabulary.Tokenize(OriginalText);
				// Truncate to MaxSeqLength if necessary
				if Length(Chunks[0]) > EmbedderConfig.Transformer.MaxSeqLength then
					SetLength(Chunks[0], EmbedderConfig.Transformer.MaxSeqLength);
			end
			else
			begin
				// Unstructured Text (.txt)
				Chunks := TokenizeAndChunkText(OriginalText, Vocabulary, EmbedderConfig.ChunkSize, EmbedderConfig.ChunkStride);
			end;
			
			for ChunkIdx := 0 to High(Chunks) do
			begin
				if Length(Chunks[ChunkIdx]) = 0 then Continue;
				
				OutputBatch[0] := Chunks[ChunkIdx];
				ChunkText := Vocabulary.Detokenize(Chunks[ChunkIdx]);
				ChunkText := StringReplace(ChunkText, '"', '""', [rfReplaceAll]);
				
				if CudaAvailable and EmbedderConfig.UseGPU then
					HiddenStates := Model.ForwardBatchForEmbeddingsGPU(OutputBatch)
				else
					HiddenStates := Model.ForwardBatchForEmbeddings(OutputBatch);
					
				try
					// Pool the sequence of vectors into a single vector
					PooledVectors := SentenceEmbedder.PoolSequence(HiddenStates, OutputBatch[0]);
					try
						// Save to CSV format: ID, "Text chunk", Vector1,Vector2...
						VectorOut.Add(Format('%d_%d,"%s",[%s]', [i, ChunkIdx, ChunkText, FloatArrayToStr(PooledVectors, 0)]));
					finally
						PooledVectors.Free;
					end;
				finally
					HiddenStates.Free;
				end;
				
				Model.TempClearAllCaches;
			end;
			
			if (i > 0) and (i mod 10 = 0) then
				Writeln(Format('Processed %d/%d lines...', [i, Lines.Count]));
		end;
		
		_AddToLog('Writing output vectors to: ' + EmbedderConfig.OutputVectors);
		VectorOut.SaveToFile(EmbedderConfig.OutputVectors, TEncoding.UTF8);
		
	finally
		Lines.Free;
		VectorOut.Free;
	end;
	
	_AddToLog('Embeddings extraction completed.');
end;

procedure ProcessCommandLine;
var
	i: Integer;
begin
	CurrentConfigFilename := 'embedder.json';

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
		end;
		Inc(i);
	end;
end;

begin
	try
		Writeln('================================================================');
		Writeln(' Dolphin PascalGPT Embedder v1.0 - Knowledge Base Inference Tool');
		Writeln('================================================================');
		
		SetConsoleCtrlHandler(@ConsoleCtrlHandler, True);

		Logger := TStringList.Create;
		Stopwatch := TStopwatch.Create;
		
		ProcessCommandLine;

		if not LoadEmbedderConfiguration(CurrentConfigFilename, EmbedderConfig) then
		begin
			Writeln('Error: Could not load configuration ' + CurrentConfigFilename);
			Halt(1);
		end;

		if (EmbedderConfig.DatasetFile = '') or not FileExists(EmbedderConfig.DatasetFile) then
		begin
			Writeln('Error: KB Dataset file not found or not specified: ' + EmbedderConfig.DatasetFile);
			Halt(1);
		end;

		CheckForCuda;
		
		if LoadExistingModel then
		begin
			RunEmbeddingGeneration;
			SentenceEmbedder.Free;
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
