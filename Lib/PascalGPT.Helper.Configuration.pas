{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	# PascalGPT.Helpers v0.07.11  API: 2025-07-11

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(rows, cols). Source:	https://github.com/mikerabat/mrmath/wiki
	=============================================================================== }
unit PascalGPT.Helper.Configuration;

interface

uses
	System.SysUtils,
	System.Classes,
	System.StrUtils,
	System.JSON,
	System.IOUtils,
	PascalGPT.Types,
	PascalGPT.Attention.Training,
	PascalGPT.FeedForward,
	PascalGPT.Training,
	PascalGPT.TransformerBlock;

function ActivationTypeToString(const Act: TActivationType): string;
function StringToActivationType(const S: string): TActivationType;
function BroadcastAxisToString(const Axis: TBroadcastAxis): string;
function StringToBroadcastAxis(const S: string): TBroadcastAxis;
function TrainingObjectiveToString(const Obj: TTrainingObjective): string;
function StringToTrainingObjective(const S: string): TTrainingObjective;
procedure LoadTrainingConfigFromJSON(const FileName: string; out TrainingConfig: TTrainingConfig);
procedure LoadConfigurations(const ConfigFile: string; const TrainConfigFile: string;
	 var EmbeddingConfig: TEmbeddingConfig; var TransformerConfig: TTransformerConfig;
	 var TrainingConfig: TTrainingConfig; out VocabMinFrequency: Integer; out FullLogLevel: boolean);
procedure SaveConfigJSONSaveTensors(const SafeTensorsFileName: string; const EmbeddingConfig: TEmbeddingConfig;
	 const TransformerConfig: TTransformerConfig);
function LoadInstructConfiguration(const ConfigFile: string; out InstructionConfig: TInstructionConfig): boolean;

implementation

function BuildDefaultEpochSettings(const TrainingConfig: TTrainingConfig): TEpochSettings; forward;
function ParseEpochSetting(const EpochObj: TJSONObject; const DefaultSettings: TEpochSettings): TEpochSettings; forward;
function HFStringToActivationType(const S: string): TActivationType; forward;
procedure ParseSafetensorsConfig(const ConfigFile: string; var InstructionConfig: TInstructionConfig); forward;

// Helper functions for enum conversions
function StringToActivationType(const S: string): TActivationType;
begin
	if SameText(S, 'actGELU') then
		Result := actGELU
	else if SameText(S, 'actReLU') then
		Result := actReLU
	else if SameText(S, 'actSwish') then
		Result := actSwish
	else if SameText(S, 'actLeakyReLU') then
		Result := actLeakyReLU
	else if SameText(S, 'actELU') then
		Result := actELU
	else if SameText(S, 'actSELU') then
		Result := actSELU
	else
		raise Exception.Create('Invalid activation type: ' + S);
end;

function ActivationTypeToString(const Act: TActivationType): string;
begin
	case Act of
		actGELU:
			Result := 'actGELU';
		actReLU:
			Result := 'actReLU';
		actSwish:
			Result := 'actSwish';
		actLeakyReLU:
			Result := 'actLeakyReLU';
		actELU:
			Result := 'actELU';
		actSELU:
			Result := 'actSELU';
	else
		Result := 'Unknown';
	end;
end;

function StringToBroadcastAxis(const S: string): TBroadcastAxis;
begin
	if SameText(S, 'baRow') then
		Result := baRow
	else if SameText(S, 'baColumn') then
		Result := baColumn
	else
		raise Exception.Create('Invalid broadcast axis: ' + S);
end;

function BroadcastAxisToString(const Axis: TBroadcastAxis): string;
begin
	case Axis of
		baRow:
			Result := 'baRow';
		baColumn:
			Result := 'baColumn';
	else
		Result := 'Unknown';
	end;
end;

function TrainingObjectiveToString(const Obj: TTrainingObjective): string;
begin
	case Obj of
		toFullModel:
			Result := 'FullModel';
		toTokenizerOnly:
			Result := 'TokenizerOnly';
		toEmbeddingsOnly:
			Result := 'EmbeddingsOnly';
		toFineTune:
			Result := 'FineTune';
		toSentenceEmbeddings:
			Result := 'SentenceEmbeddings';
	else
		Result := 'FullModel'; // Default
	end;
end;

function StringToTrainingObjective(const S: string): TTrainingObjective;
begin
	if SameText(S, 'FullModel') then
		Result := toFullModel
	else if SameText(S, 'TokenizerOnly') then
		Result := toTokenizerOnly
	else if SameText(S, 'EmbeddingsOnly') then
		Result := toEmbeddingsOnly
	else if SameText(S, 'PretrainOnly') then
		Result := toFullModel // S10: removed, it was the same as FullModel; old configs keep working
	else if SameText(S, 'FineTune') then
		Result := toFineTune
	else if SameText(S, 'SentenceEmbeddings') then
		Result := toSentenceEmbeddings
	else
		Result := toFullModel; // Default to FullModel if not specified
end;

// Load training config from JSON (including epoch settings)
procedure LoadTrainingConfigFromJSON(const FileName: string; out TrainingConfig: TTrainingConfig);
var
	JSONText: string;
	JSONRoot: TJSONObject;
	TrainObj: TJSONObject;
	EpochSettingsArray: TJSONArray;
	EpochObj: TJSONObject;
	DefaultEpochSettings: TEpochSettings;
	i: Integer;
begin
	if not FileExists(FileName) then
	begin
		// No training config file found: apply compiled-in defaults and return.
		// Do NOT write anything to disk here -- the caller decides if/when to save.
		TrainingConfig := TTrainingConfig.Default;
		SetLength(TrainingConfig.EpochSettings, 0);
		Exit;
	end;
	JSONText := TFile.ReadAllText(FileName);
	JSONRoot := TJSONObject.ParseJSONValue(JSONText) as TJSONObject;
	try
		TrainObj := JSONRoot.GetValue<TJSONObject>('Training');
		TrainingConfig.Epochs := TrainObj.GetValue<Integer>('Epochs', 1);
		TrainingConfig.BatchSize := TrainObj.GetValue<Integer>('BatchSize', 8);
		TrainingConfig.LearningRate := TrainObj.GetValue<Double>('LearningRate', 1E-3);
		TrainingConfig.WeightDecay := TrainObj.GetValue<Double>('WeightDecay', 0.0);
		TrainingConfig.GradientClipNorm := TrainObj.GetValue<Double>('GradientClipNorm', 1.0);
		TrainingConfig.SaveEveryNSteps := TrainObj.GetValue<Integer>('SaveEveryNSteps', 0); // S9: 0 = auto
		TrainingConfig.LogEveryNSteps := TrainObj.GetValue<Integer>('LogEveryNSteps', 10);
		TrainingConfig.ValidationSplit := TrainObj.GetValue<Double>('ValidationSplit', 0.1);
		TrainingConfig.UseGPUTraining := TrainObj.GetValue<boolean>('UseGPUTraining', False);
		TrainingConfig.UseGPULoss := TrainObj.GetValue<boolean>('UseGPULoss', False);
		TrainingConfig.UseTrueBatch := TrainObj.GetValue<boolean>('UseTrueBatch', False);
		TrainingConfig.MicroBatchSize := TrainObj.GetValue<Integer>('MicroBatchSize', 1);
		TrainingConfig.MicroBatchMaxTokens := TrainObj.GetValue<Integer>('MicroBatchMaxTokens', 0);
		TrainingConfig.IsolateBatchAttention := TrainObj.GetValue<boolean>('IsolateBatchAttention', False);
		TrainingConfig.CacheClearEveryNSteps := TrainObj.GetValue<Integer>('CacheClearEveryNSteps', 0);
		// Early Stopping section
		var
		EarlyStopObj := TrainObj.GetValue<TJSONObject>('EarlyStopping', nil);
		if EarlyStopObj <> nil then
		begin
			TrainingConfig.EarlyStopping.Enabled := EarlyStopObj.GetValue<boolean>('Enabled', False);
			TrainingConfig.EarlyStopping.Monitor := EarlyStopObj.GetValue<string>('Monitor', 'val_loss');
			TrainingConfig.EarlyStopping.Mode := EarlyStopObj.GetValue<string>('Mode', 'min');
			TrainingConfig.EarlyStopping.MinDelta := EarlyStopObj.GetValue<Double>('MinDelta', 0.01);
			TrainingConfig.EarlyStopping.Patience := EarlyStopObj.GetValue<Integer>('Patience', 2);
			TrainingConfig.EarlyStopping.MinEpochs := EarlyStopObj.GetValue<Integer>('MinEpochs', 2);
			TrainingConfig.EarlyStopping.RestoreBestWeights := EarlyStopObj.GetValue<boolean>('RestoreBestWeights', True);
		end
		else
		begin
			// Set defaults if not present
			TrainingConfig.EarlyStopping.Enabled := False;
			TrainingConfig.EarlyStopping.Monitor := 'val_loss';
			TrainingConfig.EarlyStopping.Mode := 'min';
			TrainingConfig.EarlyStopping.MinDelta := 0.01;
			TrainingConfig.EarlyStopping.Patience := 2;
			TrainingConfig.EarlyStopping.MinEpochs := 2;
			TrainingConfig.EarlyStopping.RestoreBestWeights := True;
		end;

		// Epoch settings section - NEW
		EpochSettingsArray := TrainObj.GetValue<TJSONArray>('EpochSettings', nil);
		if EpochSettingsArray <> nil then
		begin
			DefaultEpochSettings := BuildDefaultEpochSettings(TrainingConfig);
			SetLength(TrainingConfig.EpochSettings, EpochSettingsArray.Count);
			for i := 0 to EpochSettingsArray.Count - 1 do
			begin
				EpochObj := EpochSettingsArray.Items[i] as TJSONObject;
				TrainingConfig.EpochSettings[i] := ParseEpochSetting(EpochObj, DefaultEpochSettings);
				// Add other epoch-specific parameters as needed
			end;
		end
		else
		begin
			// No epoch settings found, initialize empty array
			SetLength(TrainingConfig.EpochSettings, 0);
		end;
	finally
		JSONRoot.Free;
	end;
end;

function RemoveJsonComments(const AJson: string): string;
var
	i, Len: Integer;
	InString: boolean;
	C, NextC: Char;
	SB: TStringBuilder;
begin
	SB := TStringBuilder.Create(AJson.Length);
	try
		Len := AJson.Length;
		InString := False;
		i := 1;
		while i <= Len do
		begin
			C := AJson[i];

			// Verifica o próximo caractere (para lookahead)
			if i < Len then
				NextC := AJson[i + 1]
			else
				NextC := #0;

			// Lógica para detectar se estamos dentro de uma string (entre aspas)
			// Ignora aspas escapadas (\")
			if (C = '"') and ((i = 1) or (AJson[i - 1] <> '\')) then
				InString := not InString;

			if not InString then
			begin
				// Detecta comentário de linha: //
				if (C = '/') and (NextC = '/') then
				begin
					// Pula até o fim da linha
					Inc(i, 2);
					while (i <= Len) and (AJson[i] <> #10) and (AJson[i] <> #13) do
						Inc(i);
					Continue;
				end;

				// Detecta comentário de bloco: /* ... */
				if (C = '/') and (NextC = '*') then
				begin
					Inc(i, 2);
					while (i < Len) and not((AJson[i] = '*') and (AJson[i + 1] = '/')) do
						Inc(i);
					Inc(i, 2); // Pula o fechar comentário */
					Continue;
				end;
			end;

			// Se não for comentário, adiciona ao resultado
			SB.Append(C);
			Inc(i);
		end;
		Result := SB.ToString;
	finally
		SB.Free;
	end;
end;

function BuildDefaultEpochSettings(const TrainingConfig: TTrainingConfig): TEpochSettings;
begin
	Result.Epoch := 0;
	Result.LearningRate := TrainingConfig.LearningRate;
	Result.WeightDecay := TrainingConfig.WeightDecay;
	Result.DropoutRate := TrainingConfig.DropoutRate;
end;

function ParseEpochSetting(const EpochObj: TJSONObject; const DefaultSettings: TEpochSettings): TEpochSettings;
var
	IVal: Integer;
	DVal: Double;
begin
	Result := DefaultSettings;
	if EpochObj.TryGetValue<Integer>('Epoch', IVal) then
		Result.Epoch := IVal;
	if EpochObj.TryGetValue<Double>('LearningRate', DVal) then
		Result.LearningRate := DVal;
	if EpochObj.TryGetValue<Double>('WeightDecay', DVal) then
		Result.WeightDecay := DVal;
	if EpochObj.TryGetValue<Double>('Dropout', DVal) then
		Result.DropoutRate := DVal;
end;

// Main configuration loader
procedure LoadConfigurations(const ConfigFile: string; const TrainConfigFile: string;
	 var EmbeddingConfig: TEmbeddingConfig; var TransformerConfig: TTransformerConfig;
	 var TrainingConfig: TTrainingConfig; out VocabMinFrequency: Integer; out FullLogLevel: boolean);
const
	DEFAULT_CONFIG = 'config.json';
var
	JSONText: string;
	JSONRoot: TJSONObject;
	EmbedObj, VocabObj, TransObj, TrainObj, GeneralObj: TJSONObject;
	EpochSettingsArray: TJSONArray;
	EpochObj: TJSONObject;
	DefaultEpochSettings: TEpochSettings;
	i: Integer;
	FinalConfigFile: string;
begin
	// 1. Determine which config file to use
	if (ConfigFile <> '') and FileExists(ConfigFile) then
		FinalConfigFile := ConfigFile
	else if FileExists(DEFAULT_CONFIG) then
		FinalConfigFile := DEFAULT_CONFIG
	else
		FinalConfigFile := ''; // Will trigger defaults

	// 2. Load base configuration
	if FinalConfigFile <> '' then
	begin
		JSONText := RemoveJsonComments(TFile.ReadAllText(FinalConfigFile));
		JSONRoot := TJSONObject.ParseJSONValue(JSONText) as TJSONObject;
	end
	else
	begin
		JSONRoot := nil; // No config file found
	end;

	try
		if JSONRoot <> nil then
		begin
			// General Section
			GeneralObj := JSONRoot.GetValue<TJSONObject>('General');
			if GeneralObj <> nil then
			begin
				FullLogLevel := 'full' = GeneralObj.GetValue<string>('LogLevel', 'full');
				TrainingConfig.Description := GeneralObj.GetValue<string>('Description', '*');
				TrainingConfig.DefaultGPUIndex := GeneralObj.GetValue<Integer>('DefaultGPUIndex', 0);
				// Parse TrainingObjective, default to FullModel if not specified
				TrainingConfig.TrainingObjective := StringToTrainingObjective(GeneralObj.GetValue<string>('TrainingObjective',
					 'FullModel'));
				// Instruction tuning inputs
				TrainingConfig.BaseModelPath := GeneralObj.GetValue<string>('BaseModelPath', '');
				TrainingConfig.DatasetName := GeneralObj.GetValue<string>('DatasetFile', '');
				TrainingConfig.CSVTextColumn := GeneralObj.GetValue<string>('CSVTextColumn', 'text');
{$IFDEF LLMTUNNING}
				TrainingConfig.UseLLMOptimizer := GeneralObj.GetValue<boolean>('UseLLMOptimizer', False);
{$ENDIF}
			end
			else
			begin
				FullLogLevel := True;
				TrainingConfig.TrainingObjective := toFullModel; // Default
			end;

			// Embeddings section
			EmbedObj := JSONRoot.GetValue<TJSONObject>('Embeddings');
			if EmbedObj <> nil then
			begin
				// EmbeddingConfig.Source := EmbedObj.GetValue<string>('SourceFile', ParamStr(1));
				EmbeddingConfig.VocabSize := EmbedObj.GetValue<Integer>('VocabSize', 0);
				EmbeddingConfig.EmbedDim := EmbedObj.GetValue<Integer>('EmbedDim', 128);
				EmbeddingConfig.MaxSeqLength := EmbedObj.GetValue<Integer>('MaxSeqLength', 128);
				EmbeddingConfig.ActivationType := StringToActivationType(EmbedObj.GetValue<string>('Activation', 'actGELU'));
				EmbeddingConfig.BroadcastAxis := StringToBroadcastAxis(EmbedObj.GetValue<string>('BroadcastAxis', 'baRow'));
				EmbeddingConfig.UseAbsolutePositionalEncoding :=
					 EmbedObj.GetValue<boolean>('UseAbsolutePositionalEncoding', True);
			end;

			// Vocabulary section
			VocabObj := JSONRoot.GetValue<TJSONObject>('Vocabulary');
			if VocabObj <> nil then
				VocabMinFrequency := VocabObj.GetValue<Integer>('MinFrequency', 0)
			else
				VocabMinFrequency := 0;

			// Dataset section
			var
			DatasetObj := JSONRoot.GetValue<TJSONObject>('Dataset');
			if DatasetObj <> nil then
			begin
				var
				SeqModeStr := DatasetObj.GetValue<string>('SequenceMode', 'Truncate');
				if SameText(SeqModeStr, 'Chunk') then
					TrainingConfig.SequenceMode := smChunk
				else if SameText(SeqModeStr, 'Packed') then
					TrainingConfig.SequenceMode := smPacked
				else
					TrainingConfig.SequenceMode := smTruncate;
				TrainingConfig.ChunkLen := DatasetObj.GetValue<Integer>('ChunkLen', 256);
				TrainingConfig.ChunkStride := DatasetObj.GetValue<Integer>('ChunkStride', 256);
			end
			else
			begin
				// Defaults if Dataset section missing
				TrainingConfig.SequenceMode := smTruncate;
				TrainingConfig.ChunkLen := 256;
				TrainingConfig.ChunkStride := 256;
			end;

			// Transformer section
			TransObj := JSONRoot.GetValue<TJSONObject>('Transformer');
			if TransObj <> nil then
			begin
				// S7: missing dimensions follow the Embeddings section (the model is built from those)
				TransformerConfig.EmbedDim := TransObj.GetValue<Integer>('EmbedDim', EmbeddingConfig.EmbedDim);
				TransformerConfig.NumHeads := TransObj.GetValue<Integer>('NumHeads', 4);
				TransformerConfig.HiddenDim := TransObj.GetValue<Integer>('HiddenDim', 128);
				TransformerConfig.MaxSeqLength := TransObj.GetValue<Integer>('MaxSeqLength', EmbeddingConfig.MaxSeqLength);
				TransformerConfig.NumLayers := TransObj.GetValue<Integer>('NumLayers', 4);
				TransformerConfig.UseRoPE := TransObj.GetValue<boolean>('UseRoPE', False);
				TransformerConfig.UseAbsolutePositionalEncoding :=
					 TransObj.GetValue<boolean>('UseAbsolutePositionalEncoding', True);
				TransformerConfig.UsePreNorm := TransObj.GetValue<boolean>('UsePreNorm', True);
				TransformerConfig.UseBias := TransObj.GetValue<boolean>('UseBias', True);

				// EXCLUSIVITY LOGIC
				if TransformerConfig.UseRoPE then
				begin
					TransformerConfig.UseAbsolutePositionalEncoding := False;
					EmbeddingConfig.UseAbsolutePositionalEncoding := False;
				end;
			end;

			// Keep sequence length source-of-truth in Embeddings config.
			// This avoids silent divergence between Embeddings and Transformer masks.
			if EmbeddingConfig.MaxSeqLength > 0 then
				TransformerConfig.MaxSeqLength := EmbeddingConfig.MaxSeqLength;
			// The embedding layer adds the sinusoidal positions and the export reads EmbeddingConfig, so its
			// flag decides (RoPE excludes it, above); the Transformer copy only mirrors it.
			TransformerConfig.UseAbsolutePositionalEncoding := EmbeddingConfig.UseAbsolutePositionalEncoding;

			// Training section
			TrainObj := JSONRoot.GetValue<TJSONObject>('Training');
			if TrainObj <> nil then
			begin
				TrainingConfig.Epochs := TrainObj.GetValue<Integer>('Epochs', 1);
				TrainingConfig.BatchSize := TrainObj.GetValue<Integer>('BatchSize', 8);
				TrainingConfig.LearningRate := TrainObj.GetValue<Double>('LearningRate', 1E-3);
				TrainingConfig.WeightDecay := TrainObj.GetValue<Double>('WeightDecay', 0.0);
				TrainingConfig.GradientClipNorm := TrainObj.GetValue<Double>('GradientClipNorm', 1.0);
				TrainingConfig.SaveEveryNSteps := TrainObj.GetValue<Integer>('SaveEveryNSteps', 0);
				TrainingConfig.SaveModelEveryEpoch := TrainObj.GetValue<boolean>('SaveModelEveryEpoch', False);
				TrainingConfig.LogEveryNSteps := TrainObj.GetValue<Integer>('LogEveryNSteps', 10);
				TrainingConfig.ValidationSplit := TrainObj.GetValue<Double>('ValidationSplit', 0.1);
				TrainingConfig.DropoutRate := TrainObj.GetValue<Double>('Dropout', 0.1);

				// Auto-Batch config
				TrainingConfig.AutoBatchSize := TrainObj.GetValue<boolean>('AutoBatchSize', False);
				TrainingConfig.MaxVRAMUsage := TrainObj.GetValue<Double>('MaxVRAMUsage', 0.8);
				TrainingConfig.MinBatchSize := TrainObj.GetValue<Integer>('MinBatchSize', 4);
				TrainingConfig.MaxBatchSize := TrainObj.GetValue<Integer>('MaxBatchSize', 2048);
				TrainingConfig.UseGPUTraining := TrainObj.GetValue<boolean>('UseGPUTraining', False);
				TrainingConfig.UseGPULoss := TrainObj.GetValue<boolean>('UseGPULoss', False);
				TrainingConfig.UseTrueBatch := TrainObj.GetValue<boolean>('UseTrueBatch', False);
				TrainingConfig.MicroBatchSize := TrainObj.GetValue<Integer>('MicroBatchSize', 1);
				TrainingConfig.MicroBatchMaxTokens := TrainObj.GetValue<Integer>('MicroBatchMaxTokens', 0);
				TrainingConfig.IsolateBatchAttention := TrainObj.GetValue<boolean>('IsolateBatchAttention', False);
				// Dataset Name / Base Model Path
				TrainingConfig.DatasetName := TrainObj.GetValue<string>('DatasetName', '');
				TrainingConfig.BaseModelPath := TrainObj.GetValue<string>('BaseModelPath', '');
				TrainingConfig.EnableTrainingLog := TrainObj.GetValue<boolean>('EnableTrainingLog', True);
				TrainingConfig.UseMixedPrecision := TrainObj.GetValue<boolean>('UseMixedPrecision', False);
				TrainingConfig.LossScaling := TrainObj.GetValue<Double>('LossScaling', 1024.0);
				TrainingConfig.GradientAccumulationSteps := TrainObj.GetValue<Integer>('GradientAccumulationSteps', 1);
				TrainingConfig.LRDecayRate := TrainObj.GetValue<Double>('LRDecayRate', 1.0); // S14: was never read
				TrainingConfig.ShuffleEachEpoch := TrainObj.GetValue<boolean>('ShuffleEachEpoch', True); // S16

				// Early Stopping section
				var
				EarlyStopObj := TrainObj.GetValue<TJSONObject>('EarlyStopping', nil);
				if EarlyStopObj <> nil then
				begin
					TrainingConfig.EarlyStopping.Enabled := EarlyStopObj.GetValue<boolean>('Enabled', False);
					TrainingConfig.EarlyStopping.Monitor := EarlyStopObj.GetValue<string>('Monitor', 'val_loss');
					TrainingConfig.EarlyStopping.Mode := EarlyStopObj.GetValue<string>('Mode', 'min');
					TrainingConfig.EarlyStopping.MinDelta := EarlyStopObj.GetValue<Double>('MinDelta', 0.01);
					TrainingConfig.EarlyStopping.Patience := EarlyStopObj.GetValue<Integer>('Patience', 2);
					TrainingConfig.EarlyStopping.MinEpochs := EarlyStopObj.GetValue<Integer>('MinEpochs', 2);
					TrainingConfig.EarlyStopping.RestoreBestWeights := EarlyStopObj.GetValue<boolean>('RestoreBestWeights', True);
				end
				else
				begin
					// Set defaults if not present
					TrainingConfig.EarlyStopping.Enabled := False;
					TrainingConfig.EarlyStopping.Monitor := 'val_loss';
					TrainingConfig.EarlyStopping.Mode := 'min';
					TrainingConfig.EarlyStopping.MinDelta := 0.01;
					TrainingConfig.EarlyStopping.Patience := 2;
					TrainingConfig.EarlyStopping.MinEpochs := 2;
					TrainingConfig.EarlyStopping.RestoreBestWeights := True;
				end;

				// Epoch settings section - NEW
				EpochSettingsArray := TrainObj.GetValue<TJSONArray>('EpochSettings', nil);
				if EpochSettingsArray <> nil then
				begin
					DefaultEpochSettings := BuildDefaultEpochSettings(TrainingConfig);
					SetLength(TrainingConfig.EpochSettings, EpochSettingsArray.Count);
					for i := 0 to EpochSettingsArray.Count - 1 do
					begin
						EpochObj := EpochSettingsArray.Items[i] as TJSONObject;
						TrainingConfig.EpochSettings[i] := ParseEpochSetting(EpochObj, DefaultEpochSettings);
						// Add other epoch-specific parameters as needed
					end;
				end
				else
				begin
					// No epoch settings found, initialize empty array
					SetLength(TrainingConfig.EpochSettings, 0);
				end;

				// Sentence Embedding section
				var
				SentEmbedObj := TrainObj.GetValue<TJSONObject>('SentenceEmbedding', nil);
				if SentEmbedObj = nil then
					SentEmbedObj := TrainObj.GetValue<TJSONObject>('SentenceEmbeddings', nil); // backward compatibility
				if SentEmbedObj <> nil then
				begin
					var
					PoolingStr := SentEmbedObj.GetValue<string>('Pooling', 'mean');
					if SameText(PoolingStr, 'mean') then
						TrainingConfig.SentenceEmbedding.Pooling := psMean
					else if SameText(PoolingStr, 'lasttoken') then
						TrainingConfig.SentenceEmbedding.Pooling := psLastToken
					else if SameText(PoolingStr, 'cls') then
						TrainingConfig.SentenceEmbedding.Pooling := psclsToken
					else
						TrainingConfig.SentenceEmbedding.Pooling := psMean; // Default

					TrainingConfig.SentenceEmbedding.Normalize := SentEmbedObj.GetValue<boolean>('Normalize', True);
					TrainingConfig.SentenceEmbedding.Temperature := SentEmbedObj.GetValue<Double>('Temperature', 0.05);
					TrainingConfig.SentenceEmbedding.SymmetricLoss := SentEmbedObj.GetValue<boolean>('SymmetricLoss', True);
				end
				else
				begin
					// Set defaults if not present
					TrainingConfig.SentenceEmbedding := TSentenceEmbeddingConfig.Default;
				end;
			end;
		end
		else
		begin
			// Defaults if no file found
			FullLogLevel := True;
			EmbeddingConfig.Source := ParamStr(1);
			EmbeddingConfig.VocabSize := 0;
			EmbeddingConfig.EmbedDim := 128;
			EmbeddingConfig.MaxSeqLength := 128;
			EmbeddingConfig.ActivationType := actGELU;
			EmbeddingConfig.BroadcastAxis := baRow;
			VocabMinFrequency := 2;
			TransformerConfig.EmbedDim := 128;
			TransformerConfig.NumHeads := 4;
			TransformerConfig.HiddenDim := 128;
			TransformerConfig.MaxSeqLength := EmbeddingConfig.MaxSeqLength;
			TransformerConfig.NumLayers := 4;
			TransformerConfig.UseRoPE := False;
			TransformerConfig.UseAbsolutePositionalEncoding := True;
			TrainingConfig := TTrainingConfig.Default;
			SetLength(TrainingConfig.EpochSettings, 0);
		end;
	finally
		if JSONRoot <> nil then
			JSONRoot.Free;
	end;

	// 3. Overwrite with Training Config if provided
	if (TrainConfigFile <> '') and FileExists(TrainConfigFile) then
	begin
		JSONText := TFile.ReadAllText(TrainConfigFile);
		JSONRoot := TJSONObject.ParseJSONValue(JSONText) as TJSONObject;
		try
			if JSONRoot <> nil then
			begin
				TrainObj := JSONRoot.GetValue<TJSONObject>('Training');
				if TrainObj <> nil then
				begin
					// Overwrite only what's present in the training config
					TrainingConfig.Epochs := TrainObj.GetValue<Integer>('Epochs', TrainingConfig.Epochs);
					TrainingConfig.BatchSize := TrainObj.GetValue<Integer>('BatchSize', TrainingConfig.BatchSize);
					TrainingConfig.LearningRate := TrainObj.GetValue<Double>('LearningRate', TrainingConfig.LearningRate);
					TrainingConfig.WeightDecay := TrainObj.GetValue<Double>('WeightDecay', TrainingConfig.WeightDecay);
					TrainingConfig.GradientClipNorm := TrainObj.GetValue<Double>('GradientClipNorm',
						 TrainingConfig.GradientClipNorm);
					TrainingConfig.SaveEveryNSteps := TrainObj.GetValue<Integer>('SaveEveryNSteps',
						 TrainingConfig.SaveEveryNSteps);
					TrainingConfig.SaveModelEveryEpoch := TrainObj.GetValue<boolean>('SaveModelEveryEpoch',
						 TrainingConfig.SaveModelEveryEpoch);
					TrainingConfig.LogEveryNSteps := TrainObj.GetValue<Integer>('LogEveryNSteps', TrainingConfig.LogEveryNSteps);
					TrainingConfig.ValidationSplit := TrainObj.GetValue<Single>('ValidationSplit',
						 TrainingConfig.ValidationSplit);
					TrainingConfig.UseGPUTraining := TrainObj.GetValue<boolean>('UseGPUTraining', TrainingConfig.UseGPUTraining);
					TrainingConfig.UseTrueBatch := TrainObj.GetValue<boolean>('UseTrueBatch', TrainingConfig.UseTrueBatch);
					TrainingConfig.MicroBatchSize := TrainObj.GetValue<Integer>('MicroBatchSize', TrainingConfig.MicroBatchSize);
					TrainingConfig.MicroBatchMaxTokens := TrainObj.GetValue<Integer>('MicroBatchMaxTokens',
						 TrainingConfig.MicroBatchMaxTokens);
					TrainingConfig.IsolateBatchAttention := TrainObj.GetValue<boolean>('IsolateBatchAttention',
						 TrainingConfig.IsolateBatchAttention);
					TrainingConfig.CacheClearEveryNSteps := TrainObj.GetValue<Integer>('CacheClearEveryNSteps',
						 TrainingConfig.CacheClearEveryNSteps);

					// Mixed Precision Training overrides
					TrainingConfig.UseMixedPrecision := TrainObj.GetValue<boolean>('UseMixedPrecision',
						 TrainingConfig.UseMixedPrecision);
					TrainingConfig.LossScaling := TrainObj.GetValue<Double>('LossScaling', TrainingConfig.LossScaling);
					TrainingConfig.GradientAccumulationSteps := TrainObj.GetValue<Integer>('GradientAccumulationSteps',
						 TrainingConfig.GradientAccumulationSteps);
					TrainingConfig.LRDecayRate := TrainObj.GetValue<Double>('LRDecayRate', TrainingConfig.LRDecayRate);
					TrainingConfig.ShuffleEachEpoch := TrainObj.GetValue<boolean>('ShuffleEachEpoch', TrainingConfig.ShuffleEachEpoch);

					TrainingConfig.DatasetName := TrainObj.GetValue<string>('DatasetName', TrainingConfig.DatasetName);
					TrainingConfig.BaseModelPath := TrainObj.GetValue<string>('BaseModelPath', TrainingConfig.BaseModelPath);

					// Early Stopping section
					var
					EarlyStopObj := TrainObj.GetValue<TJSONObject>('EarlyStopping', nil);
					if EarlyStopObj <> nil then
					begin
						TrainingConfig.EarlyStopping.Enabled := EarlyStopObj.GetValue<boolean>('Enabled',
							 TrainingConfig.EarlyStopping.Enabled);
						TrainingConfig.EarlyStopping.Monitor := EarlyStopObj.GetValue<string>('Monitor',
							 TrainingConfig.EarlyStopping.Monitor);
						TrainingConfig.EarlyStopping.Mode := EarlyStopObj.GetValue<string>('Mode',
							 TrainingConfig.EarlyStopping.Mode);
						TrainingConfig.EarlyStopping.MinDelta := EarlyStopObj.GetValue<Double>('MinDelta',
							 TrainingConfig.EarlyStopping.MinDelta);
						TrainingConfig.EarlyStopping.Patience := EarlyStopObj.GetValue<Integer>('Patience',
							 TrainingConfig.EarlyStopping.Patience);
						TrainingConfig.EarlyStopping.MinEpochs := EarlyStopObj.GetValue<Integer>('MinEpochs',
							 TrainingConfig.EarlyStopping.MinEpochs);
						TrainingConfig.EarlyStopping.RestoreBestWeights := EarlyStopObj.GetValue<boolean>('RestoreBestWeights',
							 TrainingConfig.EarlyStopping.RestoreBestWeights);
					end;

					// Epoch settings section - NEW
					EpochSettingsArray := TrainObj.GetValue<TJSONArray>('EpochSettings', nil);
					if EpochSettingsArray <> nil then
					begin
						DefaultEpochSettings := BuildDefaultEpochSettings(TrainingConfig);
						SetLength(TrainingConfig.EpochSettings, EpochSettingsArray.Count);
						for i := 0 to EpochSettingsArray.Count - 1 do
						begin
							EpochObj := EpochSettingsArray.Items[i] as TJSONObject;
							TrainingConfig.EpochSettings[i] := ParseEpochSetting(EpochObj, DefaultEpochSettings);
							// Add other epoch-specific parameters as needed
						end;
					end;
				end;
			end;
		finally
			if JSONRoot <> nil then
				JSONRoot.Free;
		end;
	end;

	// Final guard: always inherit effective Transformer max length from Embeddings.
	if EmbeddingConfig.MaxSeqLength > 0 then
		TransformerConfig.MaxSeqLength := EmbeddingConfig.MaxSeqLength;

	// NOTE: config file is intentionally NOT written back here.
	// Writing during startup would corrupt the file on Ctrl+C interruption.
end;

// Reverses ActivationTypeToHFString — converts HF activation name back to TActivationType
function HFStringToActivationType(const S: string): TActivationType;
begin
	if SameText(S, 'gelu') or SameText(S, 'gelu_new') then
		Result := actGELU
	else if SameText(S, 'relu') then
		Result := actReLU
	else if SameText(S, 'silu') or SameText(S, 'swish') then
		Result := actSwish
	else if SameText(S, 'leaky_relu') then
		Result := actLeakyReLU
	else if SameText(S, 'elu') then
		Result := actELU
	else if SameText(S, 'selu') then
		Result := actSELU
	else
		Result := actGELU; // Default
end;

// Reads the HF-style config.json saved by SaveConfigJSONSaveTensors and populates
// the transformer architecture fields of InstructionConfig.
procedure ParseSafetensorsConfig(const ConfigFile: string; var InstructionConfig: TInstructionConfig);
var
	JSONText: string;
	JSONRoot: TJSONObject;
begin
	if not FileExists(ConfigFile) then
		Exit;

	JSONText := TFile.ReadAllText(ConfigFile);
	JSONRoot := TJSONObject.ParseJSONValue(JSONText) as TJSONObject;
	if JSONRoot = nil then
		Exit;

	try
		// Map HF naming conventions back to InstructionConfig fields
		InstructionConfig.EmbedDim    := JSONRoot.GetValue<Integer>('n_embd',      InstructionConfig.EmbedDim);
		InstructionConfig.HiddenDim   := JSONRoot.GetValue<Integer>('n_inner',     InstructionConfig.HiddenDim);
		InstructionConfig.NumLayers   := JSONRoot.GetValue<Integer>('n_layer',     InstructionConfig.NumLayers);
		InstructionConfig.NumHeads    := JSONRoot.GetValue<Integer>('n_head',      InstructionConfig.NumHeads);
		InstructionConfig.MaxSeqLength := JSONRoot.GetValue<Integer>('n_positions', InstructionConfig.MaxSeqLength);
		InstructionConfig.UseBias     := JSONRoot.GetValue<boolean>('use_bias',    InstructionConfig.UseBias);
		InstructionConfig.ActivationType := HFStringToActivationType(
			JSONRoot.GetValue<string>('activation_function', 'gelu_new'));

		// UseRoPE is not stored in the HF config — it must come from the Transformer
		// section in instruction.json if the base model uses RoPE.
	finally
		JSONRoot.Free;
	end;
end;

function ActivationTypeToHFString(const Act: TActivationType): string;
begin
	// HF GPT-2 uses "gelu_new" by default. We'll map accordingly.
	case Act of
		actGELU:
			Result := 'gelu_new';
		actReLU:
			Result := 'relu';
		actSwish:
			Result := 'silu'; // swish/silu naming in HF
		actLeakyReLU:
			Result := 'leaky_relu';
		actELU:
			Result := 'elu';
		actSELU:
			Result := 'selu';
	else
		Result := 'gelu_new';
	end;
end;

procedure SaveConfigJSONSaveTensors(const SafeTensorsFileName: string; const EmbeddingConfig: TEmbeddingConfig;
	 const TransformerConfig: TTransformerConfig);
const
	// F26: PascalGPT.Types.pas has TSpecialToken = (stPAD = 256, stUNK = 257, stBOS = 258, stEOS = 259)
	// after the 256 byte tokens; this used to write 0..3, i.e. raw bytes \x00..\x03.
	PAD_ID = Ord(stPAD);
	UNK_ID = Ord(stUNK);
	BOS_ID = Ord(stBOS);
	EOS_ID = Ord(stEOS);
var
	AutoMap: TJSONObject;
	OutDir, FileName: string;
	JSONRoot: TJSONObject;
	ArchArr: TJSONArray;
	MaxPos: Integer;
begin
	OutDir := ExtractFilePath(SafeTensorsFileName);
	if OutDir = '' then
		OutDir := '.\';

	FileName := TPath.Combine(OutDir, 'config.json');

	// Prefer TransformerConfig.MaxSeqLength for context/positions
	MaxPos := TransformerConfig.MaxSeqLength;
	if MaxPos <= 0 then
		MaxPos := EmbeddingConfig.MaxSeqLength;

	JSONRoot := TJSONObject.Create;
	try
		// Minimal "HF-like" identifiers
		JSONRoot.AddPair('model_type', 'pascalgpt'); // custom model
		ArchArr := TJSONArray.Create;
		ArchArr.Add('PascalGPTForCausalLM');
		JSONRoot.AddPair('architectures', ArchArr);

		// Core dimensions (GPT-2 naming)
		JSONRoot.AddPair('vocab_size', TJSONNumber.Create(EmbeddingConfig.VocabSize));
		JSONRoot.AddPair('n_embd', TJSONNumber.Create(TransformerConfig.EmbedDim));
		JSONRoot.AddPair('n_layer', TJSONNumber.Create(TransformerConfig.NumLayers));
		JSONRoot.AddPair('n_head', TJSONNumber.Create(TransformerConfig.NumHeads));

		// Context/positions (GPT-2 commonly uses both)
		JSONRoot.AddPair('n_positions', TJSONNumber.Create(MaxPos));
		JSONRoot.AddPair('n_ctx', TJSONNumber.Create(MaxPos));

		// Optional inner dim (feed-forward)
		if TransformerConfig.HiddenDim > 0 then
			JSONRoot.AddPair('n_inner', TJSONNumber.Create(TransformerConfig.HiddenDim));

		// Activation: the feed-forward layers use TransformerConfig.FFActivation (not the embedding setting)
		JSONRoot.AddPair('activation_function', ActivationTypeToHFString(TransformerConfig.FFActivation));

		// Dropout fields (set to 0.0 if you don’t use dropout)
		JSONRoot.AddPair('embd_pdrop', TJSONNumber.Create(TransformerConfig.DropoutRate));
		JSONRoot.AddPair('attn_pdrop', TJSONNumber.Create(TransformerConfig.DropoutRate));
		JSONRoot.AddPair('resid_pdrop', TJSONNumber.Create(TransformerConfig.DropoutRate));

		// Token IDs
		JSONRoot.AddPair('pad_token_id', TJSONNumber.Create(PAD_ID));
		JSONRoot.AddPair('unk_token_id', TJSONNumber.Create(UNK_ID));
		JSONRoot.AddPair('bos_token_id', TJSONNumber.Create(BOS_ID));
		JSONRoot.AddPair('eos_token_id', TJSONNumber.Create(EOS_ID));

		// Common knobs (safe defaults)
		JSONRoot.AddPair('use_cache', TJSONBool.Create(True));
		JSONRoot.AddPair('layer_norm_epsilon', TJSONNumber.Create(1E-5));
		JSONRoot.AddPair('initializer_range', TJSONNumber.Create(0.02));

		JSONRoot.AddPair('pascalgpt_use_prenorm', TJSONBool.Create(TransformerConfig.UsePreNorm));
		JSONRoot.AddPair('pascalgpt_use_causal_mask', TJSONBool.Create(TransformerConfig.UseCausalMask));
		JSONRoot.AddPair('use_bias', TJSONBool.Create(TransformerConfig.UseBias));

		// Positional encoding: needed to reproduce the forward pass from the exported weights.
		// APE is the fixed sinusoidal table added to token embeddings; RoPE rotates interleaved
		// (2i, 2i+1) pairs of each Q/K head with inv_freq = rope_theta^(-2i/head_dim).
		JSONRoot.AddPair('pascalgpt_use_rope', TJSONBool.Create(TransformerConfig.UseRoPE));
		JSONRoot.AddPair('pascalgpt_rope_layout', 'interleaved');
		JSONRoot.AddPair('rope_theta', TJSONNumber.Create(10000.0));
		JSONRoot.AddPair('pascalgpt_use_absolute_pe', TJSONBool.Create(EmbeddingConfig.UseAbsolutePositionalEncoding));

		// Phase 3: Hugging Face loading (AutoModelForCausalLM.from_pretrained(dir, trust_remote_code=True)).
		// The trainer copies configuration_pascalgpt.py / modeling_pascalgpt.py next to this file.
		JSONRoot.AddPair('tie_word_embeddings', TJSONBool.Create(False)); // lm_head is its own tensor
		JSONRoot.AddPair('torch_dtype', 'float32');
		AutoMap := TJSONObject.Create;
		AutoMap.AddPair('AutoConfig', 'configuration_pascalgpt.PascalGPTConfig');
		AutoMap.AddPair('AutoModelForCausalLM', 'modeling_pascalgpt.PascalGPTForCausalLM');
		JSONRoot.AddPair('auto_map', AutoMap);

		TFile.WriteAllText(FileName, JSONRoot.ToJSON);
	finally
		JSONRoot.Free;
	end;
end;

function LoadInstructConfiguration(const ConfigFile: string; out InstructionConfig: TInstructionConfig): boolean;
var
	JSONText: string;
	JSONRoot, GeneralObj, TransObj, TrainObj: TJSONObject;
	SafetensorsConfigFile: string;
begin
	Result := False;
	InstructionConfig := TInstructionConfig.Default;

	if not FileExists(ConfigFile) then
	begin
		Writeln('Error: Instruction config file not found: ' + ConfigFile);
		Exit;
	end;

	JSONText := RemoveJsonComments(TFile.ReadAllText(ConfigFile));
	JSONRoot := TJSONObject.ParseJSONValue(JSONText) as TJSONObject;
	if JSONRoot = nil then
	begin
		Writeln('Error: Failed to parse instruction config: ' + ConfigFile);
		Exit;
	end;

	try
		// General section
		GeneralObj := JSONRoot.GetValue<TJSONObject>('General', nil);
		if GeneralObj <> nil then
		begin
			InstructionConfig.InputSafetensors  := GeneralObj.GetValue<string>('InputSafetensors', '');
			InstructionConfig.OutputSafetensors := GeneralObj.GetValue<string>('OutputSafetensors', '');
			InstructionConfig.DatasetFile       := GeneralObj.GetValue<string>('DatasetFile', '');
			SafetensorsConfigFile               := GeneralObj.GetValue<string>('SafetensorsConfigFile', '');
		end;

		// Auto-detect config.json from the InputSafetensors directory if not explicitly given
		if SafetensorsConfigFile = '' then
			SafetensorsConfigFile := TPath.Combine(
				ExtractFilePath(InstructionConfig.InputSafetensors), 'config.json');

		// Load transformer architecture from the base model config.
		// This populates EmbedDim, NumLayers, NumHeads, MaxSeqLength, UseBias, ActivationType.
		if FileExists(SafetensorsConfigFile) then
		begin
			Writeln('Loading base model architecture from: ' + SafetensorsConfigFile);
			ParseSafetensorsConfig(SafetensorsConfigFile, InstructionConfig);
		end
		else
			Writeln('Warning: Base model config.json not found — using Transformer section from instruction.json.');

		// Transformer section (optional overrides applied after the config.json load)
		TransObj := JSONRoot.GetValue<TJSONObject>('Transformer', nil);
		if TransObj <> nil then
		begin
			InstructionConfig.EmbedDim      := TransObj.GetValue<Integer>('EmbedDim',    InstructionConfig.EmbedDim);
			InstructionConfig.MaxSeqLength   := TransObj.GetValue<Integer>('MaxSeqLength', InstructionConfig.MaxSeqLength);
			InstructionConfig.NumHeads       := TransObj.GetValue<Integer>('NumHeads',    InstructionConfig.NumHeads);
			InstructionConfig.NumLayers      := TransObj.GetValue<Integer>('NumLayers',   InstructionConfig.NumLayers);
			InstructionConfig.ActivationType := StringToActivationType(
				TransObj.GetValue<string>('ActivationType',
					ActivationTypeToString(InstructionConfig.ActivationType)));
			InstructionConfig.UseRoPE        := TransObj.GetValue<boolean>('UseRoPE',    InstructionConfig.UseRoPE);
			InstructionConfig.UseAbsolutePositionalEncoding :=
				TransObj.GetValue<boolean>('UseAbsolutePositionalEncoding', InstructionConfig.UseAbsolutePositionalEncoding);
			InstructionConfig.UseBias        := TransObj.GetValue<boolean>('UseBias',    InstructionConfig.UseBias);

			// RoPE and APE are mutually exclusive
			if InstructionConfig.UseRoPE then
				InstructionConfig.UseAbsolutePositionalEncoding := False;
		end;

		// Training section
		TrainObj := JSONRoot.GetValue<TJSONObject>('Training', nil);
		if TrainObj <> nil then
		begin
			InstructionConfig.LearningRate          := TrainObj.GetValue<Double>('LearningRate', 5e-5);
			InstructionConfig.LRDecayRate            := TrainObj.GetValue<Double>('LRDecayRate', 1.0);
			InstructionConfig.Epochs                 := TrainObj.GetValue<Integer>('Epochs', 3);
			InstructionConfig.BatchSize              := TrainObj.GetValue<Integer>('BatchSize', 2);
			InstructionConfig.GradientClipNorm       := TrainObj.GetValue<Double>('GradientClipNorm', 1.0);
			InstructionConfig.WeightDecay            := TrainObj.GetValue<Double>('WeightDecay', 0.01);
			InstructionConfig.DropoutRate            := TrainObj.GetValue<Double>('DropoutRate', 0.1);
			InstructionConfig.LossScaling            := TrainObj.GetValue<Double>('LossScaling', 1.0);
			InstructionConfig.UseGPUTraining         := TrainObj.GetValue<boolean>('UseGPUTraining', False);
			InstructionConfig.UseGPULoss             := TrainObj.GetValue<boolean>('UseGPULoss', False);
			InstructionConfig.UseMixedPrecision      := TrainObj.GetValue<boolean>('UseMixedPrecision', False);
			InstructionConfig.CacheClearEveryNSteps  := TrainObj.GetValue<Integer>('CacheClearEveryNSteps', 0);
			InstructionConfig.SaveModelEveryEpoch    := TrainObj.GetValue<boolean>('SaveModelEveryEpoch', False);
		end;

		Result := True;
	finally
		JSONRoot.Free;
	end;
end;

end.
