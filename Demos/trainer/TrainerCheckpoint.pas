unit TrainerCheckpoint;

{
	S9: per-model cache and resume for the trainer demo.

	Each model keeps its caches in model\<dataset>\cache\ (embeddings, tokenization and word-frequency
	DBs plus checkpoint.bin). checkpoint.bin holds the trained weights and, in its JSON header, where
	to resume and which run it belongs to (dataset file, size and date, model shape). A run resumes
	only when all of that matches; anything else starts from zero and wipes only this model's cache.
}

interface

uses
	System.SysUtils,
	System.IOUtils,
	System.JSON,
	System.DateUtils,
	PascalGPT.Types;

const
	CHECKPOINT_FILE = 'checkpoint.bin';
	CHECKPOINT_FORMAT = 'dolphin-checkpoint/1';

type
	TCheckpointInfo = record
		Dataset: string;       // full path of the dataset file
		DatasetSize: Int64;
		DatasetTime: string;   // last write time, ISO 8601
		Epoch: Integer;        // epoch to resume (1-based); > Epochs means the run is complete
		NextBatch: Integer;    // first batch of Epoch not trained yet
		Epochs: Integer;
		Reason: string;        // periodic | interrupt | epoch
		SavedAt: string;
		VocabSize, EmbedDim, HiddenDim, NumLayers, NumHeads, MaxSeqLength: Integer;
		function ToJSON: string;
		class function FromJSON(const S: string; out Info: TCheckpointInfo): Boolean; static;
	end;

function ModelFolderFor(const DatasetFile, ModelRoot: string): string;
function CacheFolderFor(const ModelFolder: string): string;

// Fills the run identity (dataset + shape); the caller sets the position fields.
function CheckpointIdentity(const DatasetFile: string; const Emb: TEmbeddingConfig;
	const Trans: TTransformerConfig; Epochs: Integer): TCheckpointInfo;

// Empty string = the checkpoint belongs to this run and can be resumed; otherwise the reason it can't.
function CheckpointMismatch(const Saved, Current: TCheckpointInfo): string;

implementation

function ModelFolderFor(const DatasetFile, ModelRoot: string): string;
begin
	Result := '.' + PathDelim + ModelRoot + PathDelim + ChangeFileExt(ExtractFileName(DatasetFile), '') + PathDelim;
end;

function CacheFolderFor(const ModelFolder: string): string;
begin
	Result := TPath.Combine(ModelFolder, 'cache');
end;

function CheckpointIdentity(const DatasetFile: string; const Emb: TEmbeddingConfig;
	const Trans: TTransformerConfig; Epochs: Integer): TCheckpointInfo;
begin
	Result := Default(TCheckpointInfo);
	Result.Dataset := ExpandFileName(DatasetFile);
	if FileExists(Result.Dataset) then
	begin
		Result.DatasetSize := TFile.GetSize(Result.Dataset);
		Result.DatasetTime := DateToISO8601(TFile.GetLastWriteTime(Result.Dataset), False);
	end;
	Result.Epochs := Epochs;
	Result.VocabSize := Emb.VocabSize;
	Result.EmbedDim := Emb.EmbedDim;
	Result.HiddenDim := Trans.HiddenDim;
	Result.NumLayers := Trans.NumLayers;
	Result.NumHeads := Trans.NumHeads;
	Result.MaxSeqLength := Trans.MaxSeqLength;
end;

function CheckpointMismatch(const Saved, Current: TCheckpointInfo): string;

	procedure Check(const Name: string; A, B: Int64);
	begin
		if (Result = '') and (A <> B) then
			Result := Format('%s changed (checkpoint %d, now %d)', [Name, A, B]);
	end;

begin
	Result := '';
	if not SameFileName(Saved.Dataset, Current.Dataset) then
		Exit(Format('different dataset file (checkpoint: %s)', [Saved.Dataset]));
	Check('dataset size', Saved.DatasetSize, Current.DatasetSize);
	if (Result = '') and (Saved.DatasetTime <> Current.DatasetTime) then
		Result := Format('dataset file modified (checkpoint %s, now %s)', [Saved.DatasetTime, Current.DatasetTime]);
	Check('VocabSize', Saved.VocabSize, Current.VocabSize);
	Check('EmbedDim', Saved.EmbedDim, Current.EmbedDim);
	Check('NumLayers', Saved.NumLayers, Current.NumLayers);
	Check('NumHeads', Saved.NumHeads, Current.NumHeads);
	// HiddenDim/MaxSeqLength are informative only: the trainer may adjust MaxSeqLength at run time,
	// and TPascalGPTModel.LoadCheckpoint verifies every tensor shape before loading anything.
	if (Result = '') and (Saved.Epoch > Current.Epochs) then
		Result := Format('the run already completed all %d epochs', [Current.Epochs]);
end;

{ TCheckpointInfo }

function TCheckpointInfo.ToJSON: string;
var
	O: TJSONObject;
begin
	O := TJSONObject.Create;
	try
		O.AddPair('format', CHECKPOINT_FORMAT);
		O.AddPair('dataset', Dataset);
		O.AddPair('dataset_size', TJSONNumber.Create(DatasetSize));
		O.AddPair('dataset_time', DatasetTime);
		O.AddPair('epoch', TJSONNumber.Create(Epoch));
		O.AddPair('next_batch', TJSONNumber.Create(NextBatch));
		O.AddPair('epochs', TJSONNumber.Create(Epochs));
		O.AddPair('reason', Reason);
		O.AddPair('saved_at', DateToISO8601(Now, False));
		O.AddPair('vocab_size', TJSONNumber.Create(VocabSize));
		O.AddPair('embed_dim', TJSONNumber.Create(EmbedDim));
		O.AddPair('hidden_dim', TJSONNumber.Create(HiddenDim));
		O.AddPair('num_layers', TJSONNumber.Create(NumLayers));
		O.AddPair('num_heads', TJSONNumber.Create(NumHeads));
		O.AddPair('max_seq_length', TJSONNumber.Create(MaxSeqLength));
		Result := O.ToJSON;
	finally
		O.Free;
	end;
end;

class function TCheckpointInfo.FromJSON(const S: string; out Info: TCheckpointInfo): Boolean;
var
	V: TJSONValue;
	O: TJSONObject;
begin
	Info := Default(TCheckpointInfo);
	Result := False;
	V := TJSONObject.ParseJSONValue(S);
	try
		if not (V is TJSONObject) then
			Exit;
		O := TJSONObject(V);
		if O.GetValue<string>('format', '') <> CHECKPOINT_FORMAT then
			Exit;
		Info.Dataset := O.GetValue<string>('dataset', '');
		Info.DatasetSize := O.GetValue<Int64>('dataset_size', -1);
		Info.DatasetTime := O.GetValue<string>('dataset_time', '');
		Info.Epoch := O.GetValue<Integer>('epoch', 0);
		Info.NextBatch := O.GetValue<Integer>('next_batch', 0);
		Info.Epochs := O.GetValue<Integer>('epochs', 0);
		Info.Reason := O.GetValue<string>('reason', '');
		Info.SavedAt := O.GetValue<string>('saved_at', '');
		Info.VocabSize := O.GetValue<Integer>('vocab_size', 0);
		Info.EmbedDim := O.GetValue<Integer>('embed_dim', 0);
		Info.HiddenDim := O.GetValue<Integer>('hidden_dim', 0);
		Info.NumLayers := O.GetValue<Integer>('num_layers', 0);
		Info.NumHeads := O.GetValue<Integer>('num_heads', 0);
		Info.MaxSeqLength := O.GetValue<Integer>('max_seq_length', 0);
		Result := (Info.Epoch >= 1) and (Info.NextBatch >= 0);
	finally
		V.Free;
	end;
end;

end.
