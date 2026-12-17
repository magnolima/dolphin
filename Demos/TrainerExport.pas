unit TrainerExport;

interface

uses System.Classes, PascalGPT.Model, PascalGPT.Vocabulary;

function LoadTrainerExport(const Weights: string; Logger: TStringList;
  out Vocabulary: TPascalGPTVocabulary): TPascalGPTModel;

implementation

uses System.SysUtils, System.IOUtils, System.JSON, System.StrUtils,
  PascalGPT.Types, PascalGPT.Storage;

// SQLite creates -wal/-shm files next to a WAL database even when it is opened
// read-only, so the trainer's cache is copied and the copy is opened instead.
var
  CacheCopy: string;

function LoadTrainerExport(const Weights: string; Logger: TStringList;
  out Vocabulary: TPascalGPTVocabulary): TPascalGPTModel;
begin
  var Folder := ExtractFileDir(ExpandFileName(Weights));
  var Cache := TPath.Combine(Folder, 'cache');
  for var Name in ['embeddings.db', 'tokenization.db', 'words_frequency.db'] do
    if not TFile.Exists(TPath.Combine(Cache, Name)) then
      raise EFileNotFoundException.Create('Missing trainer cache file: ' + TPath.Combine(Cache, Name));
  var Path := TPath.Combine(Folder, 'config.json');
  var Doc := TJSONObject.ParseJSONValue(TFile.ReadAllText(Path));
  try
    if not (Doc is TJSONObject) then raise EConvertError.Create('Invalid model configuration: ' + Path);
    var C := TJSONObject(Doc);
    var T := TTransformerConfig.Default;
    T.EmbedDim := C.GetValue<Integer>('n_embd');
    T.NumHeads := C.GetValue<Integer>('n_head');
    T.NumLayers := C.GetValue<Integer>('n_layer');
    T.HiddenDim := C.GetValue<Integer>('n_inner');
    T.MaxSeqLength := C.GetValue<Integer>('n_positions');
    T.UsePreNorm := C.GetValue<Boolean>('pascalgpt_use_prenorm', T.UsePreNorm);
    T.UseCausalMask := C.GetValue<Boolean>('pascalgpt_use_causal_mask', T.UseCausalMask);
    T.UseBias := C.GetValue<Boolean>('use_bias', T.UseBias);
    T.UseRoPE := C.GetValue<Boolean>('pascalgpt_use_rope', T.UseRoPE);
    T.UseAbsolutePositionalEncoding := C.GetValue<Boolean>('pascalgpt_use_absolute_pe', T.UseAbsolutePositionalEncoding);
    var Activation := C.GetValue<string>('activation_function', 'gelu_new');
    case IndexText(Activation, ['gelu_new','gelu','relu','silu','swish','leaky_relu','elu','selu']) of
      0,1: T.FFActivation := actGELU;
      2: T.FFActivation := actReLU;
      3,4: T.FFActivation := actSwish;
      5: T.FFActivation := actLeakyReLU;
      6: T.FFActivation := actELU;
      7: T.FFActivation := actSELU;
    else raise EConvertError.Create('Unknown activation: ' + Activation);
    end;
    T.Logger := Logger;
    T.DropoutRate := 0;
    var E := TEmbeddingConfig.Default;
    E.VocabSize := C.GetValue<Integer>('vocab_size');
    E.EmbedDim := T.EmbedDim;
    E.MaxSeqLength := T.MaxSeqLength;
    E.UseAbsolutePositionalEncoding := T.UseAbsolutePositionalEncoding;
    E.LoadFromCache := True;
    E.LoadDictionary := True;
    E.Logger := Logger;
    CacheCopy := TPath.Combine(TPath.GetTempPath, 'pascalgpt-' + TPath.GetGUIDFileName);
    ForceDirectories(CacheCopy);
    for var Name in ['embeddings.db', 'tokenization.db', 'words_frequency.db'] do
      TFile.Copy(TPath.Combine(Cache, Name), TPath.Combine(CacheCopy, Name));
    TPascalGPTStorage.SetCacheDir(CacheCopy);
    var Metadata: TEmbeddingConfig;
    if not TPascalGPTStorage.VerifyCachedEmbeddings(Metadata) or
      (Metadata.VocabSize <> E.VocabSize) or (Metadata.EmbedDim <> E.EmbedDim) then
      raise EConvertError.Create('Embedding cache disagrees with config.json: ' + Cache);
    Result := TPascalGPTModel.Create(T, E, nil);
    Vocabulary := Result.EmbeddingLayer.Vocabulary;
    try
      Result.LoadSafetensors(Weights);
    except
      Result.Free;
      FreeAndNil(Vocabulary);
      raise;
    end;
  finally
    Doc.Free;
  end;
end;

initialization

finalization
  if CacheCopy <> '' then
  try
    TPascalGPTStorage.CloseDatabases;
    TDirectory.Delete(CacheCopy, True);
  except
    // a leftover temp copy is harmless
  end;
end.
