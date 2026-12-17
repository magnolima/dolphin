program qwen_probe;

{ R5 qwen2 probe: tokenizer IDs, all-row logits, and greedy decoding with the
  KV cache in last-row mode, for the prompts in make_qwen_reference.py. }

{$APPTYPE CONSOLE}

uses
  System.SysUtils, System.Classes, System.IOUtils, System.JSON, System.Generics.Collections,
  PascalGPT.Inference.Tokenizer, PascalGPT.Inference.Model;

function IdArray(const IDs: TArray<Integer>): TJSONArray;
begin
  Result := TJSONArray.Create;
  for var ID in IDs do
    Result.Add(ID);
end;

function Argmax(const Logits: TArray<Single>; Count: Integer): Integer;
begin
  Result := 0;
  for var I := 1 to Count - 1 do
    if Logits[I] > Logits[Result] then Result := I;
end;

procedure Run;
begin
  if ParamCount <> 4 then
    raise Exception.Create('Usage: qwen_probe <model folder> <reference.json> <ptx> <output folder>');
  var Folder := ParamStr(1);
  var OutDir := ParamStr(4);
  var ModelClass := ModelClassFor(Folder);
  var Source := Folder;
  if DirectoryExists(Source) then Source := TPath.Combine(Source, 'tokenizer.json');
  var Tokenizer := ModelClass.Tokenizer(Source);
  var Reference := TJSONObject.ParseJSONValue(TFile.ReadAllText(ParamStr(2), TEncoding.UTF8)) as TJSONObject;
  var Results := TJSONObject.Create;
  try
    var Cases := TJSONArray.Create;
    Results.AddPair('tokenizer_cases', Cases);
    for var Item in Reference.GetValue<TJSONArray>('tokenizer_cases') do
    begin
      var IDs := Tokenizer.Encode(Item.GetValue<string>('text'));
      var Row := TJSONObject.Create;
      Cases.AddElement(Row);
      Row.AddPair('ids', IdArray(IDs));
      Row.AddPair('decoded', Tokenizer.Decode(IDs));
    end;

    var EosIDs := Reference.GetValue<TJSONArray>('meta.eos_ids');
    var Limit := Reference.GetValue<Integer>('meta.greedy_tokens');
    var Model := ModelClass.Create(Folder, ParamStr(3), Tokenizer.VocabSize);
    try
      for var Eos in EosIDs do
        if not Model.IsStopToken(Eos.GetValue<Integer>) then
          raise Exception.Create('Missing configured EOS token');
      var Prompts := TJSONArray.Create;
      Results.AddPair('prompts', Prompts);
      var N := 0;
      for var Item in Reference.GetValue<TJSONArray>('prompts') do
      begin
        var IDs := EncodePrompt(Tokenizer, Item.GetValue<string>('text'));
        Model.Reset;
        var Full := Model.Forward(IDs);
        var Stream := TFileStream.Create(TPath.Combine(OutDir, Format('logits_%d.f32', [N])), fmCreate);
        try
          Stream.WriteBuffer(Full[0], Length(Full) * SizeOf(Single));
        finally
          Stream.Free;
        end;

        // Greedy over the tokenizer's IDs; padded rows are never sampled.
        Model.Reset;
        var Logits := Model.Forward(IDs, True);
        if not CompareMem(@Logits[0], @Full[Length(Full) - Model.VocabSize], Model.VocabSize * SizeOf(Single)) then
          raise Exception.Create('Last-row logits differ from the full forward pass');
        var Greedy := TList<Integer>.Create;
        try
          while Greedy.Count < Limit do
          begin
            var ID := Argmax(Logits, Tokenizer.VocabSize);
            Greedy.Add(ID);
            if Model.IsStopToken(ID) or (Greedy.Count = Limit) then Break;
            Logits := Model.Forward([ID], True);
          end;
          var Row := TJSONObject.Create;
          Prompts.AddElement(Row);
          Row.AddPair('input_ids', IdArray(IDs));
          Row.AddPair('greedy_ids', IdArray(Greedy.ToArray));
          Row.AddPair('greedy_text', Tokenizer.Decode(Greedy.ToArray));
        finally
          Greedy.Free;
        end;
        Inc(N);
      end;
    finally
      Model.Free;
    end;
    TFile.WriteAllText(TPath.Combine(OutDir, 'results.json'), Results.ToJSON, TEncoding.UTF8);
  finally
    Results.Free;
    Reference.Free;
  end;
end;

begin
  try
    Run;
  except
    on E: Exception do
    begin
      Writeln(ErrOutput, E.ClassName, ': ', E.Message);
      ExitCode := 1;
    end;
  end;
end.
