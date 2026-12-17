program model_probe;

{$APPTYPE CONSOLE}

uses
  System.SysUtils, System.Classes, System.IOUtils, System.JSON, System.Math, System.Generics.Collections,
  PascalGPT.Inference.Model, PascalGPT.Inference.Qwen2;

procedure CheckRejected(Model: TInferenceModel; const Tokens: array of Integer);
begin
  var Before := Model.Position;
  try
    Model.Forward(Tokens);
  except
    on E: EArgumentException do
      if Model.Position = Before then Exit;
  end;
  raise Exception.Create('Invalid input accepted or cache position changed');
end;

procedure RunSequence(Model: TInferenceModel; Sequence: TJSONObject; Output, Trace: TStream);
var
  Tokens: TArray<Integer>;
begin
  var IDs := Sequence.GetValue('input_ids') as TJSONArray;
  SetLength(Tokens, IDs.Count);
  for var I := 0 to High(Tokens) do
    Tokens[I] := StrToInt(IDs.Items[I].Value);

  Model.Reset;
  CheckRejected(Model, []);
  CheckRejected(Model, [-1]);
  CheckRejected(Model, [Model.VocabSize]);
  var Last := Model.Forward(Tokens, True);
  if (Length(Last) <> Model.VocabSize) or (Model.Position <> Length(Tokens)) then
    raise Exception.Create('Wrong last-row size or cache length');
  // Causal probes emit both cached passes before the full matrix.
  for var Chunk in [1, 7] do
  begin
    if not Model.SupportsCache then Break;
    Model.Reset;
    var Start := 0;
    while Start < Length(Tokens) do
    begin
      var Count := Min(Integer(Chunk), Integer(Length(Tokens)) - Start);
      var Logits := Model.Forward(Copy(Tokens, Start, Count));
      Inc(Start, Count);
      if Model.Position <> Start then
        raise Exception.Create('Cache position mismatch');
      Output.WriteBuffer(Logits[0], Length(Logits) * SizeOf(Single));
    end;
  end;
  Model.Reset;
  if Trace <> nil then (Model as TQwen2Model).LayerTrace := Trace;
  var Full := Model.Forward(Tokens);
  if Trace <> nil then TQwen2Model(Model).LayerTrace := nil;
  if not CompareMem(@Last[0], @Full[Length(Full) - Model.VocabSize], Model.VocabSize * SizeOf(Single)) then
    raise Exception.Create('Last-row logits differ from full forward');
  Output.WriteBuffer(Full[0], Length(Full) * SizeOf(Single));
  if Model.Position <> Length(Tokens) then
    raise Exception.Create('Unexpected cache length');
  if not Model.SupportsCache or (Model.Position = Model.ContextLength) then
    CheckRejected(Model, [0]);
  if Model.SupportsCache and (Length(Tokens) > 1) then
  begin
    Model.Reset;
    Model.Forward(Copy(Tokens, 0, High(Tokens)), True);
    var Next := Model.Forward([Tokens[High(Tokens)]], True);
    if not CompareMem(@Next[0], @Last[0], Model.VocabSize * SizeOf(Single)) then
      raise Exception.Create('Last-row cache continuation differs');
  end;
end;

procedure Run;
begin
  if ParamCount <> 3 then
    raise Exception.Create('Usage: model_probe <model folder or file> <probe.json> <logits.f32>');
  var PTX := TPath.Combine(ExtractFilePath(ParamStr(0)), 'PascalGPT_Inference.ptx');
  var Model := ModelClassFor(ParamStr(1)).Create(ParamStr(1), PTX);
  try
    var Probe := TJSONObject.ParseJSONValue(TFile.ReadAllText(ParamStr(2)));
    try
      if not (Probe is TJSONObject) then
        raise Exception.Create('Invalid probe JSON');
      var Sequences := Probe.GetValue<TJSONArray>('sequences');
      var Output := TFileStream.Create(ParamStr(3), fmCreate);
      try
        var Trace: TStream := nil;
        if Probe.GetValue<Boolean>('trace_layers', False) then
          Trace := TFileStream.Create(ParamStr(3) + '.layers', fmCreate);
        try
          for var Seq in Sequences do
            RunSequence(Model, Seq as TJSONObject, Output, Trace);
        finally
          Trace.Free;
        end;
      finally
        Output.Free;
      end;
    finally
      Probe.Free;
    end;
  finally
    Model.Free;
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
