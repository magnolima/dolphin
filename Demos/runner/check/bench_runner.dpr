program bench_runner;

{$APPTYPE CONSOLE}

uses
  System.SysUtils, System.IOUtils, System.Diagnostics, System.Generics.Collections,
  PascalGPT.Inference.Model;

function Greedy(const Logits: TArray<Single>; Count: Integer): Integer;
begin
  Result := 0;
  for var I := 1 to Count - 1 do
    if Logits[I] > Logits[Result] then Result := I;
end;

procedure Measure(Model: TInferenceModel; Vocab, N: Integer; Decode: Boolean);
var
  Prompt: TArray<Integer>;
  Times: TArray<Int64>;
  Logits: TArray<Single>;
  Watch: TStopwatch;
  LastID: Integer;
begin
  SetLength(Prompt, N);
  for var I := 0 to N - 1 do Prompt[I] := 100 + ((I * 7919) mod 40000);
  LastID := -1;
  SetLength(Times, 5);
  for var Trial := 0 to 5 do
  begin
    Model.Reset;
    if Decode then
    begin
      Logits := Model.Forward(Prompt, True);
      Watch := TStopwatch.StartNew;
      // Fixed-length greedy decode. Ignore EOS to measure exactly 128 steps.
      for var Step := 1 to 128 do
        Logits := Model.Forward([Greedy(Logits, Vocab)], True);
    end
    else
    begin
      Watch := TStopwatch.StartNew;
      Logits := Model.Forward(Prompt, True);
    end;
    Watch.Stop; // Forward ends with a synchronous last-row transfer.
    if Trial > 0 then Times[Trial-1] := Watch.ElapsedTicks;
    var ID := Greedy(Logits, Vocab);
    if Trial = 0 then LastID := ID
    else if ID <> LastID then raise Exception.Create('Unstable final token');
  end;
  if Decode then Write('decode') else Write('prefill');
  Write(' ', N, ' ticks');
  for var Time in Times do Write(' ', Time);
  TArray.Sort<Int64>(Times);
  WriteLn(' median_tok_s ', (N * Double(TStopwatch.Frequency) / Times[2]):0:3, ' last_id ', LastID);
  Flush(Output);
end;

procedure Run;
begin
  if ParamCount <> 1 then raise Exception.Create('Usage: bench_runner <GGUF file or model folder>');
  var Path := ParamStr(1);
  var Source := Path;
  if DirectoryExists(Path) then Source := TPath.Combine(Path, 'tokenizer.json');
  var Kind := ModelClassFor(Path);
  var Tokenizer := Kind.Tokenizer(Source);
  var Model := Kind.Create(Path, TPath.Combine(ExtractFilePath(ParamStr(0)), 'PascalGPT_Inference.ptx'),
    Tokenizer.VocabSize);
  try
    WriteLn('model ', Path, ' frequency ', TStopwatch.Frequency);
    Flush(Output);
    Measure(Model, Tokenizer.VocabSize, 128, False);
    Measure(Model, Tokenizer.VocabSize, 128, True);
    Measure(Model, Tokenizer.VocabSize, 512, False);
    Measure(Model, Tokenizer.VocabSize, 2048, False);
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
      Writeln(ErrOutput, E.Message);
      ExitCode := 1;
    end;
  end;
end.
