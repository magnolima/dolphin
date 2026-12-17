program pascalgpt.runner;

{$APPTYPE CONSOLE}

uses
  System.SysUtils, System.IOUtils, System.Math,
  PascalGPT.Inference.Model, PascalGPT.Inference.Tokenizer,
  PascalGPT.Inference.Sampler, PascalGPT.Inference.GGUF, RunnerConsole;

type
  TOptions = record
    ModelPath, Prompt: string;
    Infer, ShowIDs, Chat: Boolean;
    SystemText: string;
    MaxTokens: Integer;
    Sampling: TSamplingParams;
  end;

procedure Help;
begin
  WriteMessage(
    'Dolphin CUDA runner (Dolphin, Hugging Face GPT-2, Qwen2 and SmolLM2)' + sLineBreak +
    '  runner --model <folder | file.safetensors | Qwen2-Q8_0.gguf>' + sLineBreak +
    '  runner infer --model <path> --prompt "Hello World" [options]' + sLineBreak +
    'Default: independent completions. Enter exit or quit to leave.' + sLineBreak +
    '  --chat                 Qwen2.5 GGUF conversation, /reset clears history' + sLineBreak +
    '  --system TEXT          Override the GGUF chat system message' + sLineBreak +
    '  --greedy               Choose the highest logit (temperature 0)' + sLineBreak +
    '  --temperature T        Default 0.8' + sLineBreak +
    '  --top-k K              Default 50, 0 keeps the full vocabulary' + sLineBreak +
    '  --top-p P              Default 0.9, 1 disables nucleus filtering' + sLineBreak +
    '  --repeat-penalty P     Default 1 (off), applied once per recent ID' + sLineBreak +
    '  --repeat-last-n N      Recent tokens to consider (default 64)' + sLineBreak +
    '  --seed N               Reproducible nonnegative seed per prompt' + sLineBreak +
    '  --max-tokens N         Generation limit (default 100)' + sLineBreak +
    '  --show-ids             Report sampled IDs on stderr, including EOS' + sLineBreak,
    False);
end;

function ParseOptions: TOptions;
var
  Index: Integer;
  Option: string;

  function Value: string;
  begin
    Inc(Index);
    if Index > ParamCount then
      raise EArgumentException.Create('Missing value for ' + Option);
    Result := ParamStr(Index);
  end;

  function Number: Double;
  begin
    if not TryStrToFloat(Value, Result, TFormatSettings.Invariant) then
      raise EArgumentException.Create('Invalid number for ' + Option);
  end;

  function Count: Integer;
  begin
    if not TryStrToInt(Value, Result) or (Result < 0) then
      raise EArgumentException.Create('Expected a nonnegative integer for ' + Option);
  end;

begin
  Result := Default(TOptions);
  Result.MaxTokens := 100;
  Result.Sampling := TSamplingParams.Defaults;
  Randomize;
  Result.Sampling.Seed := Random(MaxInt);
  var Greedy := False;
  Index := 1;
  while Index <= ParamCount do
  begin
    Option := LowerCase(ParamStr(Index));
    if Option = 'infer' then Result.Infer := True
    else if Option = '--model' then Result.ModelPath := Value
    else if Option = '--chat' then Result.Chat := True
    else if Option = '--system' then Result.SystemText := Value
    else if Option = '--prompt' then Result.Prompt := Value
    else if Option = '--greedy' then Greedy := True
    else if Option = '--show-ids' then Result.ShowIDs := True
    else if Option = '--seed' then Result.Sampling.Seed := Count
    else if Option = '--max-tokens' then Result.MaxTokens := Count
    else if (Option = '--temp') or (Option = '--temperature') then Result.Sampling.Temperature := Number
    else if (Option = '--topk') or (Option = '--top-k') then Result.Sampling.TopK := Count
    else if (Option = '--topp') or (Option = '--top-p') then Result.Sampling.TopP := Number
    else if Option = '--repeat-penalty' then Result.Sampling.RepeatPenalty := Number
    else if Option = '--repeat-last-n' then Result.Sampling.RepeatLastN := Count
    else raise EArgumentException.Create('Unknown option: ' + Option);
    Inc(Index);
  end;
  if Result.ModelPath = '' then
    raise EArgumentException.Create('Specify --model <folder, SafeTensors or GGUF file>');
  if Result.Chat and not Result.ModelPath.EndsWith('.gguf', True) then
    raise EArgumentException.Create('--chat requires a Qwen2.5 GGUF');
  if (Result.SystemText <> '') and not Result.Chat then
    raise EArgumentException.Create('--system requires --chat');
  if Result.Infer and (Result.Prompt = '') then
    raise EArgumentException.Create('infer requires a nonempty --prompt');
  if not Result.Infer and (Result.Prompt <> '') then
    raise EArgumentException.Create('Use infer with --prompt');
  if Result.MaxTokens = 0 then
    raise EArgumentException.Create('--max-tokens must be positive');
  Result.Sampling.Validate;
  if Greedy then Result.Sampling.Temperature := 0;
end;

procedure Complete(Model: TInferenceModel; const Tokenizer: IInferenceTokenizer;
  const Options: TOptions; const Prompt: string; var Conversation: TArray<Integer>);
var
  Stream: TTokenStream;
  Logits: TArray<Single>;
begin
  var Text := Prompt;
  if Options.Chat then
  begin
    if Prompt.Contains('<|im_start|>') or Prompt.Contains('<|im_end|>') then
      raise EArgumentException.Create('Chat messages cannot contain ChatML delimiters');
    Text := '<|im_start|>user'#10 + Prompt + '<|im_end|>'#10'<|im_start|>assistant'#10;
    if Length(Conversation) = 0 then
      Text := '<|im_start|>system'#10 + Options.SystemText + '<|im_end|>'#10 + Text;
  end
  else Model.Reset;
  var Reused := Model.Position;
  var History := Conversation + EncodePrompt(Tokenizer, Text);
  var InputCount := Integer(Length(History));
  if InputCount = 0 then
    raise EArgumentException.Create('Expected a nonempty prompt after normalization');
  if InputCount > Model.ContextLength then
    raise EArgumentException.CreateFmt('Prompt has %d tokens, context limit is %d',
      [InputCount, Model.ContextLength]);

  var Sampler := TSampler.Create(Options.Sampling);
  var Available := Model.ContextLength - InputCount;
  var Limit := Min(Options.MaxTokens, Available);
  var Reason := 'max-tokens';
  if Limit = Available then Reason := 'context';
  if Limit > 0 then
    Logits := Model.Forward(Copy(History, Reused, InputCount - Reused), True);
  SetLength(History, InputCount + Limit);
  var Generated := 0;
  while Generated < Limit do
  begin
    // Padded output heads may include trailing rows with no token ID.
    if Length(Logits) > Tokenizer.VocabSize then SetLength(Logits, Tokenizer.VocabSize);
    var ID := Sampler.Sample(Logits, History, InputCount + Generated);
    History[InputCount + Generated] := ID;
    Inc(Generated);
    if Model.IsStopToken(ID) then
    begin
      Reason := 'eos';
      Break;
    end;
    Stream.Append(Tokenizer.DecodeToken(ID));
    if Generated < Limit then
      Logits := Model.Forward([ID], True);
  end;
  Stream.Finish;
  if Options.Chat and (Generated > 0) then
  begin
    // The last sampled token is pending, since no further forward pass was
    // needed. Supply it with the next turn, replacing EOS with ChatML's close.
    Conversation := Copy(History, 0, InputCount + Generated - Ord(Reason = 'eos')) +
      Tokenizer.Encode('<|im_end|>'#10);
    WriteMessage(Format('reused=%d', [Reused]) + sLineBreak);
  end;
  if Options.ShowIDs then
  begin
    var Trace := 'ids';
    for var I := InputCount to InputCount + Generated - 1 do
      Trace := Trace + ' ' + IntToStr(History[I]);
    WriteMessage(Trace + sLineBreak);
  end;
  WriteMessage(Format('stop=%s prompt=%d generated=%d seed=%d',
    [Reason, InputCount, Generated, Options.Sampling.Seed]) + sLineBreak);
end;

procedure Run;
var
  Tokenizer: IInferenceTokenizer;
  Prompt: string;
  Conversation: TArray<Integer>;
begin
  if (ParamCount = 0) or SameText(ParamStr(1), '--help') or SameText(ParamStr(1), '-h') then
  begin
    Help;
    Exit;
  end;
  var Options := ParseOptions;
  var Folder := ExpandFileName(Options.ModelPath);
  if not DirectoryExists(Folder) then
  begin
    if not FileExists(Folder) then
      raise EArgumentException.Create('Model path not found: ' + Folder);
    if not (Folder.EndsWith('.safetensors', True) or Folder.EndsWith('.safetensors.index.json', True)
      or Folder.EndsWith('.gguf', True)) then
      raise EArgumentException.Create('Expected SafeTensors or GGUF');
    Folder := ExtractFilePath(Folder);
  end;
  if Options.Chat then
  begin
    var GG := TQwenGGUF.Create(Options.ModelPath);
    try
      var DefaultSystem := GG.ChatSystem;
      if Options.SystemText = '' then Options.SystemText := DefaultSystem;
    finally
      GG.Free;
    end;
  end;
  var ModelClass := ModelClassFor(Options.ModelPath);
  if Options.ModelPath.EndsWith('.gguf', True) then Tokenizer := ModelClass.Tokenizer(Options.ModelPath)
  else Tokenizer := ModelClass.Tokenizer(TPath.Combine(Folder, 'tokenizer.json'));
  var PTX := TPath.Combine(ExtractFilePath(ParamStr(0)), 'PascalGPT_Inference.ptx');
  var Model := ModelClass.Create(Options.ModelPath, PTX, Tokenizer.VocabSize);
  try
    if (Model.BosID < 0) or (Model.EosID < 0) then
      raise EArgumentException.Create('config.json requires bos_token_id and eos_token_id');
    if not Model.SupportsCache then
      raise EArgumentException.Create('Completion requires causal attention');
    if Options.Infer then
      Complete(Model, Tokenizer, Options, Options.Prompt, Conversation)
    else
    begin
      var Input := TPromptReader.Create;
      try
        if Options.Chat then WriteMessage('Chat. /reset clears history. Type quit to leave.' + sLineBreak)
        else WriteMessage('Dolphin completion. Type exit or quit to leave.' + sLineBreak);
        while Input.ReadPrompt(Prompt) do
        begin
          if SameText(Prompt.Trim, 'exit') or SameText(Prompt.Trim, 'quit') then Break;
          if Prompt = '' then Continue;
          try
            if Options.Chat and SameText(Prompt.Trim, '/reset') then
            begin
              Model.Reset;
              Conversation := nil;
              Continue;
            end;
            Complete(Model, Tokenizer, Options, Prompt, Conversation);
          except
            on E: EArgumentException do WriteMessage(E.Message + sLineBreak);
            on E: EConvertError do WriteMessage(E.Message + sLineBreak);
          end;
        end;
      finally
        Input.Free;
      end;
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
      ExitCode := 1;
      WriteMessage('Error: ' + E.Message + sLineBreak);
    end;
  end;
end.
