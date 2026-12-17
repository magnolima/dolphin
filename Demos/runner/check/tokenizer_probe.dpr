program tokenizer_probe;

{$APPTYPE CONSOLE}

uses
  System.SysUtils, System.Classes, System.IOUtils, System.JSON, System.Generics.Collections,
  PascalGPT.Inference.Tokenizer, PascalGPT.Inference.Model;

procedure Run;
var
  Tokenizer: IInferenceTokenizer;
begin
  if (ParamCount = 3) and ParamStr(1).EndsWith('.gguf', True) then
    Tokenizer := ModelClassFor(ParamStr(1)).Tokenizer(ParamStr(1))
  else if ParamCount = 3 then
    Tokenizer := TDolphinTokenizer.Create(ParamStr(1))
  else if (ParamCount = 4) and (ParamStr(4) = 'gpt2') then
    Tokenizer := TGPT2Tokenizer.Create(ParamStr(1))
  else
    raise Exception.Create('Usage: tokenizer_probe <tokenizer.json> <texts.json> <results.json> [gpt2]');
  var Probe := TJSONObject.ParseJSONValue(TFile.ReadAllText(ParamStr(2), TEncoding.UTF8));
  try
    if not (Probe is TJSONObject) then
      raise Exception.Create('Invalid tokenizer probe JSON');
    var Results := TJSONArray.Create;
    try
      for var Item in Probe.GetValue<TJSONArray>('texts') do
      begin
        var IDs := Tokenizer.Encode(Item.GetValue<string>('text'));
        var Row := TJSONObject.Create;
        Results.AddElement(Row);
        var Tokens := TJSONArray.Create;
        Row.AddPair('ids', Tokens);
        var Bytes: TBytes := nil;
        for var ID in IDs do
        begin
          Tokens.Add(ID);
          Bytes := Bytes + Tokenizer.DecodeToken(ID);
        end;
        var Decoded := Tokenizer.Decode(IDs);
        if TEncoding.UTF8.GetString(Bytes) <> Decoded then
          raise Exception.Create('Token byte stream disagrees with full decode');
        Row.AddPair('decoded', Decoded);
      end;
      TFile.WriteAllText(ParamStr(3), Results.ToJSON, TEncoding.UTF8);
    finally
      Results.Free;
    end;
  finally
    Probe.Free;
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
