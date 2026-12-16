program reader_probe;

{$APPTYPE CONSOLE}

uses
  System.SysUtils, System.Classes, System.Hash,
  PascalGPT.Inference.Weights, PascalGPT.IO.GGUF, PascalGPT.IO.SafeTensors.Mapped;

type
  TDumpMode = (dmHash, dmHeaderOnly, dmRaw);

  TProbe = class(TFileStream)
  private
    procedure Number(Value: Int64);
    procedure TextValue(const Value: string);
    procedure Metadata(GGUF: TGGUFFile);
  public
    procedure Dump(Store: TTensorStore; Mode: TDumpMode);
  end;

procedure TProbe.Number(Value: Int64);
begin
  WriteBuffer(Value, SizeOf(Value));
end;

procedure TProbe.TextValue(const Value: string);
begin
  var Bytes := TEncoding.UTF8.GetBytes(Value);
  Number(Length(Bytes));
  if Length(Bytes) > 0 then
    WriteBuffer(Bytes[0], Length(Bytes));
end;

procedure TProbe.Metadata(GGUF: TGGUFFile);
begin
  Number(GGUF.Version);
  Number(GGUF.Alignment);
  var Keys := GGUF.Keys;
  Number(Length(Keys));
  for var Key in Keys do
  begin
    var Field := GGUF.Field(Key);
    TextValue(Key);
    Number(Ord(Field.Kind));
    Number(Ord(Field.ElementKind));
    Number(Field.Count);
    if Field.ElementKind = gvString then
    begin
      for var Value in Field.Strings do
        TextValue(Value);
    end
    else
    begin
      Number(Field.ByteSize);
      if Field.ByteSize > 0 then
        WriteBuffer(Field.Numbers^, Field.ByteSize);
    end;
  end;
end;

procedure TProbe.Dump(Store: TTensorStore; Mode: TDumpMode);
begin
  if Store is TGGUFFile then
    Metadata(TGGUFFile(Store));
  var Names := Store.Names;
  Number(Length(Names));
  for var Name in Names do
  begin
    var View := Store.Tensor(Name);
    TextValue(View.Name);
    TextValue(View.DType);
    Number(Length(View.Shape));
    for var Dim in View.Shape do
      Number(Dim);
    Number(View.Offset);
    Number(View.ByteSize);
    if Mode = dmHeaderOnly then
      Continue;
    var Hash := THashSHA2.Create;
    var Remaining := View.ByteSize;
    var Data := View.Data;
    while Remaining > 0 do
    begin
      var Chunk := Remaining;
      if Chunk > 1048576 then
        Chunk := 1048576;
      if Mode = dmRaw then
        WriteBuffer(Data^, Chunk)
      else
        Hash.Update(Data^, Chunk);
      Inc(Data, Chunk);
      Dec(Remaining, Chunk);
    end;
    if Mode = dmHash then
      TextValue(Hash.HashAsString);
  end;
end;

procedure Run;
var
  Store: TTensorStore;
  Mode: TDumpMode;
begin
  if ParamCount = 2 then
    Mode := dmHash
  else if (ParamCount = 3) and (ParamStr(3) = '--header-only') then
    Mode := dmHeaderOnly
  else if (ParamCount = 3) and (ParamStr(3) = '--raw') then
    Mode := dmRaw
  else
    raise Exception.Create('Usage: reader_probe <model> <dump> [--header-only | --raw]');
  if ParamStr(1).EndsWith('.gguf', True) then
    Store := TGGUFFile.Create(ParamStr(1))
  else
    Store := TMappedSafeTensors.Create(ParamStr(1));
  try
    var Probe := TProbe.Create(ParamStr(2), fmCreate);
    try
      Probe.Dump(Store, Mode);
    finally
      Probe.Free;
    end;
  finally
    Store.Free;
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
