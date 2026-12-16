unit PascalGPT.IO.GGUF;

{ Little-endian GGUF v2/v3, adapted from VectaLM.GGUF. Keep numeric
  metadata mapped, decode strings as UTF-8, and validate every span. }

interface

uses
  System.SysUtils, System.Generics.Collections, PascalGPT.Inference.Weights;

type
  TGGUFKind = (gvUInt8, gvInt8, gvUInt16, gvInt16, gvUInt32, gvInt32,
    gvFloat32, gvBool, gvString, gvArray, gvUInt64, gvInt64, gvFloat64);

  TGGUFField = record
    Kind, ElementKind: TGGUFKind; // Equal for scalars.
    Count: Int64;
    Strings: TArray<string>; // Scalar strings have one entry.
    Numbers: PByte;
    ByteSize: Int64; // Numeric payload only.
  end;

  TGGUFFile = class(TTensorStore)
  private
    FFile: TWeightFile;
    FPosition: Int64;
    FVersion, FAlignment: Cardinal;
    FFields: TDictionary<string, TGGUFField>;
    function Take(Count: Int64): PByte;
    function ReadU32: Cardinal;
    function ReadSize: Int64;
    function ReadString: string;
    function ReadKind: TGGUFKind;
    function ReadField: TGGUFField;
    function ReadTensor: TTensorView;
    procedure Parse;
  public
    constructor Create(const FileName: string);
    destructor Destroy; override;
    function Keys: TArray<string>;
    function Field(const Key: string): TGGUFField;
    property Version: Cardinal read FVersion;
    property Alignment: Cardinal read FAlignment;
  end;

implementation

const
  GGUFMagic = $46554747;
  ScalarBytes: array[TGGUFKind] of Integer = (1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8);

constructor TGGUFFile.Create(const FileName: string);
begin
  inherited Create;
  FFields := TDictionary<string, TGGUFField>.Create;
  FFile := Map(FileName);
  Parse;
end;

destructor TGGUFFile.Destroy;
begin
  FFields.Free;
  inherited;
end;

function TGGUFFile.Keys: TArray<string>;
begin
  Result := FFields.Keys.ToArray;
  TArray.Sort<string>(Result);
end;

function TGGUFFile.Field(const Key: string): TGGUFField;
begin
  if not FFields.TryGetValue(Key, Result) then
    raise EWeightFormat.Create('Missing GGUF field: ' + Key);
end;

function TGGUFFile.Take(Count: Int64): PByte;
begin
  Result := FFile.Slice(FPosition, Count);
  Inc(FPosition, Count);
end;

function TGGUFFile.ReadU32: Cardinal;
begin
  Result := PCardinal(Take(4))^;
end;

function TGGUFFile.ReadSize: Int64;
begin
  Result := PInt64(Take(8))^;
  if Result < 0 then
    raise EWeightFormat.Create('GGUF size exceeds signed 64-bit range');
end;

function TGGUFFile.ReadString: string;
var
  Bytes: UTF8String;
begin
  var Count := ReadSize;
  if Count > MaxInt then
    raise EWeightFormat.Create('GGUF string too long');
  SetString(Bytes, PAnsiChar(Take(Count)), Integer(Count));
  Result := string(Bytes);
end;

function TGGUFFile.ReadKind: TGGUFKind;
begin
  var ID := ReadU32;
  if ID > Cardinal(High(TGGUFKind)) then
    raise EWeightFormat.CreateFmt('Unsupported GGUF metadata type %d', [ID]);
  Result := TGGUFKind(ID);
end;

function TGGUFFile.ReadField: TGGUFField;
begin
  Result := Default(TGGUFField);
  Result.Kind := ReadKind;
  Result.ElementKind := Result.Kind;
  Result.Count := 1;
  if Result.Kind = gvArray then
  begin
    Result.ElementKind := ReadKind;
    if Result.ElementKind = gvArray then
      raise EWeightFormat.Create('Nested GGUF metadata arrays are unsupported');
    Result.Count := ReadSize;
  end;
  if Result.ElementKind = gvString then
  begin
    if (Result.Count > MaxInt) or (Result.Count > (FFile.Size - FPosition) div 8) then
      raise EWeightFormat.Create('Invalid GGUF string count');
    SetLength(Result.Strings, Result.Count);
    for var I := 0 to High(Result.Strings) do
      Result.Strings[I] := ReadString;
  end
  else
  begin
    var Width := ScalarBytes[Result.ElementKind];
    if Result.Count > (FFile.Size - FPosition) div Width then
      raise EWeightFormat.Create('Truncated GGUF numeric metadata');
    Result.ByteSize := Result.Count * Width;
    Result.Numbers := Take(Result.ByteSize);
  end;
end;

procedure SetLayout(var View: TTensorView; ID: Cardinal);
  procedure Layout(const Name: string; Elements, Bytes: Integer);
  begin
    View.DType := Name;
    View.ComputeSize(Elements, Bytes);
  end;
begin
  // GGML block sizes include scales and other per-block data.
  case ID of
     0: Layout('F32', 1, 4);
     1: Layout('F16', 1, 2);
     2: Layout('Q4_0', 32, 18);
     3: Layout('Q4_1', 32, 20);
     6: Layout('Q5_0', 32, 22);
     7: Layout('Q5_1', 32, 24);
     8: Layout('Q8_0', 32, 34);
     9: Layout('Q8_1', 32, 40);
    10: Layout('Q2_K', 256, 84);
    11: Layout('Q3_K', 256, 110);
    12: Layout('Q4_K', 256, 144);
    13: Layout('Q5_K', 256, 176);
    14: Layout('Q6_K', 256, 210);
    15: Layout('Q8_K', 256, 292);
    20: Layout('IQ4_NL', 32, 18);
    23: Layout('IQ4_XS', 256, 136);
    30: Layout('BF16', 1, 2);
  else
    raise EWeightFormat.CreateFmt('Unsupported GGML type %d for %s', [ID, View.Name]);
  end;
end;

function TGGUFFile.ReadTensor: TTensorView;
begin
  Result := Default(TTensorView);
  Result.Name := ReadString;
  var Rank := ReadU32;
  if (Rank < 1) or (Rank > 4) then
    raise EWeightFormat.Create('Invalid GGUF tensor rank: ' + Result.Name);
  SetLength(Result.Shape, Rank);
  for var I := 0 to High(Result.Shape) do
  begin
    Result.Shape[I] := ReadSize;
    if Result.Shape[I] = 0 then
      raise EWeightFormat.Create('Zero GGUF dimension: ' + Result.Name);
  end;
  SetLayout(Result, ReadU32);
  Result.Offset := ReadSize;
  if Result.Offset mod FAlignment <> 0 then
    raise EWeightFormat.Create('Misaligned GGUF tensor: ' + Result.Name);
end;

procedure TGGUFFile.Parse;
var
  AlignmentField: TGGUFField;
  Views: TList<TTensorView>;
begin
  if ReadU32 <> GGUFMagic then
    raise EWeightFormat.Create('Invalid GGUF magic');
  FVersion := ReadU32;
  if (FVersion <> 2) and (FVersion <> 3) then
    raise EWeightFormat.CreateFmt('Unsupported GGUF version %d', [FVersion]);
  var TensorCount := ReadSize;
  var FieldCount := ReadSize;
  // Even an empty key needs a length, a type and at least one payload byte.
  if (FieldCount > MaxInt) or (FieldCount > (FFile.Size - FPosition) div 13) then
    raise EWeightFormat.Create('Invalid GGUF metadata count');
  for var I := 1 to Integer(FieldCount) do
  begin
    var Key := ReadString;
    if FFields.ContainsKey(Key) then
      raise EWeightFormat.Create('Duplicate GGUF metadata: ' + Key);
    FFields.Add(Key, ReadField);
  end;

  FAlignment := 32;
  if FFields.TryGetValue('general.alignment', AlignmentField) then
  begin
    if AlignmentField.Kind <> gvUInt32 then
      raise EWeightFormat.Create('Expected UINT32 general.alignment');
    FAlignment := PCardinal(AlignmentField.Numbers)^;
    if (FAlignment = 0) or ((FAlignment and (FAlignment - 1)) <> 0) then
      raise EWeightFormat.Create('GGUF alignment must be a power of two');
  end;

  if (TensorCount > MaxInt) or (TensorCount > (FFile.Size - FPosition) div 32) then
    raise EWeightFormat.Create('Invalid GGUF tensor count');
  Views := TList<TTensorView>.Create;
  try
    for var I := 1 to Integer(TensorCount) do
      Views.Add(ReadTensor);
    var Padding := (FAlignment - FPosition mod FAlignment) mod FAlignment;
    Take(Padding);
    RegisterFile(FFile, Views, FPosition, False);
  finally
    Views.Free;
  end;
end;

end.
