unit PascalGPT.IO.SafeTensors.Mapped;

{ Inference companion to PascalGPT.IO.SafeTensors. The trainer's callback
  loader materializes MrMath matrices. This reader exposes original bytes. }

interface

uses
  System.SysUtils, System.JSON, System.Generics.Collections, PascalGPT.Inference.Weights;

type
  TMappedSafeTensors = class(TTensorStore)
  private
    procedure ReadShard(const FileName: string; Expected: TDictionary<string, string> = nil);
    procedure ReadIndex(const FileName: string);
  public
    constructor Create(const FileName: string);
  end;

implementation

uses
  System.IOUtils;

const
  MaxHeaderBytes = 100000000;

function ReadObject(FileMap: TWeightFile; Offset, Count: Int64): TJSONObject;
var
  Bytes: TBytes;
  Value: TJSONValue;
begin
  if (Count <= 0) or (Count > MaxHeaderBytes) then
    raise EWeightFormat.Create('Invalid SafeTensors JSON size');
  var Source := FileMap.Slice(Offset, Count);
  SetLength(Bytes, Count);
  Move(Source^, Bytes[0], Count);
  Value := TJSONObject.ParseJSONValue(Bytes, 0);
  if not (Value is TJSONObject) then
  begin
    Value.Free;
    raise EWeightFormat.Create('Invalid SafeTensors JSON object');
  end;
  Result := TJSONObject(Value);
end;

function NonNegative(Value: TJSONValue): Int64;
begin
  if not (Value is TJSONNumber) or not TryStrToInt64(Value.Value, Result) or (Result < 0) then
    raise EWeightFormat.Create('Expected a nonnegative integer in SafeTensors header');
end;

function ParseTensor(Pair: TJSONPair): TTensorView;
var
  Shape, Offsets: TJSONArray;
  Width: Integer;
begin
  Result := Default(TTensorView);
  Result.Name := Pair.JsonString.Value;
  if not (Pair.JsonValue is TJSONObject) then
    raise EWeightFormat.Create('Expected tensor object: ' + Result.Name);
  var Obj := TJSONObject(Pair.JsonValue);
  if not (Obj.GetValue('dtype') is TJSONString) or
    not (Obj.GetValue('shape') is TJSONArray) or
    not (Obj.GetValue('data_offsets') is TJSONArray) then
    raise EWeightFormat.Create('Incomplete tensor header: ' + Result.Name);
  Result.DType := Obj.GetValue('dtype').Value;
  if Result.DType = 'F32' then
    Width := 4
  else if (Result.DType = 'F16') or (Result.DType = 'BF16') then
    Width := 2
  else
    raise EWeightFormat.Create('Unsupported SafeTensors dtype: ' + Result.DType);
  Shape := TJSONArray(Obj.GetValue('shape'));
  SetLength(Result.Shape, Shape.Count);
  for var I := 0 to Shape.Count - 1 do
    Result.Shape[I] := NonNegative(Shape.Items[I]);
  Result.ComputeSize(1, Width);
  Offsets := TJSONArray(Obj.GetValue('data_offsets'));
  if Offsets.Count <> 2 then
    raise EWeightFormat.Create('Expected two offsets for ' + Result.Name);
  Result.Offset := NonNegative(Offsets.Items[0]);
  if NonNegative(Offsets.Items[1]) - Result.Offset <> Result.ByteSize then
    raise EWeightFormat.Create('Tensor size mismatch: ' + Result.Name);
end;

procedure TMappedSafeTensors.ReadShard(const FileName: string; Expected: TDictionary<string, string>);
var
  Views: TList<TTensorView>;
  Pair: TJSONPair;
  Owner: string;
begin
  var FileMap := Map(FileName);
  var HeaderSize := PInt64(FileMap.Slice(0, 8))^;
  var Header := ReadObject(FileMap, 8, HeaderSize);
  try
    Views := TList<TTensorView>.Create;
    try
      for Pair in Header do
      begin
        var Name := Pair.JsonString.Value;
        if Name = '__metadata__' then
          Continue;
        if Assigned(Expected) then
        begin
          if not Expected.TryGetValue(Name, Owner) or (Owner <> ExtractFileName(FileName)) then
            raise EWeightFormat.Create('Unexpected tensor in ' + FileName + ': ' + Name);
          Expected.Remove(Name);
        end;
        Views.Add(ParseTensor(Pair));
      end;
      RegisterFile(FileMap, Views, 8 + HeaderSize, True);
    finally
      Views.Free;
    end;
  finally
    Header.Free;
  end;
end;

procedure TMappedSafeTensors.ReadIndex(const FileName: string);
var
  Shards: TDictionary<string, Boolean>;
  Expected: TDictionary<string, string>;
  Pair: TJSONPair;
  Shard, Name: string;
begin
  var IndexMap := Map(FileName);
  var Index := ReadObject(IndexMap, 0, IndexMap.Size);
  Shards := TDictionary<string, Boolean>.Create;
  Expected := TDictionary<string, string>.Create;
  try
    if not (Index.GetValue('weight_map') is TJSONObject) then
      raise EWeightFormat.Create('Missing SafeTensors weight_map');
    for Pair in TJSONObject(Index.GetValue('weight_map')) do
    begin
      Shard := Pair.JsonValue.Value;
      // Accept only sibling files, including on Windows (drive paths and ADS).
      if not (Pair.JsonValue is TJSONString) or not Shard.EndsWith('.safetensors')
        or (Shard.IndexOfAny(['/', '\', ':', #0]) >= 0) then
        raise EWeightFormat.Create('Invalid SafeTensors shard name: ' + Shard);
      Name := Pair.JsonString.Value;
      if Expected.ContainsKey(Name) then
        raise EWeightFormat.Create('Duplicate index entry: ' + Name);
      Expected.Add(Name, Shard);
      Shards.AddOrSetValue(Shard, True);
    end;
    if Shards.Count = 0 then
      raise EWeightFormat.Create('Empty SafeTensors weight_map');
    for Shard in Shards.Keys do
      ReadShard(TPath.Combine(ExtractFilePath(FileName), Shard), Expected);
    if Expected.Count <> 0 then
      raise EWeightFormat.Create('Missing tensor in SafeTensors shards');
  finally
    Expected.Free;
    Shards.Free;
    Index.Free;
  end;
end;

constructor TMappedSafeTensors.Create(const FileName: string);
begin
  inherited Create;
  if FileName.EndsWith('.safetensors.index.json', True) then
    ReadIndex(FileName)
  else
    ReadShard(FileName);
end;

end.
