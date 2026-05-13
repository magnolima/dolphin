{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.
  
	Safetensors I/O for PascalGPT

	Features:
  - Load SafeTensor files (metadata + weights)
  - Callback-based architecture for flexible model loading

	# PascalGPT.IO.SafeTensors  v0.2

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)
	=============================================================================== }
unit PascalGPT.IO.SafeTensors;

interface

uses
  System.SysUtils,
  System.Classes,
  System.JSON,
  System.Generics.Collections,
  System.Math,
  Matrix,
  PascalGPT.Types,
  PascalGPT.FP16Matrix;

type
  TSafeTensorInfo = record
    Name: string;
    DType: string;
    Shape: TArray<Integer>;
    DataOffsets: TArray<Int64>;
  end;

  // Callback signature: Name, Metadata, Raw Bytes
  TTensorLoadCallback = reference to procedure(const Name: string; const Info: TSafeTensorInfo; const Data: TBytes);

  TSafeTensorLoader = class
  private
    FFileName: string;
    FHeaderLen: UInt64;
    FDataStart: Int64;
    FTensors: TDictionary<string, TSafeTensorInfo>;
    FMetadata: TJSONObject; 
    FOnTensorLoaded: TTensorLoadCallback;
    procedure ReadHeader(Stream: TFileStream);
    procedure LoadWeights(Stream: TFileStream);
  public
    constructor Create(const AFileName: string);
    destructor Destroy; override;
    procedure Execute;
    
    // Helpers for consumers to convert raw bytes
    class function CastBytesToDoubleMatrix(const Bytes: TBytes; const Shape: TArray<Integer>; DType: string): TDoubleMatrix; static;
    class function CastBytesToFP16Matrix(const Bytes: TBytes; const Shape: TArray<Integer>; DType: string): TFP16Matrix; static;

    property Metadata: TJSONObject read FMetadata;
    property OnTensorLoaded: TTensorLoadCallback read FOnTensorLoaded write FOnTensorLoaded;
  end;

implementation

{ TSafeTensorLoader }

constructor TSafeTensorLoader.Create(const AFileName: string);
begin
  inherited Create;
  FFileName := AFileName;
  FTensors := TDictionary<string, TSafeTensorInfo>.Create;
  FMetadata := nil;
end;

destructor TSafeTensorLoader.Destroy;
begin
  FTensors.Free;
  FMetadata.Free;
  inherited;
end;

procedure TSafeTensorLoader.Execute;
var
  Stream: TFileStream;
begin
  if not FileExists(FFileName) then
    raise Exception.CreateFmt('Safetensors file not found: %s', [FFileName]);

  Stream := TFileStream.Create(FFileName, fmOpenRead or fmShareDenyWrite);
  try
    ReadHeader(Stream);
    LoadWeights(Stream);
  finally
    Stream.Free;
  end;
end;

procedure TSafeTensorLoader.ReadHeader(Stream: TFileStream);
var
  HeaderBytes: TBytes;
  JSONRoot: TJSONObject;
  Pair: TJSONPair;
  TensorObj: TJSONObject;
  Info: TSafeTensorInfo;
  ShapeArr, OffsetsArr: TJSONArray;
  i: Integer;
begin
  // 1. Read Int64 header length
  Stream.ReadBuffer(FHeaderLen, SizeOf(UInt64));
  FDataStart := SizeOf(UInt64) + FHeaderLen;

  // 2. Read JSON Header
  SetLength(HeaderBytes, FHeaderLen);
  Stream.ReadBuffer(HeaderBytes[0], FHeaderLen);

  JSONRoot := TJSONObject.ParseJSONValue(HeaderBytes, 0) as TJSONObject;
  try
    if JSONRoot = nil then
      raise Exception.Create('Invalid JSON header in safetensors file');

    for i := 0 to JSONRoot.Count - 1 do
    begin
      Pair := JSONRoot.Pairs[i];
      if Pair.JsonString.Value = '__metadata__' then
      begin
        FMetadata := Pair.JsonValue.Clone as TJSONObject;
        Continue;
      end;

      if Pair.JsonValue is TJSONObject then
      begin
        TensorObj := Pair.JsonValue as TJSONObject;
        Info.Name := Pair.JsonString.Value;
        Info.DType := TensorObj.GetValue('dtype').Value;
        
        // Parse Shape
        ShapeArr := TensorObj.GetValue('shape') as TJSONArray;
        SetLength(Info.Shape, ShapeArr.Count);
        for var k := 0 to ShapeArr.Count - 1 do
          Info.Shape[k] := (ShapeArr.Items[k] as TJSONNumber).AsInt;

        // Parse Offsets
        OffsetsArr := TensorObj.GetValue('data_offsets') as TJSONArray;
        SetLength(Info.DataOffsets, 2);
        Info.DataOffsets[0] := (OffsetsArr.Items[0] as TJSONNumber).AsInt64;
        Info.DataOffsets[1] := (OffsetsArr.Items[1] as TJSONNumber).AsInt64;

        FTensors.Add(Info.Name, Info);
      end;
    end;
  finally
    JSONRoot.Free;
  end;
end;

procedure TSafeTensorLoader.LoadWeights(Stream: TFileStream);
var
  Pair: TPair<string, TSafeTensorInfo>;
  Info: TSafeTensorInfo;
  Buffer: TBytes;
  Len: Int64;
begin
  if not Assigned(FOnTensorLoaded) then Exit;

  for Pair in FTensors do
  begin
    Info := Pair.Value;
    Stream.Position := FDataStart + Info.DataOffsets[0];
    Len := Info.DataOffsets[1] - Info.DataOffsets[0];
    
    // Safety check
    if Len < 0 then 
       raise Exception.CreateFmt('Invalid tensor length for %s', [Info.Name]);

    SetLength(Buffer, Len);
    if Len > 0 then
      Stream.ReadBuffer(Buffer[0], Len);

    FOnTensorLoaded(Info.Name, Info, Buffer);
  end;
end;

class function TSafeTensorLoader.CastBytesToDoubleMatrix(const Bytes: TBytes; const Shape: TArray<Integer>; DType: string): TDoubleMatrix;
var
  H, W: Integer;
  P: PByte;
  SingleVal: Single;
begin
  if Length(Shape) = 2 then
  begin
    H := Shape[0];
    W := Shape[1];
  end
  else if Length(Shape) = 1 then
  begin
    H := 1;
    W := Shape[0];
  end
  else
    raise Exception.Create('Unsupported shape dim');

  // MrMath Create(Cols, Rows) -> (Width, Height)
  Result := TDoubleMatrix.Create(W, H); 
  
  P := @Bytes[0];
  
  // Safetensors is Row-Major. MrMath TDoubleMatrix is internal array. 
  // We fill it row by row. TDoubleMatrix[x,y] handles mapping.
  if DType = 'F32' then
  begin
     for var r := 0 to H - 1 do
       for var c := 0 to W - 1 do
       begin
         Move(P^, SingleVal, SizeOf(Single));
         Inc(P, SizeOf(Single));
         Result[c, r] := SingleVal; 
       end;
  end
  else if DType = 'F64' then
  begin
     for var r := 0 to H - 1 do
       for var c := 0 to W - 1 do
       begin
         Result[c, r] := PDouble(P)^;
         Inc(P, SizeOf(Double));
       end;
  end
  else
     raise Exception.CreateFmt('Unsupported DType "%s" for Double conversion', [DType]);
end;

class function TSafeTensorLoader.CastBytesToFP16Matrix(const Bytes: TBytes; const Shape: TArray<Integer>; DType: string): TFP16Matrix;
var
  H, W: Integer;
  P: PByte;
  SingleVal: Single;
  HalfVal: THalf;
begin
  if Length(Shape) = 2 then
  begin
    H := Shape[0];
    W := Shape[1];
  end
  else if Length(Shape) = 1 then
  begin
    H := 1;
    W := Shape[0];
  end
  else
    raise Exception.Create('Unsupported shape dim');

  Result := TFP16Matrix.Create(W, H); 
  P := @Bytes[0];
  
  if DType = 'F32' then
  begin
     for var r := 0 to H - 1 do
       for var c := 0 to W - 1 do
       begin
         Move(P^, SingleVal, SizeOf(Single));
         Inc(P, SizeOf(Single)); // 4 bytes
         Result[c, r] := SingleVal; // Implicit conversion Float -> Half?
         // TFP16Matrix[c,r] := Single assigns via setter which handles conversion
       end;
  end
  else if DType = 'F16' then
  begin
			// PascalGPT.FP16Matrix uses PWord (FData).
			for var r := 0 to H - 1 do
			 for var c := 0 to W - 1 do
			 begin
				 Move(P^, HalfVal, SizeOf(THalf));
				 Inc(P, SizeOf(THalf)); // 2 bytes
         Result[c, r] := Single(HalfVal);
       end;
  end
  else
     raise Exception.CreateFmt('Unsupported DType "%s" for FP16 conversion', [DType]);
end;

end.
