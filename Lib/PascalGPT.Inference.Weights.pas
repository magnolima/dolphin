unit PascalGPT.Inference.Weights;

{ Win64, little endian. All tensor and metadata views borrow their storage from
  the store. Keep it alive until the last GPU upload has completed. }

interface

uses
  Winapi.Windows, System.SysUtils, System.Classes, System.Generics.Collections;

type
  EWeightFormat = class(Exception);

  TWeightFile = class
  private
    FStream: TFileStream;
    FMapping: THandle;
    FBase: PByte;
    FSize: Int64;
  public
    constructor Create(const FileName: string);
    destructor Destroy; override;
    function Slice(Offset, ByteCount: Int64): PByte;
    property Size: Int64 read FSize;
  end;

  TTensorView = record
    Name, DType: string;
    // File order: SafeTensors is row-major (slowest axis first), GGUF
    // starts with the fastest axis (ne[0]). Bind dimensions by format.
    Shape: TArray<Int64>;
    Offset, ByteSize: Int64; // Absolute byte offset in the owning file.
    Data: PByte;
    procedure ComputeSize(BlockElements, BlockBytes: Integer);
  end;

  TTensorStore = class abstract
  private
    FFiles: TObjectList<TWeightFile>;
    FTensors: TDictionary<string, TTensorView>;
  protected
    function Map(const FileName: string): TWeightFile;
    procedure RegisterFile(FileMap: TWeightFile; Views: TList<TTensorView>;
      DataStart: Int64; PackedData: Boolean);
  public
    constructor Create;
    destructor Destroy; override;
    function Names: TArray<string>;
    function Contains(const Name: string): Boolean;
    function Tensor(const Name: string): TTensorView;
  end;

implementation

uses
  System.Generics.Defaults;

constructor TWeightFile.Create(const FileName: string);
begin
  inherited Create;
  FStream := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
  FSize := FStream.Size;
  if FSize = 0 then
    raise EWeightFormat.Create('Empty weight file: ' + FileName);
  FMapping := CreateFileMapping(FStream.Handle, nil, PAGE_READONLY, 0, 0, nil);
  if FMapping = 0 then
    RaiseLastOSError;
  FBase := MapViewOfFile(FMapping, FILE_MAP_READ, 0, 0, 0);
  if FBase = nil then
    RaiseLastOSError;
end;

destructor TWeightFile.Destroy;
begin
  if FBase <> nil then
    UnmapViewOfFile(FBase);
  if FMapping <> 0 then
    CloseHandle(FMapping);
  FStream.Free;
  inherited;
end;

function TWeightFile.Slice(Offset, ByteCount: Int64): PByte;
begin
  if (Offset < 0) or (Offset > FSize) or (ByteCount < 0) or (ByteCount > FSize - Offset) then
    raise EWeightFormat.CreateFmt('Truncated file or invalid range in %s at %d (%d bytes)',
      [FStream.FileName, Offset, ByteCount]);
  Result := FBase + Offset;
end;

procedure TTensorView.ComputeSize(BlockElements, BlockBytes: Integer);
var
  I: Integer;
  Dim: Int64;
begin
  ByteSize := BlockBytes;
  for I := 0 to High(Shape) do
  begin
    Dim := Shape[I];
    if Dim < 0 then
      raise EWeightFormat.Create('Negative dimension: ' + Name);
    if I = 0 then
    begin
      if Dim mod BlockElements <> 0 then
        raise EWeightFormat.Create('Incomplete quantization block in ' + Name);
      Dim := Dim div BlockElements;
    end;
    if (Dim > 0) and (ByteSize > High(Int64) div Dim) then
      raise EWeightFormat.Create('Tensor size overflow: ' + Name);
    ByteSize := ByteSize * Dim;
  end;
end;

constructor TTensorStore.Create;
begin
  inherited;
  FFiles := TObjectList<TWeightFile>.Create;
  FTensors := TDictionary<string, TTensorView>.Create;
end;

destructor TTensorStore.Destroy;
begin
  FTensors.Free;
  FFiles.Free;
  inherited;
end;

function TTensorStore.Map(const FileName: string): TWeightFile;
begin
  Result := TWeightFile.Create(FileName);
  FFiles.Add(Result);
end;

procedure TTensorStore.RegisterFile(FileMap: TWeightFile; Views: TList<TTensorView>;
  DataStart: Int64; PackedData: Boolean);
var
  View: TTensorView;
  NextOffset: Int64;
begin
  // Offsets in both formats start at the data section. Check each range
  // before adding DataStart. Empty tensors precede data at the same offset.
  FileMap.Slice(DataStart, 0);
  Views.Sort(TComparer<TTensorView>.Construct(
    function(const Left, Right: TTensorView): Integer
    begin
      if Left.Offset < Right.Offset then Exit(-1);
      if Left.Offset > Right.Offset then Exit(1);
      if Left.ByteSize < Right.ByteSize then Exit(-1);
      if Left.ByteSize > Right.ByteSize then Exit(1);
      Result := 0;
    end));
  NextOffset := 0;
  for View in Views do
  begin
    if (View.Offset < NextOffset) or (View.Offset > FileMap.Size - DataStart)
      or (PackedData and (View.Offset <> NextOffset)) then
      raise EWeightFormat.Create('Overlapping or invalid offset for ' + View.Name);
    if FTensors.ContainsKey(View.Name) then
      raise EWeightFormat.Create('Duplicate tensor: ' + View.Name);
    var Mapped := View;
    Mapped.Offset := DataStart + View.Offset;
    Mapped.Data := FileMap.Slice(Mapped.Offset, View.ByteSize);
    FTensors.Add(View.Name, Mapped);
    NextOffset := View.Offset + View.ByteSize;
  end;
  if PackedData and (NextOffset <> FileMap.Size - DataStart) then
    raise EWeightFormat.Create('Unclaimed SafeTensors data');
end;

function TTensorStore.Names: TArray<string>;
begin
  Result := FTensors.Keys.ToArray;
  TArray.Sort<string>(Result);
end;

function TTensorStore.Contains(const Name: string): Boolean;
begin
  Result := FTensors.ContainsKey(Name);
end;

function TTensorStore.Tensor(const Name: string): TTensorView;
begin
  if not FTensors.TryGetValue(Name, Result) then
    raise EWeightFormat.Create('Missing tensor: ' + Name);
end;

end.
