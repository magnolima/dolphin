unit PascalGPT.Inference.CUDA;

{ Win64 CUDA driver subset for inference. The trainer's PascalGPT.CUDA imports
  Matrix. Use the same driver ABI and PTX workflow without that dependency. }

interface

uses
  System.SysUtils, System.Generics.Collections;

type
  TDevicePtr = UInt64;

  TInferenceCUDA = class
  private
    FContext, FModule: Pointer;
    FAllocations: TList<TDevicePtr>;
    class procedure Check(Status: Integer; const Operation: string); static;
  public
    constructor Create(const PTXFile: string);
    destructor Destroy; override;
    procedure Enter;
    procedure Leave;
    function Kernel(const Name: AnsiString): Pointer;
    procedure Launch(Func: Pointer; X, Y, Z: Cardinal; const Args: array of Pointer);
    function Allocate(Bytes: Int64): TDevicePtr;
    procedure Release(var Address: TDevicePtr);
    procedure Upload(Dest: TDevicePtr; Source: Pointer; Bytes: Int64);
    procedure Download(Dest: Pointer; Source: TDevicePtr; Bytes: Int64);
  end;

implementation

uses
  System.IOUtils;

const
  Driver = 'nvcuda.dll';

{$WARN SYMBOL_PLATFORM OFF} // Win64 delay imports allow driver errors to reach the caller.
function cuInit(Flags: Cardinal): Integer; stdcall; external Driver delayed;
function cuDeviceGet(out Device: Integer; Index: Integer): Integer; stdcall; external Driver delayed;
function cuCtxCreate_v2(out Context: Pointer; Flags: Cardinal; Device: Integer): Integer; stdcall; external Driver delayed;
function cuCtxDestroy_v2(Context: Pointer): Integer; stdcall; external Driver delayed;
function cuCtxPushCurrent_v2(Context: Pointer): Integer; stdcall; external Driver delayed;
function cuCtxPopCurrent_v2(out Context: Pointer): Integer; stdcall; external Driver delayed;
function cuModuleLoadData(out Module: Pointer; Image: Pointer): Integer; stdcall; external Driver delayed;
function cuModuleUnload(Module: Pointer): Integer; stdcall; external Driver delayed;
function cuModuleGetFunction(out Func: Pointer; Module: Pointer; Name: PAnsiChar): Integer; stdcall; external Driver delayed;
function cuMemAlloc_v2(out Address: TDevicePtr; Bytes: NativeUInt): Integer; stdcall; external Driver delayed;
function cuMemFree_v2(Address: TDevicePtr): Integer; stdcall; external Driver delayed;
function cuMemcpyHtoD_v2(Dest: TDevicePtr; Source: Pointer; Bytes: NativeUInt): Integer; stdcall; external Driver delayed;
function cuMemcpyDtoH_v2(Dest: Pointer; Source: TDevicePtr; Bytes: NativeUInt): Integer; stdcall; external Driver delayed;
function cuLaunchKernel(Func: Pointer; GridX, GridY, GridZ, BlockX, BlockY, BlockZ,
  SharedBytes: Cardinal; Stream, Params, Extra: Pointer): Integer; stdcall; external Driver delayed;
function cuGetErrorString(Code: Integer; out Msg: PAnsiChar): Integer; stdcall; external Driver delayed;
{$WARN SYMBOL_PLATFORM DEFAULT}

class procedure TInferenceCUDA.Check(Status: Integer; const Operation: string);
var
  Msg: PAnsiChar;
begin
  if Status = 0 then Exit;
  if cuGetErrorString(Status, Msg) = 0 then
    raise Exception.CreateFmt('CUDA %s: %s (%d)', [Operation, string(Msg), Status]);
  raise Exception.CreateFmt('CUDA %s failed (%d)', [Operation, Status]);
end;

constructor TInferenceCUDA.Create(const PTXFile: string);
var
  Device: Integer;
begin
  inherited Create;
  FAllocations := TList<TDevicePtr>.Create;
  var Image := TFile.ReadAllBytes(PTXFile);
  SetLength(Image, Length(Image) + 1); // Driver expects a NUL-terminated PTX image.
  Check(cuInit(0), 'initialize driver');
  Check(cuDeviceGet(Device, 0), 'select device');
  Check(cuCtxCreate_v2(FContext, 0, Device), 'create context');
  try
    Check(cuModuleLoadData(FModule, @Image[0]), 'load ' + PTXFile);
  finally
    Leave;
  end;
end;

destructor TInferenceCUDA.Destroy;
begin
  // A failed bind may have allocated only part of a layer. Free the live
  // allocations in their owning context without masking an earlier error.
  if FContext <> nil then
  begin
    if cuCtxPushCurrent_v2(FContext) = 0 then
    begin
      for var Address in FAllocations do
        cuMemFree_v2(Address);
      if FModule <> nil then
        cuModuleUnload(FModule);
      var Popped: Pointer;
      cuCtxPopCurrent_v2(Popped);
    end;
    cuCtxDestroy_v2(FContext);
  end;
  FAllocations.Free;
  inherited;
end;

procedure TInferenceCUDA.Enter;
begin
  Check(cuCtxPushCurrent_v2(FContext), 'push context');
end;

procedure TInferenceCUDA.Leave;
var
  Context: Pointer;
begin
  Check(cuCtxPopCurrent_v2(Context), 'pop context');
end;

function TInferenceCUDA.Kernel(const Name: AnsiString): Pointer;
begin
  Check(cuModuleGetFunction(Result, FModule, PAnsiChar(Name)), 'bind ' + string(Name));
end;

procedure TInferenceCUDA.Launch(Func: Pointer; X, Y, Z: Cardinal; const Args: array of Pointer);
begin
  Check(cuLaunchKernel(Func, X, Y, Z, 128, 1, 1, 0, nil, @Args[0], nil), 'launch kernel');
end;

function TInferenceCUDA.Allocate(Bytes: Int64): TDevicePtr;
begin
  if Bytes <= 0 then
    raise EArgumentException.Create('Invalid CUDA allocation size');
  Check(cuMemAlloc_v2(Result, Bytes), 'allocate ' + IntToStr(Bytes) + ' bytes');
  FAllocations.Add(Result);
end;

procedure TInferenceCUDA.Release(var Address: TDevicePtr);
begin
  if Address = 0 then Exit;
  Check(cuMemFree_v2(Address), 'free allocation');
  FAllocations.Remove(Address);
  Address := 0;
end;

procedure TInferenceCUDA.Upload(Dest: TDevicePtr; Source: Pointer; Bytes: Int64);
begin
  Check(cuMemcpyHtoD_v2(Dest, Source, Bytes), 'upload');
end;

procedure TInferenceCUDA.Download(Dest: Pointer; Source: TDevicePtr; Bytes: Int64);
begin
  Check(cuMemcpyDtoH_v2(Dest, Source, Bytes), 'download logits');
end;

end.
