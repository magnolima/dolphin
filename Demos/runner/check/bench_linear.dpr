program bench_linear;

{$APPTYPE CONSOLE}

uses
  System.SysUtils, System.Generics.Collections, PascalGPT.IO.GGUF, PascalGPT.Inference.CUDA;

const
  Driver = 'nvcuda.dll';

function cuEventCreate(out E: Pointer; Flags: Cardinal): Integer; stdcall; external Driver;
function cuEventRecord(E, Stream: Pointer): Integer; stdcall; external Driver;
function cuEventSynchronize(E: Pointer): Integer; stdcall; external Driver;
function cuEventElapsedTime(out MS: Single; A, B: Pointer): Integer; stdcall; external Driver;
function cuEventDestroy_v2(E: Pointer): Integer; stdcall; external Driver;

procedure Check(Code: Integer);
begin
  if Code <> 0 then raise Exception.CreateFmt('CUDA event error %d', [Code]);
end;

procedure Measure(GPU: TInferenceCUDA; Store: TGGUFFile; const Name: string;
  Rows, Cols, Copies, Reps: Integer; const Second: string = ''; const Third: string = '');
var
  A, B: Pointer;
  Raw, Expanded: TArray<TDevicePtr>;
  Times: TArray<Single>;
  Input, Expected, Actual: TArray<Single>;
begin
  var View := Store.Tensor(Name);
  if (View.DType <> 'Q8_0') or (Length(View.Shape) <> 2) or
    (View.Shape[0] <> Cols) or (View.Shape[1] <> Rows) then
    raise Exception.Create('Wrong fixture: ' + Name);
  var First := Rows;
  var Other := 0;
  var Total := View.ByteSize;
  var Activation := 0;
  if Name = 'blk.0.ffn_gate.weight' then Activation := 3;
  if Second <> '' then
  begin
    var Part := Store.Tensor(Second);
    Other := Part.Shape[1];
    if (Part.DType <> View.DType) or (Part.Shape[0] <> Cols) then raise Exception.Create(Second);
    Inc(Rows, Other);
    Inc(Total, Part.ByteSize);
    if Third <> '' then
    begin
      var Last := Store.Tensor(Third);
      if (Last.DType <> View.DType) or (Last.Shape[0] <> Cols) or
        (Last.Shape[1] <> Other) then raise Exception.Create(Third);
      Inc(Rows, Other);
      Inc(Total, Last.ByteSize);
    end;
  end;
  var X := GPU.Allocate(Cols * 4);
  var Y := GPU.Allocate(Rows * 4);
  var DestB := Y + UInt64(First) * 4;
  var DestC := DestB + UInt64(Other) * 4;
  SetLength(Input, Cols);
  for var I := 0 to Cols - 1 do Input[I] := ((I mod 17) - 8) / 8;
  GPU.Upload(X, @Input[0], Cols * 4);
  var Bias: TDevicePtr := 0;
  var Zero := 0;
  var Kind := 3;
  SetLength(Raw, Copies);
  SetLength(Expanded, Copies);
  SetLength(Expected, Rows);
  SetLength(Actual, Rows);
  SetLength(Times, 5);
  Check(cuEventCreate(A, 0));
  Check(cuEventCreate(B, 0));
  for var I := 0 to Copies - 1 do
  begin
    Raw[I] := GPU.Allocate(Total);
    GPU.Upload(Raw[I], View.Data, View.ByteSize);
    if Second <> '' then
    begin
      var Part := Store.Tensor(Second);
      GPU.Upload(Raw[I] + UInt64(View.ByteSize), Part.Data, Part.ByteSize);
      if Third <> '' then
      begin
        var Last := Store.Tensor(Third);
        GPU.Upload(Raw[I] + UInt64(Total - Last.ByteSize), Last.Data, Last.ByteSize);
      end;
    end;
    Expanded[I] := GPU.Allocate(Rows * Cols * 4);
    GPU.Launch(GPU.Kernel('import_weight'), (Rows * Cols + 127) div 128, 1, 1,
      [@Raw[I], @Expanded[I], @Rows, @Cols, @Kind, @Zero]);
  end;
  var Fused := GPU.Kernel('native_group');
  var Native := GPU.Kernel('native_linear');
  for var Mode := 0 to 1 do
  begin
    var Bytes: Int64 := Rows * Cols * 4;
    if Mode = 1 then Bytes := Total;
    var Format := Mode * Kind;
    for var Trial := -1 to High(Times) do
    begin
      Check(cuEventRecord(A, nil));
      for var J := 0 to Reps - 1 do
      begin
        var I := J mod Copies;
        var W := Expanded[I];
        if Mode = 1 then W := Raw[I];
        if Other <> 0 then
          GPU.Launch(Fused, (Rows + 3) div 4, 1, 1,
            [@X, @W, @Bias, @Y, @DestB, @DestC, @Cols, @First, @Other, @Rows, @Activation, @Format])
        else
          GPU.Launch(Native, (Rows + 3) div 4, 1, 1,
            [@X, @W, @Bias, @Y, @Cols, @Rows, @Activation, @Zero, @Format]);
      end;
      Check(cuEventRecord(B, nil));
      Check(cuEventSynchronize(B));
      if Trial >= 0 then Check(cuEventElapsedTime(Times[Trial], A, B));
    end;
    TArray.Sort<Single>(Times);
    Writeln(Name, ' rows=', Rows, ' copies=', Copies, ' n=', Reps, ' native=', Mode,
      ' us=', Times[2] * 1000 / Reps:0:3, ' GB/s=', Bytes * Reps / (Times[2] * 1e6):0:2);
    if Mode = 0 then GPU.Download(@Expected[0], Y, Rows * 4)
    else begin
      GPU.Download(@Actual[0], Y, Rows * 4);
      if not CompareMem(@Expected[0], @Actual[0], Rows * 4) then
        raise Exception.Create('GEMV differs from F32');
    end;
  end;
  Check(cuEventDestroy_v2(B));
  Check(cuEventDestroy_v2(A));
  for var I := 0 to Copies - 1 do
  begin
    GPU.Release(Raw[I]);
    GPU.Release(Expanded[I]);
  end;
  GPU.Release(X);
  GPU.Release(Y);
end;

begin
  var Store := TGGUFFile.Create('output/models/qwen2.5-0.5b-instruct-q8_0.gguf');
  try
    var GPU := TInferenceCUDA.Create('output/PascalGPT_Inference.ptx');
    try
      GPU.Enter;
      try
        Measure(GPU, Store, 'blk.0.ffn_down.weight', 896, 4864, 1, 1024);
        Measure(GPU, Store, 'blk.0.ffn_down.weight', 896, 4864, 32, 1024);
        Measure(GPU, Store, 'blk.0.ffn_gate.weight', 4864, 896, 32, 1024);
        Measure(GPU, Store, 'blk.0.ffn_up.weight', 4864, 896, 32, 1024);
        Measure(GPU, Store, 'blk.0.ffn_gate.weight', 4864, 896, 32, 1024, 'blk.0.ffn_up.weight');
        Measure(GPU, Store, 'blk.0.attn_k.weight', 128, 896, 1024, 1024);
        Measure(GPU, Store, 'blk.0.attn_v.weight', 128, 896, 1024, 1024);
        Measure(GPU, Store, 'blk.0.attn_q.weight', 896, 896, 128, 1024);
        Measure(GPU, Store, 'blk.0.attn_q.weight', 896, 896, 128, 1024,
          'blk.0.attn_k.weight', 'blk.0.attn_v.weight');
        Measure(GPU, Store, 'token_embd.weight', 151936, 896, 1, 128);
      finally
        GPU.Leave;
      end;
    finally
      GPU.Free;
    end;
  finally
    Store.Free;
  end;
end.
