program quant_probe;

{$APPTYPE CONSOLE}

uses
  System.SysUtils, System.Classes, System.IOUtils,
  PascalGPT.IO.GGUF, PascalGPT.Inference.CUDA;

procedure Run;
begin
  if ParamCount <> 2 then
    raise Exception.Create('Usage: quant_probe <Q8_0 GGUF> <results.f32>');
  var Store := TGGUFFile.Create(ParamStr(1));
  try
    var View := Store.Tensor('blk.0.attn_q.weight');
    if (View.DType <> 'Q8_0') or (Length(View.Shape) <> 2) or
      (View.Shape[0] <> 896) or (View.Shape[1] <> 896) then
      raise Exception.Create('Expected Qwen2.5-0.5B Q8_0 query projection');
    var GPU := TInferenceCUDA.Create(TPath.Combine(ExtractFilePath(ParamStr(0)), 'PascalGPT_Inference.ptx'));
    try
      GPU.Enter;
      try
        var Rows: Integer := View.Shape[1];
        var Cols: Integer := View.Shape[0];
        var Raw := GPU.Allocate(View.ByteSize);
        GPU.Upload(Raw, View.Data, View.ByteSize);
        var Weights := GPU.Allocate(Rows * Cols * 4);
        var Kind := 3;
        var Zero := 0;
        GPU.Launch(GPU.Kernel('import_weight'), (Rows * Cols + 127) div 128, 1, 1,
          [@Raw, @Weights, @Rows, @Cols, @Kind, @Zero]);
        var Input: TArray<Single>;
        SetLength(Input, Cols);
        for var I := 0 to Cols - 1 do Input[I] := ((I mod 17) - 8) / 8;
        var X := GPU.Allocate(Cols * 4);
        GPU.Upload(X, @Input[0], Cols * 4);
        var Y := GPU.Allocate(Rows * 4);
        var Bias: TDevicePtr := 0;
        GPU.Launch(GPU.Kernel('linear'), (Rows + 3) div 4, 1, 1,
          [@X, @Weights, @Bias, @Y, @Cols, @Rows, @Zero, @Zero]);
        var Data: TBytes;
        SetLength(Data, (Rows * Cols + Rows) * 4);
        GPU.Download(@Data[0], Weights, Rows * Cols * 4);
        GPU.Download(@Data[Rows * Cols * 4], Y, Rows * 4);
        GPU.Launch(GPU.Kernel('native_linear'), (Rows + 3) div 4, 1, 1,
          [@X, @Raw, @Bias, @Y, @Cols, @Rows, @Zero, @Zero, @Kind]);
        var Native: TBytes;
        SetLength(Native, Rows * Cols * 4);
        GPU.Download(@Native[0], Y, Rows * 4);
        if not CompareMem(@Native[0], @Data[Rows * Cols * 4], Rows * 4) then
          raise Exception.Create('Native Q8_0 projection differs from expanded F32');
        var Ids: TArray<Integer>;
        SetLength(Ids, Rows);
        for var I := 0 to Rows - 1 do Ids[I] := I;
        GPU.Upload(X, @Ids[0], Rows * 4); // square fixture
        GPU.Launch(GPU.Kernel('native_embed'), Rows, 1, 1,
          [@X, @Raw, @Weights, @Cols, @Kind]);
        GPU.Download(@Native[0], Weights, Length(Native));
        if not CompareMem(@Native[0], @Data[0], Length(Native)) then
          raise Exception.Create('Native Q8_0 gather differs from expanded F32');
        TFile.WriteAllBytes(ParamStr(2), Data);
      finally
        GPU.Leave;
      end;
    finally
      GPU.Free;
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
      Writeln(ErrOutput, E.Message);
      ExitCode := 1;
    end;
  end;
end.
