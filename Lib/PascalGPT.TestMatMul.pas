{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	Author: Magno Lima
	Version: 1.1
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)
	=============================================================================== }
unit PascalGPT.TestMatMul;

interface

uses
	System.SysUtils,
	System.Diagnostics,
	Math,
	Matrix,
	PascalGPT.CUDA,
	PascalGPT.CUDA.Math,
	PascalGPT.Types;

procedure RunMatMulBenchmark(const A_Double, B_Double: TDoubleMatrix);

implementation

function MaxAbsDiff(const A, B: TDoubleMatrix): Double;
var
  i, j: Integer;
  MaxErr: Double;
begin
  MaxErr := 0.0;
  for i := 0 to A.Height - 1 do
    for j := 0 to A.Width - 1 do
      MaxErr := Max(MaxErr, Abs(A[j, i] - B[j, i]));
  Result := MaxErr;
end;

procedure RunMatMulBenchmark(const A_Double, B_Double: TDoubleMatrix);
var
  Stopwatch: TStopwatch;
  C_CPU, C_GPU_H2D, C_GPU_D2D: TDoubleMatrix;
  d_C: TGPUTensor;
  d_A_Dev, d_B_Dev, d_C_Dev: TDeviceMatrix;
  ErrH2D, ErrD2D: Double;
begin
  WriteLn('=== MatMul Benchmark ===');
  WriteLn(Format('A: %dx%d, B: %dx%d', [A_Double.Height, A_Double.Width, B_Double.Height, B_Double.Width]));

  if not TCUDAContext.IsCudaAvailable then
  begin
    WriteLn('CUDA not available. Skipping benchmark.');
    Exit;
  end;

  TCUDAMath.ResetTransferStats;

  // 1. CPU Reference
  Write('Running CPU MatMul... ');
  Stopwatch := TStopwatch.StartNew;
  C_CPU := TCUDAMath.MatMul(A_Double, B_Double, False);
  Stopwatch.Stop;
  WriteLn(Format('Done (%.2f ms)', [Stopwatch.Elapsed.TotalMilliseconds]));

  // 2. GPU Standard (ToDevice -> Kernel -> D2H)
  Write('Running GPU H2D MatMul... ');
  Stopwatch := TStopwatch.StartNew;
  if not TCUDAMath.MatMulCUDA_ToDevice(A_Double, B_Double, False, d_C) then
  begin
    WriteLn('Failed!');
    Exit;
  end;
  C_GPU_H2D := TCUDAMath.GPUTensorToMatrix(d_C);
  TCUDAMath.FreeGPUTensor(d_C);
  Stopwatch.Stop;
  WriteLn(Format('Done (%.2f ms)', [Stopwatch.Elapsed.TotalMilliseconds]));

  ErrH2D := MaxAbsDiff(C_CPU, C_GPU_H2D);
  WriteLn(Format('  Max Error: %.6e', [ErrH2D]));

  // 3. GPU Device-to-Device path
	Write('Running GPU D2D MatMul... ');
	Stopwatch := TStopwatch.StartNew;

	// Upload A (Simulate input coming from previous layer)

	if not TCUDAMath.MatrixToDeviceMatrix(A_Double, d_A_Dev) then
	begin
		WriteLn('Failed to upload A!');
		Exit;
	end;

	// Upload B (Simulate weights)
	if not TCUDAMath.MatrixToDeviceMatrix(B_Double, d_B_Dev) then
	begin
		WriteLn('Failed to upload B!');
		Exit;
	end;

	// Actual D2D Kernel
	if not TCUDAMath.MatMulDeviceToDevice(d_A_Dev, d_B_Dev, False, False, d_C_Dev) then
	begin
		WriteLn('D2D MatMul Failed!');
		Exit;
	end;

	// Download result (Simulate final output)
	var d_TensorWrapper: TGPUTensor;
	d_TensorWrapper.d_Ptr := d_C_Dev.d_Ptr;
	d_TensorWrapper.Width := d_C_Dev.Width;
	d_TensorWrapper.Height := d_C_Dev.Height;
	d_TensorWrapper.ElementSize := d_C_Dev.ElementSize;

	C_GPU_D2D := TCUDAMath.GPUTensorToMatrix(d_TensorWrapper);

	// Cleanup
	TCUDAContext.FreeDeviceMemory(d_A_Dev.d_Ptr);
	TCUDAContext.FreeDeviceMemory(d_B_Dev.d_Ptr); // In real app, B might be cached
  TCUDAContext.FreeDeviceMemory(d_C_Dev.d_Ptr);

  Stopwatch.Stop;
  WriteLn(Format('Done (%.2f ms)', [Stopwatch.Elapsed.TotalMilliseconds]));

  ErrD2D := MaxAbsDiff(C_CPU, C_GPU_D2D);
  WriteLn(Format('  Max Error: %.6e', [ErrD2D]));

  // Report Transfers
  WriteLn('Transfer Stats:');
	var Stats := TCUDAMath.GetTransferStats;
	WriteLn(Format('  H2D: %d bytes', [Stats.HostToDeviceBytes]));
	WriteLn(Format('  D2H: %d bytes', [Stats.DeviceToHostBytes]));

  C_CPU.Free;
  C_GPU_H2D.Free;
  C_GPU_D2D.Free;
end;

end.
