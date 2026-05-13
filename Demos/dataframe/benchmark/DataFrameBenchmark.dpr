{ ===============================================================================
	Dolphin 🐬 PascalGPT DataFrame Benchmark Suite

	Performance benchmarks for DataFrame operations with Python pandas comparison.
	All results are statistically rigorous (N runs, Mean, StdDev).
	Results exported to JSON for cross-language comparison.

	Usage:
	  DataFrameBenchmark.exe
	  Results are saved to benchmark_results.json for Python comparison.
=============================================================================== }
program DataFrameBenchmark;

{$APPTYPE CONSOLE}
{$R *.res}

uses
  System.SysUtils,
  System.Classes,
  System.Math,
  PascalGPT.BenchmarkUtils,
  PascalGPT.DataFrame,
  PascalGPT.CUDA,
  PascalGPT.CUDA.Math,
  PascalGPT.FP16Matrix,
  Matrix;

const
  NUM_RUNS = 10;
	NUM_WARMUPS = 2;
	BASE_CSV = 'bench_base.csv';

var
	CudaAvailable: boolean;

// Helper to generate a dummy CSV of varying sizes
procedure GenerateCSV(const FileName: string; Rows, Cols: Integer);
var
  SL: TStringList;
  I, C: Integer;
  FS: TFormatSettings;
  Line: string;
begin
  if FileExists(FileName) then Exit; // Skip if already generated to save time
  FS := TFormatSettings.Invariant;
  Writeln('Generating dataset: ', FileName, ' (', Rows, ' rows, ', Cols, ' cols)...');
  SL := TStringList.Create;
  try
    SL.Capacity := Rows + 1;
    // Header
    Line := 'id';
		for C := 1 to Cols - 2 do
      Line := Line + ',col_' + IntToStr(C);
    Line := Line + ',category';
    SL.Add(Line);

    for I := 1 to Rows do
    begin
      Line := IntToStr(I);
      for C := 1 to Cols - 2 do
        Line := Line + ',' + Format('%.6f', [(Random - 0.5) * 100.0], FS);
      Line := Line + ',' + 'cat_' + IntToStr(I mod 20); // 20 distinct categories
      SL.Add(Line);
    end;
    SL.SaveToFile(FileName);
  finally
    SL.Free;
  end;
end;

procedure BenchmarkMemoryLoad;
const
	ROWS = 1000000;
begin
	Writeln('');
	Writeln('=== Memory Usage (Peak RAM during Load) ===');
	GenerateCSV('bench_mem_1m.csv', ROWS, 10);

	TBenchmarkRunner.Run(Format('Load %d Rows x 10 Cols (Auto Threads)', [ROWS]), NUM_RUNS, NUM_WARMUPS,
		procedure
		var
			DF: TDataFrame;
		begin
			DF := TDataFrame.Create;
			try
				DF.LoadFromCSV('bench_mem_1m.csv', ',', 0);
      finally
        DF.Free;
      end;
    end,
		ROWS
	);
end;

procedure BenchmarkScaling;
const
  SCALES: array[0..3] of Integer = (100000, 500000, 1000000, 5000000);
var
  I: Integer;
  FileName: string;
begin
  Writeln('');
  Writeln('=== Scaling Tests (10 Cols) ===');
  for I := Low(SCALES) to High(SCALES) do
  begin
    FileName := Format('bench_scale_%dm.csv', [SCALES[I] div 1000]);
    if SCALES[I] < 1000000 then
      FileName := Format('bench_scale_%dk.csv', [SCALES[I] div 1000]);

    GenerateCSV(FileName, SCALES[I], 10);
    TBenchmarkRunner.Run(Format('Load %d Rows', [SCALES[I]]), NUM_RUNS, NUM_WARMUPS,
      procedure
			var
				DF: TDataFrame;
      begin
        DF := TDataFrame.Create;
        try
          DF.LoadFromCSV(FileName, ',', 0);
        finally
          DF.Free;
        end;
      end,
      SCALES[I]  // Row count for throughput calculation
    );
  end;
end;

procedure BenchmarkMultiThreading;
const
  ROWS = 1000000;
begin
  Writeln('');
  Writeln('=== Multi-threading Effectiveness (1M Rows) ===');
  GenerateCSV('bench_threads_1m.csv', ROWS, 10);

  TBenchmarkRunner.Run('Load 1M (1 Thread)', NUM_RUNS, NUM_WARMUPS,
    procedure
    var DF: TDataFrame;
    begin
      DF := TDataFrame.Create;
      try DF.LoadFromCSV('bench_threads_1m.csv', ',', 1); finally DF.Free; end;
    end,
    ROWS
  );

  TBenchmarkRunner.Run('Load 1M (4 Threads)', NUM_RUNS, NUM_WARMUPS,
    procedure
    var DF: TDataFrame;
    begin
      DF := TDataFrame.Create;
      try DF.LoadFromCSV('bench_threads_1m.csv', ',', 4); finally DF.Free; end;
    end,
    ROWS
  );

  TBenchmarkRunner.Run('Load 1M (8 Threads)', NUM_RUNS, NUM_WARMUPS,
    procedure
    var DF: TDataFrame;
    begin
      DF := TDataFrame.Create;
      try DF.LoadFromCSV('bench_threads_1m.csv', ',', 8); finally DF.Free; end;
    end,
    ROWS
  );
end;

procedure BenchmarkOperations;
const
  ROWS = 1000000;
var
  BaseDF: TDataFrame;
begin
  Writeln('');
  Writeln('=== Common Operations (1M Rows) ===');
  Writeln('NOTE: Operations are executed in a non-destructive way (temporary output is created and discarded).');
  GenerateCSV('bench_ops_1m.csv', ROWS, 10);

  // Load the dataset ONCE for operations (not measured) - matching Python approach
  BaseDF := TDataFrame.Create;
  try
    BaseDF.LoadFromCSV('bench_ops_1m.csv', ',', 0);

    // Normalize Column (non-destructive: write to temp column, then drop)
    TBenchmarkRunner.Run('Normalize Column in-place (col_1)', NUM_RUNS, NUM_WARMUPS,
      procedure
      begin
        BaseDF.NormalizeTo('col_1', 'col_1_norm', True);
        BaseDF.DropColumn('col_1_norm');
      end
    );

    // Label Encode (non-destructive: create temp column, then drop)
    TBenchmarkRunner.Run('Label Encode (category)', 5, 1,
      procedure
      begin
        BaseDF.LabelEncode('category', 'category_encoded');
        BaseDF.DropColumn('category_encoded');
      end
    );

    // Shuffle (non-destructive: shallow clone shares columns, shuffles only indices)
    TBenchmarkRunner.Run('Shuffle (Fisher-Yates virtual index)', NUM_RUNS, NUM_WARMUPS,
      procedure
      var
        DF: TDataFrame;
      begin
        DF := BaseDF.CloneShallow;
        try
          DF.Shuffle;
        finally
          DF.Free;
        end;
      end
    );

  finally
    BaseDF.Free;
  end;

  Writeln('           (Operations exclude deep Clone of all columns)');
end;

procedure BenchmarkGPUTransfers;
var
  DF: TDataFrame;
begin
  Writeln('');
  Writeln('=== GPU Transfer Benchmarks (Feature Extraction) ===');
  if not TCUDAContext.IsCUDAAvailable then
  begin
    Writeln('CUDA not available, skipping GPU tests.');
    Exit;
  end;

  GenerateCSV('bench_gpu.csv', 100000, 10);
  DF := TDataFrame.Create;
  TCUDAMath.Initialize;
  try
    DF.LoadFromCSV('bench_gpu.csv', ',', 0);
    // Convert target to Int32 for the batch extraction
    DF.LabelEncode('category', 'category_id'); 

    TBenchmarkRunner.Run('CPU->GPU Extract Full (100K x 5 cols)', NUM_RUNS, NUM_WARMUPS,
      procedure
      var
        DevMat: TDeviceMatrix;
      begin
        DevMat := DF.ExtractToDeviceMatrix(['col_1', 'col_2', 'col_3', 'col_4', 'col_5']);
				TCUDAMath.FreeDeviceMatrix(DevMat);
			end
		);

		TBenchmarkRunner.Run('CPU->GPU Batch Size 32', NUM_RUNS, NUM_WARMUPS,
			procedure
			var DevMat: TDeviceMatrix;
			begin
				DevMat := DF.GetBatchAsDeviceMatrix(32, 0, ['col_1', 'col_2', 'category_id']);
				TCUDAMath.FreeDeviceMatrix(DevMat);
			end
		);

		TBenchmarkRunner.Run('CPU->GPU Batch Size 512', NUM_RUNS, NUM_WARMUPS,
			procedure
			var DevMat: TDeviceMatrix;
			begin
				DevMat := DF.GetBatchAsDeviceMatrix(512, 0, ['col_1', 'col_2', 'category_id']);
        TCUDAMath.FreeDeviceMatrix(DevMat);
      end
    );

  finally
    TCUDAMath.Finalize;
    DF.Free;
  end;
end;

function CheckForCuda: boolean;
var
	CUDADeviceInfo: TCUDADeviceInfo;
const
	GIGABYTE = 1073741824;
begin
	Result := False;
	try
		TCUDAContext.Initialize;
		Result := TCUDAContext.IsCUDAAvailable;
		if Result then
		begin
			CUDADeviceInfo := TCUDAContext.GetDeviceInfo;
			Writeln(Format('%s', [CUDADeviceInfo.DeviceName]));
			Writeln(Format(' * CUDA Version: %d - CUDA Cores %d',
				[CUDADeviceInfo.DriverVersion div 1000, CUDADeviceInfo.CUDACoresCount]));
			Writeln(Format(' * VRAM Free/Total: %0.1f/%0.1f GB',
				[CUDADeviceInfo.FreeMemory / GIGABYTE, CUDADeviceInfo.TotalMemory / GIGABYTE]));
			Writeln(Format(' * Compute Capability: %d.%d',
				[CUDADeviceInfo.ComputeCapabilityMajor, CUDADeviceInfo.ComputeCapabilityMinor]));
			Writeln(Format(' * Multi Processor Count: %d', [CUDADeviceInfo.MultiProcessorCount]));
			Writeln(Format(' * Max Threads Per Block: %d', [CUDADeviceInfo.MaxThreadsPerBlock]));
			Writeln(Format(' * MaxThreads Per MultiProcessor: %d', [CUDADeviceInfo.MaxThreadsPerMultiProcessor]));
			Writeln(Format(' * Warp Size: %d', [CUDADeviceInfo.WarpSize]));
		end
		else
			Writeln('CUDA is not installed or not available.');
	except
		Writeln('Error trying to initialize CUDA.');
	end;
end;

begin

	Writeln('========================================================');
	Writeln(' Dolphin DataFrame Benchmark Suite');
	Writeln('========================================================');
	Writeln('System Information:');
	Writeln('  - Platform: Win64');
	Writeln('  - CPU Cores (Logical): ', TThread.ProcessorCount);
	Writeln('  - Pointer Size: ', SizeOf(Pointer) * 8, ' bits');
	Writeln('  - Compiler: Delphi (Object Pascal)');
	Writeln('--------------------------------------------------------');

	CudaAvailable := CheckForCuda;

	BenchmarkMemoryLoad;
	BenchmarkScaling;
	BenchmarkMultiThreading;
	BenchmarkOperations;
	BenchmarkGPUTransfers;

	// Export results to JSON for Python comparison
	TBenchmarkRunner.ExportToJSON('benchmark_results.json');

  Writeln('');
  Writeln('Finished. Press Enter to exit...');
  Readln;
end.
