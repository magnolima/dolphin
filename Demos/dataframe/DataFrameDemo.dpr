{ ===============================================================================
	DataFrameDemo.dpr - PascalGPT.DataFrame demonstration
	Shows: CSV load, typed column access, statistics, CPU/GPU/FP16 extraction.
	=============================================================================== }
program DataFrameDemo;

{$APPTYPE CONSOLE}
{$R *.res}

uses
	System.SysUtils,
	System.Classes,
	System.Diagnostics,
	FireDAC.Comp.Client,    // TFDMemTable
	FireDAC.Stan.Intf,
	DB,
	System.Math,
	PascalGPT.DataFrame,
	PascalGPT.CUDA,
	PascalGPT.CUDA.Math,
	PascalGPT.FP16Matrix,
	Matrix;

const
	CSV_FILE     = 'dummy_dataset.csv';
	PLANETS_CSV  = 'planets.csv';
	NUM_ROWS     = 100000;
	PREVIEW_ROWS = 5;

var
	CudaAvailable: Boolean;

// Generates a dummy CSV with mixed numeric and string columns
procedure GenerateDummyCSV(const FileName: string; Rows: Integer);
var
	SL: TStringList;
	I: Integer;
	FS: TFormatSettings;
begin
	FS := TFormatSettings.Invariant;
	Writeln('Generating ', Rows, ' rows of dummy data...');
	SL := TStringList.Create;
	try
		SL.Add('id,feature_a,feature_b,label,category');
		for I := 1 to Rows do
			SL.Add(Format('%d,%.6f,%.6f,%d,%s',
				[I,
				 (Random - 0.5) * 10.0,     // feature_a: float in [-5, 5]
				 Random * 100.0,             // feature_b: float in [0, 100]
				 Random(10),                  // label: int in [0, 9]
				 'cat_' + IntToStr(I mod 5)  // category: string
				], FS));
		SL.SaveToFile(FileName);
	finally
		SL.Free;
	end;
	Writeln('Done: ', FileName);
end;

procedure CheckForCuda;
var
	CUDADeviceInfo: TCUDADeviceInfo;
const
	GIGABYTE = 1073741824;
begin
	CudaAvailable := False;
	try
		TCUDAContext.Initialize;
		CudaAvailable := TCUDAContext.IsCUDAAvailable;
		if CudaAvailable then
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
			Writeln(' * Calculations are being performed by the GPU');
		end
		else
			Writeln('CUDA is not installed or not available.');
	except
		Writeln('Error trying to initialize CUDA.');
	end;
end;

var
	DF:      TDataFrame;
	SW:      TStopwatch;
	DevMat:  TDeviceMatrix;
	CPUMat:  TDoubleMatrix;
	FP16Mat: TFP16Matrix;

// Demonstrates LoadFromDataSet using an in-memory TFDMemTable.
// No actual database connection required.
procedure DemoLoadFromDataSet;
const
	MEM_ROWS = 5;
var
	MT:  TFDMemTable;
	DFm: TDataFrame;
	I:   Integer;
begin
	Writeln('=== LoadFromDataSet Demo (TFDMemTable) ===');
	MT := TFDMemTable.Create(nil);
	try
		// Build schema: mixed types
		MT.FieldDefs.Add('id',       ftInteger);
		MT.FieldDefs.Add('score',    ftFloat);
		MT.FieldDefs.Add('label',    ftInteger);
		MT.FieldDefs.Add('category', ftString, 32);
		MT.FieldDefs.Add('active',   ftBoolean);
		MT.CreateDataSet;

		// Populate sample rows
		for I := 1 to MEM_ROWS do
		begin
			MT.Append;
			MT.FieldByName('id').AsInteger      := I;
			MT.FieldByName('score').AsFloat     := I * 1.5;
			MT.FieldByName('label').AsInteger   := I mod 3;
			MT.FieldByName('category').AsString := 'grp_' + IntToStr(I mod 2);
			MT.FieldByName('active').AsBoolean  := (I mod 2 = 0);
			MT.Post;
		end;

		// Load into DataFrame (auto schema-mapping + EnsureCapacity pre-allocation)
		DFm := TDataFrame.Create;
		try
			DFm.LoadFromDataSet(MT);

			Writeln(Format('Loaded %d rows, %d columns from TFDMemTable.',
				[DFm.RowCount, DFm.ColCount]));
			Writeln;
			DFm.Describe;
			Writeln;
			DFm.Head(MEM_ROWS);
		finally
			DFm.Free;
		end;
	finally
		MT.Free;
	end;
	Writeln;
end;

// Demonstrates the IDataProvider / TDataFrameProvider abstraction (Phase 2).
// Creates a DataFrame from CSV, wraps it in TDataFrameProvider, shuffles,
// then iterates two batches to show GetBatch in action.
procedure DemoIDataProvider;
const
  B_SIZE = 32; // batch size for the demo
var
  DFp:      TDataFrame;
  Provider: IDataProvider;
  Batch:    TTensorBatch;
  NumBatches, BatchIdx: Integer;
begin
  Writeln('=== IDataProvider Demo (Phase 2) ===');

  if not CudaAvailable then
  begin
    Writeln('CUDA not available -- skipping IDataProvider GPU batch demo.');
    Writeln;
    Exit;
  end;

  if not FileExists(CSV_FILE) then
    GenerateDummyCSV(CSV_FILE, NUM_ROWS);

  DFp := TDataFrame.Create;
  try
    // Declare column types before loading (keeps precision explicit)
    DFp.AddColumn<Single>('feature_a', ctFloat32);
    DFp.AddColumn<Single>('feature_b', ctFloat32);
    DFp.AddColumn<Integer>('label',    ctInt32);

    DFp.LoadFromCSV(CSV_FILE);
    Writeln(Format('DataFrame loaded: %d rows, %d cols', [DFp.RowCount, DFp.ColCount]));

    // Wrap the DataFrame -- provider does NOT take ownership
    Provider := TDataFrameProvider.Create(DFp);
    Provider.Shuffle;

    NumBatches := Provider.GetBatchCount(B_SIZE);
    Writeln(Format('BatchSize=%d  -> %d batches total', [B_SIZE, NumBatches]));

    TCUDAMath.Initialize;
    try
      // Iterate first 2 batches as a proof-of-concept
			for BatchIdx := 0 to Min(1, NumBatches - 1) do
      begin
        Batch := Provider.GetBatch(BatchIdx, B_SIZE,
                                   ['feature_a', 'feature_b'], // features
                                   ['label']);                  // targets
        try
          if not Batch.IsEmpty then
            Writeln(Format('  Batch[%d]: Features %dx%d  Targets %dx%d  (GPU)',
              [BatchIdx,
							 Batch.Features.Width, Batch.Features.Height,
               Batch.Targets.Width,  Batch.Targets.Height]))
          else
            Writeln(Format('  Batch[%d]: empty', [BatchIdx]));
        finally
          Batch.Free;
        end;
      end;
    finally
      TCUDAMath.Finalize;
    end;
  finally
    DFp.Free;
  end;
  Writeln;
end;

// Demonstrates Phase 4: train/val split with no data duplication.
// Shuffle -> Split(0.8) -> two IDataProvider views sharing the same DataFrame.
procedure DemoSplit;
const
  B_SIZE     = 128;
  TRAIN_RATIO = 0.8;
var
  DFs:                TDataFrame;
  FullProv:           IDataProvider;
  TrainProv, ValProv: IDataProvider;
  TrainBatch, ValBatch: TTensorBatch;
begin
  Writeln('=== Train/Val Split Demo (Phase 4) ===');

  if not CudaAvailable then
  begin
    Writeln('CUDA not available -- skipping Split GPU demo.');
    Writeln;
    Exit;
  end;

  if not FileExists(CSV_FILE) then
    GenerateDummyCSV(CSV_FILE, NUM_ROWS);

  DFs := TDataFrame.Create;
  try
    DFs.AddColumn<Single>('feature_a', ctFloat32);
    DFs.AddColumn<Single>('feature_b', ctFloat32);
    DFs.AddColumn<Integer>('label',    ctInt32);
    DFs.LoadFromCSV(CSV_FILE);

    FullProv := TDataFrameProvider.Create(DFs);

    // Shuffle once, then split -- train and val will have non-overlapping indices
    FullProv.Shuffle;
    FullProv.Split(TRAIN_RATIO, TrainProv, ValProv);

    Writeln(Format('Total rows   : %d', [FullProv.RowCount]));
    Writeln(Format('Train rows   : %d  (%d batches of %d)',
      [TrainProv.RowCount, TrainProv.GetBatchCount(B_SIZE), B_SIZE]));
    Writeln(Format('Val rows     : %d  (%d batches of %d)',
      [ValProv.RowCount, ValProv.GetBatchCount(B_SIZE), B_SIZE]));

    TCUDAMath.Initialize;
    try
      // Fetch first batch from each split to confirm correct GPU shape
      TrainBatch := TrainProv.GetBatch(0, B_SIZE,
                      ['feature_a', 'feature_b'], ['label']);
      try
        Writeln(Format('  Train Batch[0]: Features %dx%d  Targets %dx%d',
          [TrainBatch.Features.Width, TrainBatch.Features.Height,
           TrainBatch.Targets.Width,  TrainBatch.Targets.Height]));
      finally
        TrainBatch.Free;
      end;

      ValBatch := ValProv.GetBatch(0, B_SIZE,
                    ['feature_a', 'feature_b'], ['label']);
      try
        Writeln(Format('  Val   Batch[0]: Features %dx%d  Targets %dx%d',
          [ValBatch.Features.Width, ValBatch.Features.Height,
           ValBatch.Targets.Width,  ValBatch.Targets.Height]));
      finally
        ValBatch.Free;
      end;
    finally
      TCUDAMath.Finalize;
    end;
  finally
    DFs.Free;
  end;
  Writeln;
end;

// Demonstrates loading and analyzing a real exoplanet dataset.
// Shows handling of mixed types, missing values, and real-world analysis.
procedure DemoPlanetsDataset;
var
	DFp:      TDataFrame;
	SW:       TStopwatch;
	I:        Integer;
	NumRV, NumTransit, NumImaging, NumOther: Integer;
	NumSingle, NumMulti, NumTriple: Integer;
	HasMethod: string;
	NumValue: Integer;
begin
	Writeln('=== Planets Dataset Demo (Real Data) ===');

	if not FileExists(PLANETS_CSV) then
	begin
		Writeln(PLANETS_CSV, ' not found -- skipping planets demo.');
		Writeln;
		Exit;
	end;

	DFp := TDataFrame.Create;
	try
		// Declare column types for numeric columns
		DFp.AddColumn<Integer>('number',         ctInt32);
		DFp.AddColumn<Single>('orbital_period', ctFloat32);
		DFp.AddColumn<Single>('mass',           ctFloat32);
		DFp.AddColumn<Single>('distance',       ctFloat32);
		DFp.AddColumn<Integer>('year',          ctInt32);
		// 'method' will be auto-registered as ctString

		Writeln('Loading planets dataset...');
		SW := TStopwatch.StartNew;
		DFp.LoadFromCSV(PLANETS_CSV);
		SW.Stop;
		Writeln(Format('Loaded %d rows, %d columns in %.1f ms',
			[DFp.RowCount, DFp.ColCount, SW.Elapsed.TotalMilliseconds]));
		Writeln;

		// Basic info
    Writeln('--- Head (First 5 rows) ---');
		DFp.Head(5);
    Writeln;

		Writeln('--- Describe (Numeric columns) ---');
    DFp.Describe;
    Writeln;

		// Discovery method distribution (manual count)
    Writeln('--- Discovery Methods ---');
    NumRV := 0;
    NumTransit := 0;
		NumImaging := 0;
    NumOther := 0;
    for I := 0 to DFp.RowCount - 1 do
    begin
			HasMethod := DFp.Col<string>('method')[I];
      if HasMethod = 'Radial Velocity' then
        Inc(NumRV)
      else if HasMethod = 'Transit' then
				Inc(NumTransit)
      else if HasMethod = 'Imaging' then
        Inc(NumImaging)
      else
				Inc(NumOther);
    end;
    Writeln(Format('  Radial Velocity: %d', [NumRV]));
    Writeln(Format('  Transit: %d', [NumTransit]));
		Writeln(Format('  Imaging: %d', [NumImaging]));
    Writeln(Format('  Other: %d', [NumOther]));
    Writeln;

		// Statistics for key columns
    Writeln('--- Key Statistics ---');
    Writeln(Format('Orbital Period: mean=%.2f days  min=%.2f  max=%.2f',
      [DFp.Col<Single>('orbital_period').Mean,
			 DFp.Col<Single>('orbital_period').Min,
       DFp.Col<Single>('orbital_period').Max]));
    Writeln(Format('Planet Mass: mean=%.4f MJ  min=%.4f  max=%.4f',
      [DFp.Col<Single>('mass').Mean,
			 DFp.Col<Single>('mass').Min,
       DFp.Col<Single>('mass').Max]));
    Writeln(Format('Distance: mean=%.2f pc  min=%.2f  max=%.2f',
      [DFp.Col<Single>('distance').Mean,
			 DFp.Col<Single>('distance').Min,
       DFp.Col<Single>('distance').Max]));
    Writeln(Format('Discovery Year: %d to %d',
			[Trunc(DFp.Col<Integer>('year').Min), Trunc(DFp.Col<Integer>('year').Max)]));
    Writeln;

		// Multi-planet systems (manual count)
    Writeln('--- Multi-Planet Systems ---');
    NumSingle := 0;
		NumMulti := 0;
    NumTriple := 0;
		for I := 0 to DFp.RowCount - 1 do
    begin
			NumValue := DFp.Col<Integer>('number')[I];
			if NumValue = 1 then
				Inc(NumSingle)
			else if NumValue = 2 then
        Inc(NumMulti)
			else if NumValue >= 3 then
        Inc(NumTriple);
		end;
    Writeln(Format('  Systems with 1 planet: %d', [NumSingle]));
		Writeln(Format('  Systems with 2 planets: %d', [NumMulti]));
    Writeln(Format('  Systems with 3+ planets: %d', [NumTriple]));
		Writeln;

		// Label encode the method column for ML usage
		Writeln('--- Label Encoding Discovery Methods ---');
		DFp.LabelEncode('method', 'method_id');
		Writeln('Created encoded column "method_id"');
		Writeln(Format('  First entry method: %s -> id=%d',
			[DFp.Col<string>('method')[0], DFp.Col<Integer>('method_id')[0]]));
    Writeln;

    Writeln('=== Planets Demo complete ===');
  finally
		DFp.Free;
  end;
  Writeln;
end;

begin
	Randomize;
	Writeln('=== PascalGPT DataFrame Demo ===');
	Writeln;
	CheckForCuda;
	Writeln;

	// Phase 1: FireDAC in-memory table test
	DemoLoadFromDataSet;

  // Phase 2: IDataProvider batch iteration
  DemoIDataProvider;

  // Phase 4: Train/Val Split
  DemoSplit;

  // Planets Dataset Demo (real data)
  DemoPlanetsDataset;

  if not FileExists(CSV_FILE) then
		GenerateDummyCSV(CSV_FILE, NUM_ROWS);

	// Step 2: Create DataFrame with explicitly typed columns.
	// Columns declared here keep their type; 'category' is left undeclared
	// and auto-registered as ctString by the CSV loader.
	DF := TDataFrame.Create;
	try
		DF.AddColumn<Integer>('id',        ctInt32);
		DF.AddColumn<Single>('feature_a',  ctFloat32);
		DF.AddColumn<Single>('feature_b',  ctFloat32);
		DF.AddColumn<Integer>('label',     ctInt32);

		// Step 3: Load CSV (multi-threaded Map-Reduce)
		Writeln('Loading CSV with multi-threaded parser...');
		SW := TStopwatch.StartNew;
		DF.LoadFromCSV(CSV_FILE);
		SW.Stop;
		Writeln(Format('Loaded %d rows, %d columns in %.1f ms',
			[DF.RowCount, DF.ColCount, SW.Elapsed.TotalMilliseconds]));
		Writeln;

		// Step 4: Inspect
		Writeln('--- Head ---');
		DF.Head(PREVIEW_ROWS);
		Writeln;

		Writeln('--- Describe ---');
		DF.Describe;
		Writeln;

		// Step 5: Typed O(1) column access
		Writeln('--- Typed Access ---');
		Writeln(Format('feature_a[0] = %.6f', [DF.Col<Single>('feature_a')[0]]));
		Writeln(Format('label[0]     = %d',   [DF.Col<Integer>('label')[0]]));
		Writeln(Format('category[0]  = %s',   [DF.Col<string>('category')[0]]));
		Writeln;

		// Step 6: Statistics (Welford, Min/Max)
		Writeln('--- Statistics ---');
		Writeln(Format('feature_a: mean=%.4f  stddev=%.4f  min=%.4f  max=%.4f',
			[DF.Col<Single>('feature_a').Mean, DF.Col<Single>('feature_a').StdDev,
			 DF.Col<Single>('feature_a').Min, DF.Col<Single>('feature_a').Max]));
		Writeln(Format('feature_b: mean=%.4f  stddev=%.4f  min=%.4f  max=%.4f',
			[DF.Col<Single>('feature_b').Mean, DF.Col<Single>('feature_b').StdDev,
			 DF.Col<Single>('feature_b').Min, DF.Col<Single>('feature_b').Max]));
		Writeln;

		// Step 7: Pre-processing Features
		Writeln('--- Pre-processing ---');
		Writeln('Applying Label Encoding to "category" -> "category_id"');
		DF.LabelEncode('category', 'category_id');

		Writeln('Normalizing "feature_b" (Z-Score)');
		DF.Normalize('feature_b');

		Writeln('Shuffling Rows...');
		DF.Shuffle;
		
		Writeln;
		DF.Describe;
		Writeln;
		Writeln('Head after Shuffle & Normalize:');
		DF.Head(PREVIEW_ROWS);
		Writeln;

		// Step 7: Framework Extractions (3 precision tiers)
		Writeln('--- Framework Extractions ---');

		// Tier 1: FP64 (CPU - TDoubleMatrix)
		SW := TStopwatch.StartNew;
		CPUMat := DF.ExtractToDoubleMatrix(['feature_a', 'feature_b']);
		SW.Stop;
		try
			Writeln(Format('[FP64] TDoubleMatrix shape: %dx%d extracted in %.1f ms',
				[CPUMat.Width, CPUMat.Height, SW.Elapsed.TotalMilliseconds]));
		finally
			CPUMat.Free;
		end;

		// Tier 2: FP16 (Storage - single column vector)
		SW := TStopwatch.StartNew;
		FP16Mat := DF.Col<Single>('feature_a').ToFP16Matrix;
		SW.Stop;
		try
			Writeln(Format('[FP16] "feature_a" TFP16Matrix shape: %dx%d in %.1f ms',
				[FP16Mat.Width, FP16Mat.Height, SW.Elapsed.TotalMilliseconds]));
		finally
			FP16Mat.Free;
		end;

		// Tier 3: FP32 (GPU - TDeviceMatrix)
		if CudaAvailable then
		begin
			try
				TCUDAMath.Initialize;
				SW := TStopwatch.StartNew;
				DevMat := DF.ExtractToDeviceMatrix(['feature_a', 'feature_b']);
				SW.Stop;
				Writeln(Format('[FP32] Full TDeviceMatrix on GPU: %dx%d uploaded in %.1f ms',
					[DevMat.Width, DevMat.Height, SW.Elapsed.TotalMilliseconds]));

				// Tier 4: Batch Iterator - release the previous GPU allocation before reusing
				DevMat.Clear;
				SW := TStopwatch.StartNew;
				DevMat := DF.GetBatchAsDeviceMatrix(128, 0, ['feature_a', 'feature_b', 'category_id']);
				SW.Stop;
				Writeln(Format('[FP32] Batch[0] TDeviceMatrix (Size 128) on GPU: %dx%d uploaded in %.1f ms',
					[DevMat.Width, DevMat.Height, SW.Elapsed.TotalMilliseconds]));
			finally
				TCUDAMath.Finalize;
			end;
		end
		else
			Writeln('[FP32] CUDA not available -- skipping TDeviceMatrix extraction.');

		Writeln;
		Writeln('=== Demo complete ===');
	finally
		DF.Free;
	end;

	Writeln('Press Enter to exit...');
	Readln;
end.
