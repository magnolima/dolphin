{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.

	Benchmark utilities for performance testing with Python-compatible JSON export.
}
unit PascalGPT.BenchmarkUtils;

interface

uses
  System.SysUtils, System.Classes, System.Diagnostics, System.Math, System.JSON;

type
  TBenchmarkResult = record
    Name: string;
    MeanMs: Double;
    StdDevMs: Double;
    MinMs: Double;
    MaxMs: Double;
    TotalMs: Double;
    RowCount: Int64;
    // Convert to JSON for Python comparison
    function ToJSON: TJSONObject;
    function Throughput: Double;  // rows per second
  end;

  TBenchmarkRunner = class
  private
    class var FResults: TArray<TBenchmarkResult>;
  public
    // Runs a benchmark executing Action `Runs` times after `Warmups` times.
    // Returns mean, stddev, min, max and total time in milliseconds.
    class function Run(const Name: string; Runs, Warmups: Integer; Action: TProc): TBenchmarkResult; overload;
    // Variant with row count for throughput reporting (rows/sec)
    class function Run(const Name: string; Runs, Warmups: Integer; Action: TProc; RowCount: Int64): TBenchmarkResult; overload;
    // Export all results to JSON file for Python comparison
    class procedure ExportToJSON(const FileName: string);
    // Clear stored results
    class procedure ClearResults;
    // Get all results
    class function GetAllResults: TArray<TBenchmarkResult>; static;
  end;

implementation

{ TBenchmarkResult }

function TBenchmarkResult.ToJSON: TJSONObject;
begin
  Result := TJSONObject.Create;
  Result.AddPair('name', Name);
  Result.AddPair('mean_ms', TJSONNumber.Create(MeanMs));
  Result.AddPair('stddev_ms', TJSONNumber.Create(StdDevMs));
  Result.AddPair('min_ms', TJSONNumber.Create(MinMs));
  Result.AddPair('max_ms', TJSONNumber.Create(MaxMs));
  Result.AddPair('total_ms', TJSONNumber.Create(TotalMs));
  Result.AddPair('row_count', TJSONNumber.Create(RowCount));
  if RowCount > 0 then
    Result.AddPair('throughput_rows_per_sec', TJSONNumber.Create(Throughput));
end;

function TBenchmarkResult.Throughput: Double;
begin
  if (RowCount > 0) and (MeanMs > 0) then
    Result := (RowCount / MeanMs) * 1000.0
  else
    Result := 0.0;
end;

{ TBenchmarkRunner }

class function TBenchmarkRunner.Run(const Name: string; Runs, Warmups: Integer; Action: TProc): TBenchmarkResult;
var
  I: Integer;
  SW: TStopwatch;
  Times: TArray<Double>;
  M, M2, Delta, Delta2, MinVal, MaxVal, Total: Double;
begin
  // Warmups
  for I := 1 to Warmups do
    Action();

  SetLength(Times, Runs);
  M  := 0.0;
  M2 := 0.0;
  MinVal := MaxDouble;
  MaxVal := 0.0;
  Total := 0.0;

  for I := 0 to Runs - 1 do
  begin
    SW := TStopwatch.StartNew;
    Action();
    SW.Stop;

    Times[I] := SW.Elapsed.TotalMilliseconds;
    Total := Total + Times[I];

    // Update min/max
    if Times[I] < MinVal then
      MinVal := Times[I];
    if Times[I] > MaxVal then
      MaxVal := Times[I];

    // Welford's online variance
    Delta := Times[I] - M;
    M := M + Delta / (I + 1);
    Delta2 := Times[I] - M;
    M2 := M2 + Delta * Delta2;
  end;

  Result.Name := Name;
  Result.MeanMs := M;
  Result.MinMs := MinVal;
  Result.MaxMs := MaxVal;
  Result.TotalMs := Total;
  Result.StdDevMs := IfThen(Runs > 1, Sqrt(M2 / Runs), 0.0);
  Result.RowCount := 0;

  // Store result
  SetLength(FResults, Length(FResults) + 1);
  FResults[High(FResults)] := Result;

  Writeln(Format('[Benchmark] %s | Mean: %.2f ms (±%.2f ms) | Min: %.2f ms | Max: %.2f ms | Total: %.2f ms',
    [Name, Result.MeanMs, Result.StdDevMs, Result.MinMs, Result.MaxMs, Result.TotalMs]));
end;

class function TBenchmarkRunner.Run(const Name: string; Runs, Warmups: Integer; Action: TProc; RowCount: Int64): TBenchmarkResult;
var
  Throughput, ThroughputStd: Double;
begin
  Result := Run(Name, Runs, Warmups, Action);
  Result.RowCount := RowCount;

  // Update stored result with row count
  FResults[High(FResults)] := Result;

  // Calculate throughput (rows per second)
  Throughput := Result.Throughput;
  if Result.StdDevMs > 0 then
    ThroughputStd := (RowCount / (Result.MeanMs + Result.StdDevMs) * 1000.0) - Throughput
  else
    ThroughputStd := 0.0;

  Writeln(Format('           Throughput: %.0f rows/sec (±%.0f) | %.2f MB/sec (assuming 100 bytes/row)',
    [Throughput, Abs(ThroughputStd), (Throughput * 100) / (1024 * 1024)]));
end;

class procedure TBenchmarkRunner.ExportToJSON(const FileName: string);
var
  JSONArray: TJSONArray;
  I: Integer;
  JSONObj: TJSONObject;
  Root: TJSONObject;
  SL: TStringList;
begin
  JSONArray := TJSONArray.Create;
  try
    for I := 0 to High(FResults) do
    begin
      JSONObj := FResults[I].ToJSON;
      JSONArray.AddElement(JSONObj);
    end;

    Root := TJSONObject.Create;
    try
      Root.AddPair('benchmark', 'PascalGPT DataFrame');
      Root.AddPair('timestamp', FormatDateTime('iso8601', Now));
      Root.AddPair('results', JSONArray);

      SL := TStringList.Create;
      try
        SL.Text := Root.ToString;
        SL.SaveToFile(FileName);
      finally
        SL.Free;
      end;
    finally
      Root.Free;
    end;
  except
    JSONArray.Free;
    raise;
  end;

  Writeln('');
  Writeln('Results exported to: ', FileName);
end;

class procedure TBenchmarkRunner.ClearResults;
begin
  FResults := nil;
end;

class function TBenchmarkRunner.GetAllResults: TArray<TBenchmarkResult>;
begin
  Result := Copy(FResults);
end;

end.
