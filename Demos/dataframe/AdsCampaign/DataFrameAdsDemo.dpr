program DataFrameAdsDemo;

{$APPTYPE CONSOLE}
{$R *.res}

uses
	System.SysUtils, System.Diagnostics, Data.DB, FireDAC.Stan.Intf, FireDAC.Stan.Option,
	FireDAC.Stan.Error, FireDAC.UI.Intf, FireDAC.Phys.Intf, FireDAC.Stan.Def, FireDAC.Stan.Pool,
	FireDAC.Stan.Async, FireDAC.Phys, FireDAC.Phys.SQLite, FireDAC.Phys.SQLiteDef, FireDAC.Stan.ExprFuncs,
	FireDAC.Phys.SQLiteWrapper.Stat, FireDAC.ConsoleUI.Wait, FireDAC.Comp.Client, FireDAC.Comp.DataSet,
	FireDAC.DApt,
	Matrix,
	PascalGPT.CUDA,
	PascalGPT.CUDA.Math,
	PascalGPT.Types,
	PascalGPT.DataFrame;

var
	CudaAvailable: Boolean;
	Conn: TFDConnection;
	Query: TFDQuery;
	DF: TDataFrame;
	Provider: TDataFrameProvider;
	TrainProvider, ValProvider: IDataProvider;
	Stopwatch: TStopwatch;
	Batch: TTensorBatch;

begin

	try
		Writeln('================================================================');
		Writeln('    PascalGPT TDataFrame - SQLite Ads Campaign Demo             ');
		Writeln('================================================================');
		Writeln('');
		Writeln('This demo demonstrates how TDataFrame can be used to set up a');
		Writeln('predictive modeling pipeline directly from a relational database.');
		Writeln('It serves as a benchmark comparison to the Pandas implementation.');
		Writeln('We predict whether a specific ad engagement results in a Purchase.');
		Writeln('================================================================');
		Writeln('');
		TCUDAContext.Initialize;
		CudaAvailable := TCUDAContext.IsCUDAAvailable; // double check just in case

		if not CudaAvailable then
		begin
			Writeln('CUDA not available -- GPU Tensor Batch Extraction.');
			Writeln;
		end;

		// Setup FireDAC Connection to the local SQLite database
		Conn := TFDConnection.Create(nil);
		try
			Conn.Params.Add('DriverID=SQLite');
			Conn.Params.Add('Database=ad_campaign_db.sqlite');
			Conn.Connected := True;

			Query := TFDQuery.Create(nil);
			try
				Query.Connection := Conn;

				// Construct the SQL to build the Machine Learning dataset
				// Joining all 4 tables to trace the user journey and extract the target
				Query.SQL.Text := 'SELECT ' + '  u.user_age, u.user_gender, u.country, ' + '  c.duration_days, c.total_budget, '
					 + '  a.ad_platform, a.ad_type, ' + '  e.time_of_day, ' +
					 '  CASE WHEN e.event_type = ''Purchase'' THEN 1 ELSE 0 END AS is_purchase ' + 'FROM ad_events e ' +
					 'JOIN users u ON e.user_id = u.user_id ' + 'JOIN ads a ON e.ad_id = a.ad_id ' +
					 'JOIN campaigns c ON a.campaign_id = c.campaign_id ' + 'ORDER BY e.timestamp ASC;';

				Writeln('--- [BENCHMARK 1: SQL Query & Ingestion] ---');
				Writeln('Executing Predictive SQL JOIN on ad_campaign_db.sqlite...');
				Stopwatch := TStopwatch.StartNew;
				Query.Open;
				Writeln(Format('SQL Query execution completed in %d ms (Rows: %d).', [Stopwatch.ElapsedMilliseconds,
					 Query.RecordCount]));

				Writeln('Ingesting TDataSet into TDataFrame...');
				DF := TDataFrame.Create;
				try
					Stopwatch := TStopwatch.StartNew;
					// Ingest data dynamically relying on Delphi RTTI and Field Types
					DF.LoadFromDataSet(Query);
					Writeln(Format('Data ingested into memory-contiguous columnar storage in %d ms.',
						 [Stopwatch.ElapsedMilliseconds]));

					Writeln('');
					Writeln('--- [Preview First 10 Rows (Raw)] ---');
					DF.Head(10);

					Writeln('');
					Writeln('--- [BENCHMARK 2: Machine Learning Preprocessing] ---');
					Stopwatch := TStopwatch.StartNew;

					// 1. Label Encode categorical string features
					DF.LabelEncode('user_gender', 'gender_class');
					DF.LabelEncode('country', 'country_class');
					DF.LabelEncode('ad_platform', 'platform_class');
					DF.LabelEncode('ad_type', 'type_class');
					DF.LabelEncode('time_of_day', 'time_class');

					// 2. Normalize numeric variables
					DF.Normalize('total_budget');
					DF.Normalize('user_age');
					DF.Normalize('duration_days');

					Writeln(Format('Preprocessing (Label Encoding & Z-Score) completed in %d ms.',
						 [Stopwatch.ElapsedMilliseconds]));

					Writeln('');
					Writeln('--- [Preview First 10 Rows (Processed)] ---');
					DF.Head(10);

					Writeln('');
					Writeln('--- [BENCHMARK 3: Data Shuffling and Splitting] ---');
					Stopwatch := TStopwatch.StartNew;

					Provider := TDataFrameProvider.Create(DF);
					try
						Provider.Shuffle;
						Provider.Split(0.8, TrainProvider, ValProvider);

						Writeln(Format('Shuffled and Split into 80%% Training / 20%% Validation in %d ms.',
							 [Stopwatch.ElapsedMilliseconds]));
						Writeln(Format('Training Rows: %d, Validation Rows: %d', [TrainProvider.RowCount, ValProvider.RowCount]));

						Writeln('');
						Writeln('--- [BENCHMARK 4: GPU Tensor Batch Extraction] ---');

						// Note: This function requires a CUDA capable GPU to succeed based on TDataFrame internals
						if CudaAvailable then
						begin
							try
								Stopwatch := TStopwatch.StartNew;
								Batch := TrainProvider.GetBatch(0, 128, ['user_age', 'total_budget', 'duration_days', 'gender_class',
									 'country_class', 'platform_class', 'type_class', 'time_class'], ['is_purchase']);
								try
									Writeln(Format('Extracted [BatchSize=128] Tensor and moved to GPU in %d ms.',
										 [Stopwatch.ElapsedMilliseconds]));
									Writeln(Format(' - Features Matrix: [%d cols x %d rows]',
										 [Batch.Features.Width, Batch.Features.Height]));
									Writeln(Format(' - Targets Matrix:  [%d cols x %d rows]',
										 [Batch.Targets.Width, Batch.Targets.Height]));
									Writeln('');
									Writeln('Dataset is now fully prepared for Dolphin Pascal GPT training pipeline!');
								finally
									Batch.Free;
								end;
							except
								on E: Exception do
								begin
									Writeln('----------------------------------------------------------------');
									Writeln('Note: GPU Extraction Skipped. CUDA is likely not available or');
									Writeln('not initialized on this machine.');
									Writeln('Exception Detail: ' + E.Message);
									Writeln('----------------------------------------------------------------');
								end;
							end;
						end;

					finally
						Provider.Free; // Here only frees the Provider
					end;

				finally
					DF.Free;
				end;

			finally
				Query.Free;
			end;
		finally
			Conn.Free;
		end;

	except
		on E: Exception do
			Writeln(E.ClassName, ': ', E.Message);
	end;

	Writeln('');
	Writeln('Press Enter to exit...');
	Readln;

end.
