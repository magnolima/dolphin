program DataFrameFipeDemo;

{$APPTYPE CONSOLE}
{$R *.res}

uses
	System.SysUtils,
	System.Diagnostics,
	System.Math,
	System.Generics.Defaults,
	System.Generics.Collections,
	Matrix,
	PascalGPT.CUDA,
	PascalGPT.CUDA.Math,
	PascalGPT.Types,
	PascalGPT.DataFrame;

var
	CudaAvailable: Boolean;
	DF: TDataFrame;
	Provider: TDataFrameProvider;
	TrainProvider, ValProvider: IDataProvider;
	Stopwatch: TStopwatch;
	Batch: TTensorBatch;
	CSVFile: string;
	//
	SearchTerm, ModelName, Brand: string;
	SearchIndices: TArray<Integer>;
	ModelYears, ModelPrices, ModelPricesFmt: TArray<Int32>;
	ModelPricesFmtStr: TArray<string>;
	YearIndices: TArray<Integer>;
	Year, Price: Int32;
	PrevPrice: Int32;
	Variation: Double;
	Temp: Integer;
	// Original stats saved before normalization (needed to denormalize for display)
	AnoModeloMean, AnoModeloStd: Double;
	ValorCentavosMean, ValorCentavosStd: Double;

begin
	try
		Writeln('===================================================================');
		Writeln('    Dolphin TDataFrame - FipeX Dataset Demo                   ');
		Writeln('===================================================================');
		Writeln('');
		Writeln('Esta demonstração mostra como o TDataFrame pode carregar um arquivo ');
		Writeln('CSV grande, processar (codificar rótulos, normalizar) e preparar ');
		Writeln('lotes para aprendizado de máquina..');
		Writeln('===================================================================');
		Writeln('');

		TCUDAContext.Initialize;
		CudaAvailable := TCUDAContext.IsCUDAAvailable;

		if not CudaAvailable then
		begin
			Writeln('[ATENÇÃO] CUDA não disponível -- Extração de Tensores em Lote por GPU será pulado.');
			Writeln;
		end;

		CSVFile := 'fipex-prices-latest.csv';
		if not FileExists(CSVFile) then
		begin
			Writeln('Erro: CSV não encontrado (', CSVFile, ')');
			Exit;
		end;

		if SizeOf(Pointer) = 4 then
		begin
			Writeln('Erro: este dataset é muito grande para um processo de memória Win32.');
			Writeln('Compile DataFrameFipeDemo como Win64.');
			Exit;
		end;

		DF := TDataFrame.Create;
		try
			// Predeclare column types so CSV parsing avoids unnecessary string storage.
			DF.AddColumn<string>('codigo_fipe', ctString);
			DF.AddColumn<string>('nome_modelo', ctString);
			DF.AddColumn<string>('nome_marca', ctString);
			DF.AddColumn<string>('nome_combustivel', ctString);
			DF.AddColumn<Int32>('ano_modelo', ctInt32);
			DF.AddColumn<Int32>('valor_centavos', ctInt32);
			DF.AddColumn<string>('valor_formatado', ctString);
			DF.AddColumn<Int32>('mes_referencia', ctInt32);
			DF.AddColumn<Int32>('ano_referencia', ctInt32);

			Writeln('--- [BENCHMARK 1: Ingestão CSV] ---');
			Writeln('Carregando ', CSVFile, ' em TDataFrame (separador por Tab)...');
			Stopwatch := TStopwatch.StartNew;

			// fipex-prices-latest.csv uses tab separator (#9)
			DF.LoadFromCSV(CSVFile, #9);

			Writeln(Format('Carregadas %d linhas e %d colunas em %d ms.', [DF.RowCount, DF.ColCount,
				 Stopwatch.ElapsedMilliseconds]));

			Writeln('');
			Writeln('--- [Colunas Disponíveis] ---');
			Writeln('Lista de colunas após carga:');
			Writeln('  codigo_fipe (string)      - FIPE code');
			Writeln('  nome_modelo (string)      - Model name');
			Writeln('  nome_marca (string)       - Brand name');
			Writeln('  nome_combustivel (string) - Fuel type');
			Writeln('  ano_modelo (int32)        - Model year');
			Writeln('  valor_centavos (int32)    - Price in cents');
			Writeln('  valor_formatado (string)  - Formatted price');
			Writeln('  mes_referencia (int32)    - Reference month');
			Writeln('  ano_referencia (int32)    - Reference year');
			Writeln('');

			Writeln('--- [Primeira 3 linhas (Dados crus antes do processamento)] ---');
			DF.Head(3);

			Writeln('');
			Writeln('--- [Validação da qualidade de dados] ---');
			Writeln('Procurando por NULL/dados inválidos:');
			DF.ReportDataQuality;
			Writeln('');

			Writeln('');
			Writeln('--- [Estatística para dataset Fipe] ---');
			Writeln('Total de registros: ', DF.RowCount);

			Writeln('');
			Writeln('--- [BENCHMARK 2: Preprocessamento de Aprendizado de Máquina (ML)] ---');
			Writeln('Passo 1: Codificação de etiquetas (convertendo strings em IDs inteiros)');
			Stopwatch := TStopwatch.StartNew;

			// Label Encode categorical features
			DF.LabelEncode('nome_marca', 'marca_class');
			DF.LabelEncode('nome_modelo', 'modelo_class');
			DF.LabelEncode('codigo_fipe', 'fipe_class');
			DF.LabelEncode('nome_combustivel', 'combustivel_class');

			Writeln(Format('  Completo em %d ms', [Stopwatch.ElapsedMilliseconds]));

			// Now we can calculate the unique counts using the LabelEncoded columns max value
			Writeln('');
			Writeln('Passo 2: Contagem de Categorias');
			Writeln('  Total de marcas: ', Round(DF.Col<Int32>('marca_class').Max) + 1);
			Writeln('  Total de modelos: ', Round(DF.Col<Int32>('modelo_class').Max) + 1);
			Writeln('  Total de códigos FIPE: ', Round(DF.Col<Int32>('fipe_class').Max) + 1);

			// Period of Reference Min/Max
			if DF.HasColumn('ano_referencia') then
			begin
				Writeln('');
				Writeln('Passo 3: Faixa do Período de Referência');
				Writeln('  Ano Referência Min: ', Round(DF.Col<Int32>('ano_referencia').Min));
				Writeln('  Ano Referência Max: ', Round(DF.Col<Int32>('ano_referencia').Max));
			end;

			Writeln('');
			Writeln('Passo 4: Normalização (conversão para z-scores com media=0, desvio padrao=1)');
			Writeln('  NOTA: Normalização converte Int32 -> Float32. NULL convertidos em 0.');
			Writeln('  Colunas com dados NULL mostrarão z-scores negativos para estes valores.');
			Stopwatch := TStopwatch.StartNew;

			if DF.HasColumn('ano_modelo') then
			begin
				// Save original stats BEFORE normalization so we can denormalize for display later
				AnoModeloMean := DF.Col<Int32>('ano_modelo').Mean;
				AnoModeloStd  := DF.Col<Int32>('ano_modelo').StdDev;
				Writeln('  - Normalizing ano_modelo...');
				DF.Normalize('ano_modelo');
			end;
			if DF.HasColumn('valor_centavos') then
			begin
				// Save original stats BEFORE normalization so we can denormalize for display later
				ValorCentavosMean := DF.Col<Int32>('valor_centavos').Mean;
				ValorCentavosStd  := DF.Col<Int32>('valor_centavos').StdDev;
				Writeln('  - Normalizing valor_centavos...');
				DF.Normalize('valor_centavos');
			end;
			if DF.HasColumn('ano_referencia') then
			begin
				Writeln('  - Normalizing ano_referencia...');
				DF.Normalize('ano_referencia');
			end;

			Writeln(Format('  Completed in %d ms', [Stopwatch.ElapsedMilliseconds]));

			Writeln('');
			Writeln('--- [Prévias de 3 Linhas processadas (após normalização de dados)] ---');
			Writeln('NOTA: Valores mostrados são z-scores (média=0, desvio padrão=1). Valores negativos estão');
			Writeln('      abaixo da média, valores positivos estão acima.');
			DF.Head(3);

			Writeln('');
			Writeln('--- [Estatística de Coluna Normalizada] ---');
			if DF.HasColumn('ano_modelo') and (DF.Col<Single>('ano_modelo').ColumnType = ctFloat32) then
			begin
				Writeln(Format('ano_modelo:   Mean=%.2f, StdDev=%.2f, Min=%.2f, Max=%.2f', [DF.Col<Single>('ano_modelo').Mean,
					 DF.Col<Single>('ano_modelo').StdDev, DF.Col<Single>('ano_modelo').Min, DF.Col<Single>('ano_modelo').Max]));
			end;
			if DF.HasColumn('valor_centavos') and (DF.Col<Single>('valor_centavos').ColumnType = ctFloat32) then
			begin
				Writeln(Format('valor_centavos: Mean=%.2f, StdDev=%.2f, Min=%.2f, Max=%.2f',
					 [DF.Col<Single>('valor_centavos').Mean, DF.Col<Single>('valor_centavos').StdDev,
					 DF.Col<Single>('valor_centavos').Min, DF.Col<Single>('valor_centavos').Max]));
			end;

			Writeln('');
			Writeln('--- [BENCHMARK 3: Embaralhamento e divisão de dados (Shuffling/Splitting)] ---');
			Stopwatch := TStopwatch.StartNew;

			Provider := TDataFrameProvider.Create(DF);
			try
				Provider.Shuffle;
				Provider.Split(0.8, TrainProvider, ValProvider);

				Writeln(Format('Embaralhado e dividido em 80% para treinamento e 20% para validação em %d ms.',
					 [Stopwatch.ElapsedMilliseconds]));
				Writeln(Format('Linhas de treinamento: %d, Linhas de validação: %d', [TrainProvider.RowCount, ValProvider.RowCount]));

				Writeln('');
				Writeln('--- [BENCHMARK 4: Extração em Lote de Tensores em GPU] ---');

				if CudaAvailable then
				begin
					try
						Stopwatch := TStopwatch.StartNew;
						// Feature cols: 'marca_class', 'combustivel_class', 'ano_modelo', 'ano_referencia', 'mes_referencia'
						// Target cols: 'valor_centavos'
						Batch := TrainProvider.GetBatch(0, 128, ['marca_class', 'combustivel_class', 'ano_modelo',
							 'ano_referencia'], ['valor_centavos']);
						try
							Writeln(Format('Extracted [BatchSize=128] Tensor and moved to GPU in %d ms.',
								 [Stopwatch.ElapsedMilliseconds]));
							Writeln(Format(' - Features Matrix: [%d cols x %d rows]', [Batch.Features.Width, Batch.Features.Height]));
							Writeln(Format(' - Targets Matrix:  [%d cols x %d rows]', [Batch.Targets.Width, Batch.Targets.Height]));
							Writeln('');
							Writeln('O conjunto de dados agora está totalmente preparado para o pipeline de treinamento do framework Dolphin!');
						finally
							Batch.Free;
						end;
					except
						on E: Exception do
						begin
							Writeln('----------------------------------------------------------------');
							Writeln('Note: a extração por GPU foi ignorada. É provável que o CUDA não esteja disponível ou');
							Writeln('Detalhe de erro: ' + E.Message);
							Writeln('----------------------------------------------------------------');
						end;
					end;
				end;

			finally
				Provider.Free;
			end;

			// Additional features after main demo - BEFORE DF is freed
			Writeln('');
			Writeln('================================================================');
			Writeln('Recursos adicionais de exploração de dados');
			Writeln('================================================================');
			Writeln('');

			// Feature 1: Top 10 most expensive and cheapest cars
			Writeln('--- [Os 10 carros mais caros e mais baratos] ---');

			var
				TopExpensiveIndices, TopCheapestIndices: TArray<Integer>;
			var
				I, Idx, J: Integer;

			// Since 'valor_centavos' is normalized, 0 cents becomes a negative z-score (approx -0.42)
			// Filter out these invalid 0-cent rows by requiring value > -0.41 (Z-Score)
			TopExpensiveIndices := DF.GetTopN('valor_centavos', -0.41, 'valor_centavos', 10, [], False);
			TopCheapestIndices := DF.GetTopN('valor_centavos', -0.41, 'valor_centavos', 10, [], True);

			Writeln('Mais Caros:');
			Writeln(Format('%-30s %-20s %-10s %s', ['Model', 'Brand', 'Year', 'Price']));
			Writeln(StringOfChar('-', 90));
			for I := 0 to Min(9, Length(TopExpensiveIndices) - 1) do
			begin
				Idx := TopExpensiveIndices[I];
				// Access normalized columns as Single - denormalize for display
				// Original = normalized * std + mean
				Writeln(Format('%-30s %-20s %-10d R$ %s', [DF.Col<string>('nome_modelo')[Idx],
					 DF.Col<string>('nome_marca')[Idx],
					 Round(AnoModeloStd * DF.Col<Single>('ano_modelo')[Idx] + AnoModeloMean),
					 DF.Col<string>('valor_formatado')[Idx]]));
			end;

			Writeln('');
			Writeln('Mais Baratos:');
			Writeln(Format('%-30s %-20s %-10s %s', ['Model', 'Brand', 'Year', 'Price']));
			Writeln(StringOfChar('-', 90));
			for I := 0 to Min(9, Length(TopCheapestIndices) - 1) do
			begin
				Idx := TopCheapestIndices[I];
				Writeln(Format('%-30s %-20s %-10d R$ %s', [DF.Col<string>('nome_modelo')[Idx],
					 DF.Col<string>('nome_marca')[Idx],
					 Round(AnoModeloStd * DF.Col<Single>('ano_modelo')[Idx] + AnoModeloMean),
					 DF.Col<string>('valor_formatado')[Idx]]));
			end;

			Writeln('');
			Writeln('');
			Writeln('--- [Pesquisa de preços de modelos] ---');

			// Feature 2: Interactive search

			begin
				Write('Escolha um modelo (ou pressione Enter para pular): ');
				Readln(SearchTerm);

				if SearchTerm <> '' then
				begin
					SearchIndices := DF.SearchContains('nome_modelo', SearchTerm);

					if Length(SearchIndices) = 0 then
					begin
						Writeln(Format('Nenhum modelo encontrado contendo "%s"', [SearchTerm]));
					end
					else
					begin
						Writeln(Format('Encontrado %d modelos como "%s"', [Length(SearchIndices), SearchTerm]));
						Writeln('');

						// Get first matching model's details
						Idx := SearchIndices[0];
						ModelName := DF.Col<string>('nome_modelo')[Idx];
						Brand := DF.Col<string>('nome_marca')[Idx];

						Writeln('================================================================');
						Writeln(Format('Model: %s', [ModelName]));
						Writeln(Format('Brand: %s', [Brand]));
						Writeln('');

						// Collect all rows for this model
						SetLength(ModelYears, 0);
						SetLength(ModelPrices, 0);
						SetLength(ModelPricesFmt, 0);
						SetLength(ModelPricesFmtStr, 0);

						// Iterate only the rows already found by SearchContains (avoids full 9M row scan)
						for I := 0 to High(SearchIndices) do
						begin
							var PhysRow := SearchIndices[I];
							// Denormalize valor_centavos using pre-normalization stats (calling .StdDev inside
							// the loop would recompute over 9M rows per iteration, causing a severe hang)
							var NormalizedPrice: Single := DF.Col<Single>('valor_centavos')[PhysRow];
							var OriginalPrice: Int32 := Round(ValorCentavosStd * NormalizedPrice + ValorCentavosMean);

							if OriginalPrice > 0 then
							begin
								SetLength(ModelYears, Length(ModelYears) + 1);
								SetLength(ModelPrices, Length(ModelPrices) + 1);
								SetLength(ModelPricesFmtStr, Length(ModelPricesFmtStr) + 1);

								// Denormalize ano_modelo from z-score back to original year using saved pre-normalization stats
								ModelYears[High(ModelYears)] := Round(AnoModeloStd * DF.Col<Single>('ano_modelo')[PhysRow] + AnoModeloMean);
								ModelPrices[High(ModelPrices)] := OriginalPrice;
								ModelPricesFmtStr[High(ModelPricesFmtStr)] := DF.Col<string>('valor_formatado')[PhysRow];
							end;
						end;

						if Length(ModelYears) = 0 then
						begin
							Writeln('Sem dados de preço para este modelo.');
						end
						else
						begin
							// Create year indices for sorting
							SetLength(YearIndices, Length(ModelYears));
							for I := 0 to High(ModelYears) do
								YearIndices[I] := I;

							// Sort indices by year (ascending) using O(n log n) quicksort
							TArray.Sort<Integer>(YearIndices, TComparer<Integer>.Construct(
								function(const A, B: Integer): Integer
								begin
									Result := ModelYears[A] - ModelYears[B];
								end));

							Writeln('Evolução do preço por ano:');
							Writeln(Format('%-8s %-15s %-15s', ['Ano', 'Preço', 'Variação']));
							Writeln(StringOfChar('-', 45));

							PrevPrice := 0;
							for I := 0 to High(YearIndices) do
							begin
								Year := ModelYears[YearIndices[I]];
								Price := ModelPrices[YearIndices[I]];

								if PrevPrice > 0 then
									Variation := ((Price - PrevPrice) * 100.0) / PrevPrice
								else
									Variation := 0.0;

								Writeln(Format('%-8d %-15s %-15s', [Year, ModelPricesFmtStr[YearIndices[I]],
									 Format('%+.2f%%', [Variation])]));
								PrevPrice := Price;
							end;
						end;
					end;
				end;
			end;

		finally
			DF.Free;
		end;

	except
		on E: Exception do
			Writeln(E.ClassName, ': ', E.Message);
	end;

	Writeln('');
	Writeln('Pressione Enter para sair...');
	Readln;

end.
