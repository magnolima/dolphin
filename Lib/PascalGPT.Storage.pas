{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.
	
	Storage methods for PascalGPT

	Features:

	- Export HunggingFace merges and vocabulary
	- Export NumPy compatible binary
	- Using SQLite for memory control (slow but work)

	# PascalGPT.BPEStorage v0.11.2  API: 2025-11-12

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(rows, cols). Source:	https://github.com/mikerabat/mrmath/wiki
	=============================================================================== }
unit PascalGPT.Storage;

interface

uses
	FireDAC.Stan.ExprFuncs,
	FireDAC.Stan.Intf,
	FireDAC.Comp.Client,
	FireDAC.Stan.Def,
	FireDAC.Stan.Async,
	FireDAC.DApt,
	FireDAC.Stan.Param,
	FireDAC.Phys.SQLite,
	FireDAC.Phys.SQLiteDef,
	FireDAC.UI.Intf,
	FireDAC.Comp.BatchMove,
	FireDAC.Phys.SQLiteWrapper.Stat,
	Data.DB,
	Matrix,
	PascalGPT.Types,
	System.SysUtils,
	System.Classes,
	System.Generics.Collections,
	System.IOUtils,
	System.JSON,
	System.JSON.Types,
	System.JSON.Writers,
	System.TypInfo;

type
	TPascalGPTStorage = class
	private
		class var TokenCache: TDictionary<string, Integer>;
		class var MergeCache: TDictionary<string, Integer>;
		class procedure EnsureTokenCache;
		class procedure EnsureMergeCache;
		class procedure SetupDatabase(var AConnection: TFDConnection; const ADatabase: String);
		class function OpenEmbeddingsDatabase: Boolean;
		class function OpenTokensDatabase: Boolean; static;
		class function OpenWordsFrequencyDatabase: Boolean; static;
		class procedure DeleteTokensAndMergeCache;
		class var FCacheDir: string;
		class procedure DeleteDBFiles(const AName: string);
	public
		// S9: folder holding this model's cache DBs (model\<dataset>\cache\). Empty = working folder
		// (legacy behaviour, kept for the other demos). Set it before any database is opened.
		class procedure SetCacheDir(const ADir: string);
		class property CacheDir: string read FCacheDir;
		class function DBFile(const AName: string): string;
		class var ConnWordsFrequency: TFDConnection;
		class var ConnTokens: TFDConnection;
		class var ConnEmbeddings: TFDConnection;

		class destructor Destroy;
		// --- Databases ---
		class procedure TryCreateEmbeddingCache(AConfig: TEmbeddingConfig);
		class function TryCreateTokensCache: Boolean;
		class function TryCreateWordFrequencyCache: Boolean;
		class procedure SaveToken(const Token: string; const Id: Integer);
		class procedure SaveMerge(const TokenA, TokenB: string; const MergeOrder: Integer);
		class procedure ResetCachedDatabases;
		class function VerifyCachedEmbeddings(out Meta: TEmbeddingConfig): Boolean;
		class procedure UpdateCachedEmbeddingsMeta(const AConfig: TEmbeddingConfig);
		class procedure LoadEmbeddingsFromDB(const AConfig: TEmbeddingConfig;
			 out ATokenDictionary: TDictionary<Integer, string>; out AWeights: TDoubleMatrix);
		class procedure ShowFirstEmbeddings(Count: Integer = 5); static;
		class procedure FlushWordsFrequency(const AWordBatch: TDictionary<string, Integer>);
		class procedure CloseDatabases;
		class procedure CloseDatabase(const AConnectionType: TDatabaseType);
		class function RowCount(const AConnectionType: TDatabaseType): Integer;
		/// ---
		class procedure SaveEmbedding(TokenID: Integer; const TokenText: string; const Embedding: TArray<Double>);
		class procedure ExportEmbeddingsToNPY(const FileName: string);
		class procedure StoreEmbeddingsToCache(const AConfig: TEmbeddingConfig;
			 const ATokenDictionary: TDictionary<Integer, string>; AWeights: TDoubleMatrix); static;
		class procedure StoreTrainingSequences(const TrainData, ValData: TArray < TArray < Integer >> );
		class function LoadTrainingSequences(out TrainData, ValData: TArray < TArray < Integer >> ): Boolean;
		class function LoadMergesFromDB(out AIdToBytes: TArray<TBytes>): TStringList;
	end;

implementation

{ TPascalGPTStorage }

class destructor TPascalGPTStorage.Destroy;
begin
	if Assigned(ConnTokens) then
		ConnTokens.Free;
	if Assigned(ConnWordsFrequency) then
		ConnWordsFrequency.Free;
	if Assigned(ConnEmbeddings) then
		ConnEmbeddings.Free;
end;

class procedure TPascalGPTStorage.SetCacheDir(const ADir: string);
begin
	CloseDatabases;
	FCacheDir := ADir;
	if FCacheDir <> '' then
		ForceDirectories(FCacheDir);
end;

class function TPascalGPTStorage.DBFile(const AName: string): string;
begin
	if FCacheDir = '' then
		Result := AName
	else
		Result := TPath.Combine(FCacheDir, AName);
end;

// SQLite runs in WAL mode: a stale -wal/-shm left next to a deleted database must go too.
class procedure TPascalGPTStorage.DeleteDBFiles(const AName: string);
var
	F, Ext: string;
begin
	for Ext in TArray<string>.Create('', '-wal', '-shm') do
	begin
		F := DBFile(AName) + Ext;
		if FileExists(F) and (not DeleteFile(F)) then
			Writeln(Format('Could not delete "%s" (in use?)', [F]));
	end;
end;

class function TPascalGPTStorage.TryCreateWordFrequencyCache: Boolean;
begin
	Result := False;
	if OpenWordsFrequencyDatabase() then
		try
			// Use IF NOT EXISTS to allow loading from existing cache
			ConnWordsFrequency.ExecSQL('CREATE TABLE IF NOT EXISTS word_frequency ( ' +
				'  word TEXT PRIMARY KEY, ' +
				'  frequency INTEGER NOT NULL DEFAULT 0);');
			Result := True;
		except
			CloseDatabase(dtWordsFrequency);
			raise;
		end;
end;

class procedure TPascalGPTStorage.CloseDatabases;
begin
	CloseDatabase(dtWordsFrequency);
	CloseDatabase(dtTokens);
	CloseDatabase(dtEmbeddings);
end;

class procedure TPascalGPTStorage.CloseDatabase(const AConnectionType: TDatabaseType);
begin
	case AConnectionType of
		dtWordsFrequency:
			if Assigned(ConnWordsFrequency) then
			begin
				ConnWordsFrequency.Close;
				FreeAndNil(ConnWordsFrequency);
			end;
		dtTokens:
			if Assigned(ConnTokens) then
			begin
				if Assigned(TokenCache) then
				begin
					TokenCache.Free;
					TokenCache := nil;
				end;

				MergeCache.Free;
				MergeCache := nil;
				ConnTokens.Close;
				FreeAndNil(ConnTokens);
			end;
		dtEmbeddings:
			if Assigned(ConnEmbeddings) then
			begin
				ConnEmbeddings.Close;
				FreeAndNil(ConnEmbeddings);
			end;
	end;
end;

class procedure TPascalGPTStorage.SetupDatabase(var AConnection: TFDConnection; const ADatabase: String);
begin
	AConnection := TFDConnection.Create(nil);
	AConnection.Params.DriverID := 'SQLite';
	AConnection.Params.Database := ADatabase;
	AConnection.Params.Add('StringFormat=Unicode');
	AConnection.Params.Add('LockingMode=Normal');
	AConnection.Params.Add('Pooled=False');
	// F30: FireDAC trims trailing spaces from strings by default, so the space token (and any token ending
	// in a space) was stored as '' and came back empty: decoding after a reload lost every space.
	AConnection.FormatOptions.StrsTrim := False;
	AConnection.Connected := True;
	AConnection.ExecSQL('PRAGMA encoding = "UTF-8";');
	AConnection.ExecSQL('PRAGMA journal_mode = WAL;');
	AConnection.ExecSQL('PRAGMA synchronous = NORMAL;');
end;

class function TPascalGPTStorage.OpenEmbeddingsDatabase: Boolean;
begin
	if Assigned(ConnEmbeddings) and (ConnEmbeddings.Connected) then
	begin
		Result := True;
		Exit;
	end;
	Result := False;
	try
		SetupDatabase(ConnEmbeddings, DBFile(EMBEDDINGS_DB));
		Result := True;
	except
		raise Exception.Create('Embeddings database could not be created or opened.');
	end;
end;

class function TPascalGPTStorage.OpenTokensDatabase: Boolean;
begin
	if Assigned(ConnTokens) and (ConnTokens.Connected) then
	begin
		Result := True;
		Exit;
	end;
	Result := False;
	try
		SetupDatabase(ConnTokens, DBFile(TOKENIZATION_DB));
		Result := True;
	except
		raise Exception.Create('Tokenization database could not be created or opened.');
	end;
end;

class function TPascalGPTStorage.OpenWordsFrequencyDatabase: Boolean;
begin
	if Assigned(ConnWordsFrequency) and (ConnWordsFrequency.Connected) then
	begin
		Result := True;
		Exit;
	end;
	Result := False;
	try
		SetupDatabase(ConnWordsFrequency, DBFile(WORDSFREQUENCY_DB));
		Result := True;
	except
		raise Exception.Create('WordsFrequency database could not be created or opened.');
	end;
end;

class function TPascalGPTStorage.TryCreateTokensCache: Boolean;
begin
	Result := False;
	if OpenTokensDatabase() then
	begin
		try
			// Create tables if not exist
			ConnTokens.ExecSQL('CREATE TABLE IF NOT EXISTS tokens (token TEXT PRIMARY KEY, id INTEGER);');
			ConnTokens.ExecSQL
				 ('CREATE TABLE IF NOT EXISTS merges (token_a TEXT, token_b TEXT, merge_order INTEGER, PRIMARY KEY(token_a, token_b));');

			// Initialize caches
			EnsureTokenCache;
			EnsureMergeCache;
			Result := True;
		finally
			// CloseDatabase(dtTokens);
		end;
	end;
end;

class procedure TPascalGPTStorage.TryCreateEmbeddingCache(AConfig: TEmbeddingConfig);
begin
	if OpenEmbeddingsDatabase() then
	begin
		try
			// Create embeddings table
			ConnEmbeddings.ExecSQL('CREATE TABLE IF NOT EXISTS Embeddings (' + '  TokenID INTEGER PRIMARY KEY, ' +
				 '  TokenText TEXT, ' + '  Embedding BLOB' + ');');

			// Create meta table — extended for reproducibility
			ConnEmbeddings.ExecSQL('CREATE TABLE IF NOT EXISTS Meta (' + '  ID INTEGER PRIMARY KEY AUTOINCREMENT, ' +
				 '  Date TEXT NOT NULL, ' + '  Source TEXT NOT NULL, ' + '  VocabSize INTEGER, ' + '  EmbedDim INTEGER, ' +
				 '  MaxSeqLength INTEGER, ' + '  ActivationType Integer, ' + '  BroadcastAxis Integer, ' + '  InitScale REAL, '
				 + '  Notes TEXT, ' + // <- vírgula adicionada
				 '  ModelStage TEXT DEFAULT ''embeddings''' + ');' +
				 'INSERT INTO Meta (Id, Date, Source, VocabSize, EmbedDim, MaxSeqLength, ActivationType, BroadcastAxis, InitScale, Notes, ModelStage) '
				 + 'VALUES (1, :Date, :Source, :VocabSize, :EmbedDim, :MaxSeqLength, :ActivationType, :BroadcastAxis, :InitScale, :Notes, :ModelStage) '
				 + 'ON CONFLICT(id) DO NOTHING;', [FormatDateTime('yyyy-mm-dd hh:nn:ss', Now), AConfig.Source,
				 AConfig.VocabSize, AConfig.EmbedDim, AConfig.MaxSeqLength, Ord(AConfig.ActivationType),
				 Ord(AConfig.BroadcastAxis), AConfig.InitScale, 'Initial embedding setup', 'embeddings']);

			// ConnEmbeddings.Commit;

		finally
			// CloseDatabase(dtEmbeddings);
		end;
	end;
end;

class function TPascalGPTStorage.VerifyCachedEmbeddings(out Meta: TEmbeddingConfig): Boolean;
var
	Q: TFDQuery;
	Resp: string;
	LoadFromCache: Boolean;
begin
	Result := False;
	// Meta is an "out" parameter: its incoming contents are undefined (callers pass an uninitialized
	// local). Clear it BEFORE TryCreateEmbeddingCache, which seeds the Meta table from it when the table
	// is empty; seeding it with stack garbage made the next run report a bogus cached model
	// (e.g. VocabSize 1935522743, EmbedDim 32758) and crash if the user accepted it.
	LoadFromCache := False;
	Meta := Default(TEmbeddingConfig);
	TryCreateEmbeddingCache(Meta);

	OpenEmbeddingsDatabase();

	Q := TFDQuery.Create(nil);
	try
		Q.Connection := ConnEmbeddings;
		Q.SQL.Text := 'SELECT * FROM Meta ORDER BY ID DESC LIMIT 1';
		Q.Open;
		if not Q.IsEmpty then
		begin
			Meta.VocabSize := Q.FieldByName('VocabSize').AsInteger;
			Meta.EmbedDim := Q.FieldByName('EmbedDim').AsInteger;
			Meta.MaxSeqLength := Q.FieldByName('MaxSeqLength').AsInteger;
			Meta.ActivationType := TActivationType.FromInteger(Q.FieldByName('ActivationType').AsInteger);
			Meta.BroadcastAxis := TBroadcastAxis.FromInteger(Q.FieldByName('BroadcastAxis').AsInteger);
			Meta.InitScale := Q.FieldByName('InitScale').AsFloat;
			Meta.Source := Q.FieldByName('Source').AsString;
			Meta.ModelStage := Q.FieldByName('ModelStage').AsString;
			Meta.LoadFromCache := LoadFromCache;
		end;
		// Accept only a plausible configuration (older runs may have stored a garbage row)
		Result := (Meta.EmbedDim > 0) and (Meta.EmbedDim <= 65536) and (Meta.VocabSize > 0) and
			(Meta.VocabSize <= 1000000) and (Meta.MaxSeqLength > 0) and (Meta.MaxSeqLength <= 1048576);
	finally
		Q.Close;
		Q.Free;
	end;
end;

class procedure TPascalGPTStorage.DeleteTokensAndMergeCache;
begin
	if Assigned(TokenCache) then
		FreeAndNil(TokenCache);
	if Assigned(MergeCache) then
		FreeAndNil(MergeCache);

	DeleteDBFiles(TOKENIZATION_DB);
	DeleteDBFiles(WORDSFREQUENCY_DB);
end;

class procedure TPascalGPTStorage.ResetCachedDatabases;
begin
	CloseDatabase(dtEmbeddings);
	CloseDatabase(dtWordsFrequency);
	CloseDatabase(dtTokens);
	try
		DeleteDBFiles(EMBEDDINGS_DB);

		DeleteTokensAndMergeCache;

	except
		raise;
	end;
end;

class procedure TPascalGPTStorage.UpdateCachedEmbeddingsMeta(const AConfig: TEmbeddingConfig);
begin
	if not Assigned(ConnEmbeddings) then
	begin
		OpenEmbeddingsDatabase();
	end;

	// Update metadata for this run
	// Id = 1 as we are controlling always only one table per turn and
	// we are NOT controlling the Embedding tables, so this is just for the Meta table
	ConnEmbeddings.ExecSQL
		 ('UPDATE Meta SET Date=:Date,Source=:Source,VocabSize=:VocabSize,EmbedDim=:EmbedDim,MaxSeqLength=:MaxSeqLength,' +
		 'ActivationType=:ActivationType,BroadcastAxis=:BroadcastAxis,InitScale=:InitScale,Notes=:Notes,ModelStage=:ModelStage '
		 + 'WHERE ID=1', [FormatDateTime('yyyy-mm-dd hh:nn:ss', Now), AConfig.Source, AConfig.VocabSize, AConfig.EmbedDim,
		 AConfig.MaxSeqLength, Ord(AConfig.ActivationType), Ord(AConfig.BroadcastAxis), AConfig.InitScale,
		 'Embeddings processed', 'embeddings']);

	Writeln('Cached Embeddings updated.');
end;

class procedure TPascalGPTStorage.EnsureTokenCache;
begin
	if not Assigned(TokenCache) then
		TokenCache := TDictionary<string, Integer>.Create;
end;

class procedure TPascalGPTStorage.EnsureMergeCache;
begin
	if not Assigned(MergeCache) then
		MergeCache := TDictionary<string, Integer>.Create;
end;

class function TPascalGPTStorage.RowCount(const AConnectionType: TDatabaseType): Integer;
var
	LConnection: TFDConnection;
	SQL: String;
begin
	Result := 0;
	LConnection := nil;
	case AConnectionType of
		dtWordsFrequency:
			begin
				LConnection := ConnWordsFrequency;
				SQL := 'word_frequency;';
			end;
		dtTokens:
			begin
				LConnection := ConnTokens;
				SQL := 'tokens';
			end;
		dtEmbeddings:
			begin
				LConnection := ConnEmbeddings;
				SQL := 'embeddings;';
			end;
	end;

	if Assigned(LConnection) then
	begin
		LConnection.Connected := True;
		var
		Query := TFDQuery.Create(nil);
		try
			Query.Connection := LConnection;
			Query.SQL.Text := 'select COUNT(*) FROM ' + SQL;
			Query.Open;
			Result := Query.Fields[0].AsInteger;
		finally
			Query.Free;
		end;
	end;
end;

class procedure TPascalGPTStorage.SaveToken(const Token: string; const Id: Integer);
begin
	EnsureTokenCache;

	if TokenCache.ContainsKey(Token) then
		Exit;
	try
		ConnTokens.ExecSQL('INSERT OR IGNORE INTO tokens (token, id) VALUES (?, ?);', [Token, Id]);
	except
		on e: Exception do
			e.Message := 'Erro token ' + Token + ' ' + Id.ToString;
	end;
	TokenCache.Add(Token, Id);
end;

class procedure TPascalGPTStorage.SaveEmbedding(TokenID: Integer; const TokenText: string;
	 const Embedding: TArray<Double>);
var
	Stream: TMemoryStream;
	Query: TFDQuery;
	D: Double;
begin
	if not Assigned(ConnEmbeddings) then
		raise Exception.Create('Database connection not initialized.');

	Stream := TMemoryStream.Create;
	Query := TFDQuery.Create(nil);
	try
		for D in Embedding do
		begin
			Stream.WriteBuffer(D, SizeOf(Double));
		end;
		Stream.Position := 0;

		Query.Connection := ConnEmbeddings;
		Query.SQL.Text :=
			 'INSERT OR REPLACE INTO Embeddings (TokenID, TokenText, Embedding) VALUES (:TokenID, :TokenText, :Embedding);';
		Query.ParamByName('TokenID').AsInteger := TokenID;
		Query.ParamByName('TokenText').AsString := TokenText;
		Query.ParamByName('Embedding').LoadFromStream(Stream, ftBlob);
		Query.ExecSQL;

	finally
		Query.Free;
		Stream.Free;
	end;
end;

class procedure TPascalGPTStorage.SaveMerge(const TokenA, TokenB: string; const MergeOrder: Integer);
var
	Key: string;
begin
	EnsureMergeCache;
	Key := TokenA + #9 + TokenB; // #9 never occurs raw in a token string ('|' does)
	if MergeCache.ContainsKey(Key) then
		Exit;

	ConnTokens.ExecSQL('INSERT OR IGNORE INTO merges (token_a, token_b, merge_order) VALUES (?, ?, ?);',
		 [TokenA, TokenB, MergeOrder]);
	MergeCache.Add(Key, MergeOrder);
end;

class procedure TPascalGPTStorage.ExportEmbeddingsToNPY(const FileName: string);
var
	Query: TFDQuery;
	Stream: TFileStream;
	VocabSize, Dim, I: Integer;
	Buffer: TArray<Double>;
	EmbData: TBytes;
	NPYHeader: AnsiString;

	procedure WriteHeader(const Stream: TFileStream; const Header: AnsiString);
	var
		Magic: array [0 .. 5] of AnsiChar;
		Version: array [0 .. 1] of Byte;
		HeaderLen: Word;
	begin
		Magic := (#147'NUMPY');
		Version[0] := 1;
		Version[1] := 0;
		HeaderLen := Length(Header);
		Stream.Write(Magic, 6);
		Stream.Write(Version, 2);
		Stream.Write(HeaderLen, 2);
		Stream.Write(Pointer(Header)^, HeaderLen);
	end;

begin

	if not Assigned(ConnEmbeddings) then
	begin
		OpenEmbeddingsDatabase();
	end;

	Query := TFDQuery.Create(nil);
	try
		Query.Connection := ConnEmbeddings;
		Query.Open('SELECT * FROM Meta where Id=1;');
		Dim := Query.FieldByName('EmbedDim').AsInteger;
		VocabSize := Query.FieldByName('VocabSize').AsInteger;
		Query.Close;
		// Need for a better treament here
		if VocabSize = 0 then
			Exit;

		Query.SQL.Text := 'SELECT TokenID, Embedding FROM Embeddings ORDER BY TokenID;';
		Query.Open;

		EmbData := Query.FieldByName('Embedding').AsBytes;
		SetLength(Buffer, VocabSize * Dim);

		I := 0;
		Query.First;
		while not Query.EOF do
		begin
			EmbData := Query.FieldByName('Embedding').AsBytes;

			if Length(EmbData) div SizeOf(Double) <> Dim then
				raise Exception.Create('Inconsistent embedding dimensions');

			if Length(EmbData) = Dim * SizeOf(Double) then
				Move(EmbData[0], Buffer[I * Dim], Length(EmbData))
			else
				raise Exception.CreateFmt('Embedding size mismatch at token %d', [I]);

			Inc(I);
			Query.Next;
		end;

		// build header NPY
		NPYHeader := '{''descr'':''<f8'',''fortran_order'':False,''shape'':(' + VocabSize.ToString + ',' +
			 Dim.ToString + '),}';
		while (Length(NPYHeader) + 10) mod 16 <> 0 do
			NPYHeader := NPYHeader + ' ';
		NPYHeader := NPYHeader + #10;

		Stream := TFileStream.Create(FileName, fmCreate);
		try
			WriteHeader(Stream, NPYHeader);
			Stream.WriteBuffer(Buffer[0], VocabSize * Dim * SizeOf(Double));
		finally
			Stream.Free;
		end;
	finally
		Query.Free;
		CloseDatabase(dtEmbeddings);
	end;
end;

class procedure TPascalGPTStorage.LoadEmbeddingsFromDB(const AConfig: TEmbeddingConfig;
	 out ATokenDictionary: TDictionary<Integer, string>; out AWeights: TDoubleMatrix);
var
	Query: TFDQuery;
	EmbStream: TMemoryStream;
	I, J, TokenID: Integer;
	Buffer: Double;
begin
	if not Assigned(ConnEmbeddings) then
		raise Exception.Create('Database connection not initialized.');

	Query := TFDQuery.Create(nil);
	EmbStream := TMemoryStream.Create;
	ATokenDictionary := TDictionary<Integer, string>.Create;

	OpenEmbeddingsDatabase();

	try
		Query.Connection := ConnEmbeddings;
		Query.SQL.Text := 'SELECT TokenID, TokenText, Embedding FROM Embeddings ORDER BY TokenID';
		Query.Open;

		if Query.IsEmpty then
			raise Exception.Create('No embeddings found in database.');

		Query.First;

		// Assign weights based on Embeddings meta information
		AWeights := TDoubleMatrix.Create(AConfig.VocabSize, AConfig.EmbedDim, 0);

		I := 0;
		Query.First;
		while not Query.EOF do
		begin
			TokenID := Query.FieldByName('TokenID').AsInteger;
			if (TokenID < 0) or (TokenID >= AConfig.VocabSize) then
				raise Exception.CreateFmt('Embedding TokenID %d out of range (VocabSize=%d)',
					[TokenID, AConfig.VocabSize]);
			ATokenDictionary.AddOrSetValue(TokenID, Query.FieldByName('TokenText').AsString);

			// read binary embedding field
			EmbStream.Clear;
			TBlobField(Query.FieldByName('Embedding')).SaveToStream(EmbStream);
			EmbStream.Position := 0;

			for J := 0 to AConfig.EmbedDim - 1 do
			begin
				EmbStream.ReadBuffer(Buffer, SizeOf(Buffer));
				AWeights[TokenID, J] := Buffer;
			end;

			Inc(I);
			Query.Next;
		end;

	finally
		EmbStream.Free;
		Query.Free;
		CloseDatabase(dtEmbeddings);
	end;
end;

class procedure TPascalGPTStorage.StoreEmbeddingsToCache(const AConfig: TEmbeddingConfig;
	 const ATokenDictionary: TDictionary<Integer, string>; AWeights: TDoubleMatrix);
var
	Query: TFDQuery;
	I, J: Integer;
	EmbStream: TMemoryStream;
begin

	OpenEmbeddingsDatabase();
	EmbStream := TMemoryStream.Create;
	Query := TFDQuery.Create(nil);
	try
		Query.Connection := TPascalGPTStorage.ConnEmbeddings;
		Query.SQL.Text := 'INSERT OR REPLACE INTO Embeddings (TokenID, TokenText, Embedding) VALUES (:id, :token, :emb)';

		for I := 0 to AConfig.VocabSize - 1 do
		begin
			EmbStream.Clear;

			var
				SizeOfDouble: Integer := SizeOf(Double);
			for J := 0 to AConfig.EmbedDim - 1 do
			begin
				var
					Buffer: Double := AWeights[I, J];
				EmbStream.WriteBuffer(Buffer, SizeOfDouble);
			end;

			EmbStream.Position := 0;

			Query.ParamByName('id').AsInteger := I;
			if Assigned(ATokenDictionary) then
			begin
				var
					Token: string;
				ATokenDictionary.TryGetValue(I, Token);
				Query.ParamByName('token').AsString := Token;
			end
			else
				Query.ParamByName('token').AsString := Format('Token_%d', [I]);

			Query.ParamByName('emb').LoadFromStream(EmbStream, ftBlob);
			Query.ExecSQL;
		end;

		TPascalGPTStorage.ConnEmbeddings.Commit;
	finally
		EmbStream.Free;
		Query.Free;
		CloseDatabase(dtEmbeddings);
	end;
end;

class procedure TPascalGPTStorage.ShowFirstEmbeddings(Count: Integer = 5);
var
	Query: TFDQuery;
	I, Dim: Integer;
	EmbData: TBytes;
	D: Double;
begin
	Query := TFDQuery.Create(nil);

	if not Assigned(ConnEmbeddings) then
		OpenEmbeddingsDatabase();

	try
		Query.Connection := ConnEmbeddings;
		Query.SQL.Text := 'SELECT TokenID, TokenText, Embedding FROM Embeddings ORDER BY TokenID LIMIT ' + Count.ToString;
		Query.Open;

		var
			CurrentDecimal: Char := FormatSettings.DecimalSeparator;
		FormatSettings.DecimalSeparator := '.';

		while not Query.EOF do
		begin
			Writeln(Format('TokenID: %d, Text: %s', [Query.FieldByName('TokenID').AsInteger,
				 Query.FieldByName('TokenText').AsString]));

			EmbData := Query.FieldByName('Embedding').AsBytes;
			Dim := Length(EmbData) div SizeOf(Double);
			Writeln('Embedding values:');

			for I := 0 to Dim - 1 do
			begin
				Move(EmbData[I * SizeOf(Double)], D, SizeOf(Double));
				Write(Format('%0.3f, ', [D]));
			end;
			Writeln;
			Writeln('---');

			Query.Next;
		end;
		FormatSettings.DecimalSeparator := CurrentDecimal;
	finally
		Query.Free;
		CloseDatabase(dtEmbeddings);
	end;
end;

class procedure TPascalGPTStorage.FlushWordsFrequency(const AWordBatch: TDictionary<string, Integer>);
var
	FDQuery: TFDQuery;
	LWord: string;
	I: Integer;
begin
	// Do nothing if the batch is empty.
	if (AWordBatch.Count = 0) or (not Assigned(ConnWordsFrequency)) then
		Exit;

	FDQuery := TFDQuery.Create(nil);
	try
		FDQuery.Connection := ConnWordsFrequency;

		// Use the highly efficient "UPSERT" syntax for SQLite.
		// This atomically inserts a new word or updates the frequency of an existing one.
		FDQuery.SQL.Text := 'INSERT INTO word_frequency (word, frequency) VALUES (:word, :freq) ' +
			 'ON CONFLICT(word) DO UPDATE SET frequency = frequency + excluded.frequency;';

		// Wrap the entire batch in a single transaction for maximum speed.
		I := 0;
		ConnWordsFrequency.StartTransaction;
		try
			for LWord in AWordBatch.Keys do
			begin
				FDQuery.ParamByName('word').AsString := LWord;
				FDQuery.ParamByName('freq').AsLargeInt := AWordBatch[LWord];
				FDQuery.ExecSQL;

				if (I mod 1000) = 0 then
				begin
					ConnWordsFrequency.Commit;
					ConnWordsFrequency.StartTransaction;
				end;
				Inc(I);
			end;
			ConnWordsFrequency.Commit;
		except
			on e: Exception do
			begin
				ConnWordsFrequency.Rollback;
				Writeln('Error flushing batch to database: ' + e.Message);
				raise;
			end;
		end;
	finally
		FDQuery.Free;
	end;
end;

class procedure TPascalGPTStorage.StoreTrainingSequences(const TrainData, ValData: TArray < TArray < Integer >> );
var
	Query: TFDQuery;
	Stream: TMemoryStream;
	I: Integer;
begin
	if not OpenTokensDatabase then
		Exit;

	Query := TFDQuery.Create(nil);
	Stream := TMemoryStream.Create;
	try
		Query.Connection := ConnTokens;

		// Ensure table exists
		Query.ExecSQL
			 ('CREATE TABLE IF NOT EXISTS training_sequences (section TEXT, seq_id INTEGER, tokens BLOB, PRIMARY KEY(section, seq_id));');

		// Clear old data
		ConnTokens.StartTransaction;
		try
			Query.ExecSQL('DELETE FROM training_sequences;');
			ConnTokens.Commit;
		except
			ConnTokens.Rollback;
			raise;
		end;

		Query.SQL.Text := 'INSERT INTO training_sequences (section, seq_id, tokens) VALUES (:section, :seq_id, :tokens)';

		ConnTokens.StartTransaction;
		try
			// Train
			for I := 0 to High(TrainData) do
			begin
				Stream.Clear;
				if Length(TrainData[I]) > 0 then
					Stream.WriteBuffer(TrainData[I][0], Length(TrainData[I]) * SizeOf(Integer));
				Stream.Position := 0;

				Query.ParamByName('section').AsString := 'TRAIN';
				Query.ParamByName('seq_id').AsInteger := I;
				Query.ParamByName('tokens').LoadFromStream(Stream, ftBlob);
				Query.ExecSQL;
			end;

			// Val
			for I := 0 to High(ValData) do
			begin
				Stream.Clear;
				if Length(ValData[I]) > 0 then
					Stream.WriteBuffer(ValData[I][0], Length(ValData[I]) * SizeOf(Integer));
				Stream.Position := 0;

				Query.ParamByName('section').AsString := 'VAL';
				Query.ParamByName('seq_id').AsInteger := I;
				Query.ParamByName('tokens').LoadFromStream(Stream, ftBlob);
				Query.ExecSQL;
			end;
			ConnTokens.Commit;
		except
			ConnTokens.Rollback;
			raise;
		end;

	finally
		Query.Free;
		Stream.Free;
		CloseDatabase(dtTokens);
	end;
end;

class function TPascalGPTStorage.LoadTrainingSequences(out TrainData, ValData: TArray < TArray < Integer >> ): Boolean;
var
	Query: TFDQuery;
	EmbData: TBytes;
begin
	Result := False;
	if not FileExists(DBFile(TOKENIZATION_DB)) then
		Exit;
	if not OpenTokensDatabase then
		Exit;

	Query := TFDQuery.Create(nil);
	try
		Query.Connection := ConnTokens;

		// Check table
		try
			Query.SQL.Text := 'SELECT count(*) FROM training_sequences';
			Query.Open;
			if Query.Fields[0].AsInteger = 0 then
				Exit;
		except
			Exit; // Table probably doesn't exist
		end;

		// Load Train
		Query.SQL.Text := 'SELECT seq_id, tokens FROM training_sequences WHERE section=''TRAIN'' ORDER BY seq_id';
		Query.Open;

		var
		TrainList := TList < TArray < Integer >>.Create;
		try
			while not Query.EOF do
			begin
				EmbData := Query.FieldByName('tokens').AsBytes;
				var
					Seq: TArray<Integer>;
				SetLength(Seq, Length(EmbData) div SizeOf(Integer));
				if Length(Seq) > 0 then
					Move(EmbData[0], Seq[0], Length(EmbData));
				TrainList.Add(Seq);
				Query.Next;
			end;
			TrainData := TrainList.ToArray;
		finally
			TrainList.Free;
		end;

		// Load Val
		Query.SQL.Text := 'SELECT seq_id, tokens FROM training_sequences WHERE section=''VAL'' ORDER BY seq_id';
		Query.Open;

		var
		ValList := TList < TArray < Integer >>.Create;
		try
			while not Query.EOF do
			begin
				EmbData := Query.FieldByName('tokens').AsBytes;
				var
					Seq: TArray<Integer>;
				SetLength(Seq, Length(EmbData) div SizeOf(Integer));
				if Length(Seq) > 0 then
					Move(EmbData[0], Seq[0], Length(EmbData));
				ValList.Add(Seq);
				Query.Next;
			end;
			ValData := ValList.ToArray;
		finally
			ValList.Free;
		end;

		Result := (Length(TrainData) > 0);

	finally
		Query.Free;
		CloseDatabase(dtTokens);
	end;
end;

class function TPascalGPTStorage.LoadMergesFromDB(out AIdToBytes: TArray<TBytes>): TStringList;
var
	Query: TFDQuery;
	TokenStr: string;
	TokenId: Integer;
	TokenBytes: TBytes;
	I, HexCode: Integer;
	HexStr: string;

	function ParseEscapedBytesForLoad(const S: string): TBytes;
	var
		Idx, Code: Integer;
		HexPart: string;
	begin
		Idx := 1;
		SetLength(Result, 0);
		while Idx <= Length(S) do
		begin
			if (S[Idx] = '\') and (Idx + 3 <= Length(S)) and (S[Idx + 1] = 'x') then
			begin
				HexPart := Copy(S, Idx + 2, 2);
				if TryStrToInt('$' + HexPart, Code) then
				begin
					SetLength(Result, Length(Result) + 1);
					Result[High(Result)] := Code;
					Inc(Idx, 4);
				end
				else
					Inc(Idx);
			end
			else
			begin
				SetLength(Result, Length(Result) + 1);
				Result[High(Result)] := Ord(S[Idx]);
				Inc(Idx);
			end;
		end;
	end;

begin
	Result := TStringList.Create;
	SetLength(AIdToBytes, 0);

	if not OpenTokensDatabase then
		Exit;

	Query := TFDQuery.Create(nil);
	try
		Query.Connection := ConnTokens;

		// First, load all tokens to build IdToBytes
		Query.SQL.Text := 'SELECT token, id FROM tokens ORDER BY id';
		Query.Open;

		while not Query.EOF do
		begin
			TokenStr := Query.Fields[0].AsString;
			TokenId := Query.Fields[1].AsInteger;

			// Ensure array is large enough
			if TokenId >= Length(AIdToBytes) then
				SetLength(AIdToBytes, TokenId + 1);

			// Parse escaped bytes back to TBytes
			TokenBytes := ParseEscapedBytesForLoad(TokenStr);
			AIdToBytes[TokenId] := TokenBytes;

			Query.Next;
		end;
		Query.Close;

		// F30: ids 0..255 are the bytes themselves by definition. Databases written before the StrsTrim fix
		// hold '' for the space token (and trimmed copies of other whitespace bytes): restore them.
		if Length(AIdToBytes) >= 256 then
			for TokenId := 0 to 255 do
				AIdToBytes[TokenId] := TBytes.Create(Byte(TokenId));

		// Now load merges in order
		Query.SQL.Text := 'SELECT token_a, token_b FROM merges ORDER BY merge_order';
		Query.Open;

		while not Query.EOF do
		begin
			// Format: token_a #9 token_b (for later parsing by BPEProcessor; '|' can be part of a token)
			Result.Add(Query.Fields[0].AsString + #9 + Query.Fields[1].AsString);
			Query.Next;
		end;
		Query.Close;

	finally
		Query.Free;
	end;
end;

end.
