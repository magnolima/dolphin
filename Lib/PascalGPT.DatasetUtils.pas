{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.
	Dataset management for PascalGPT

	# PascalGPT.DatasetUtils v0.11.2  API: 2025-11-12

	Note:
	- Here we are static linking SQLite

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(rows, cols). Source:	https://github.com/mikerabat/mrmath/wiki
	=============================================================================== }

unit PascalGPT.DatasetUtils;

interface

uses
	System.Classes,
	System.SysUtils,
	System.IOUtils,
	System.RegularExpressions,
	System.Generics.Collections,
	System.Threading,
	System.SyncObjs,
	FireDAC.Comp.Client,
	FireDAC.Stan.Def,
	FireDAC.Stan.Intf,
	FireDAC.Stan.Async,
	FireDAC.Stan.ExprFuncs,
	FireDAC.Phys.SQLite,
	FireDAC.Phys.SQLiteWrapper.Stat,
	FireDAC.DApt,
	FireDAC.Comp.BatchMove,
	FireDAC.Comp.BatchMove.Dataset,
	FireDAC.Comp.BatchMove.Text,
	FireDAC.UI.Intf,
	FireDAC.VCLUI.Wait,
	PascalGPT.Types,
	PascalGPT.Dataset,
	PascalGPT.Vocabulary,
	PascalGPT.Storage;

type
	TSanitizeStats = record
		OrigLen: Integer;
		NewLen: Integer;
		DroppedInvalid: Integer;
		Truncated: Boolean;
		ShortFixApplied: Boolean; // duplicated last token to reach len=2
		Changed: Boolean;
	end;

	TSanitizeAgg = record
		TotalSeq: Int64;
		ChangedSeq: Int64;
		SeqWithInvalid: Int64;
		SeqTruncated: Int64;
		SeqShortFix: Int64;
		SeqStillTooShort: Int64;

		InvalidTokensTotal: Int64;
		SumOrigLen: Int64;
		SumNewLen: Int64;
	end;

type
	TPascalGPTDatasetUtils = class
	private
		FFullLogLevel: Boolean;
		class var FLogger: TStringList;
	public
		class function PrepareWordsForBPETraining(Dataset: TPascalGPTDataset; const TempFileName: string): string;
		class function OpenWordBuffer: Boolean;
		class function OpenWordEof: Boolean;
		class procedure CloseWordBuffer;
		class function GetNextWord: TWordFrequency;
		class function AnalyzeCorpusDiversity(const TotalWords, UniqueWords: Int64): TCorpusAnalysisResult;
		class procedure Rewind;
		property FullLog: Boolean read FFullLogLevel;
		class property Logger: TStringList read FLogger write FLogger;
	end;

function PostprocessTokens(const Tokens: TArray<string>): TArray<string>;
function BasicTokenize(const Text: string): TArray<string>;
function SanitizeSeqWithStats(const S: TArray<Integer>; const VocabSize, SafeMaxSeqLen: Integer;
	 out Info: TSanitizeStats): TArray<Integer>;
procedure SanitizeAggReset(out A: TSanitizeAgg);
function SanitizeSeq(const S: TArray<Integer>; const VocabSize, SafeMaxSeqLen: Integer): TArray<Integer>;
procedure SanitizeAggUpdate(var A: TSanitizeAgg; const S: TSanitizeStats);
function SanitizeAggReport(const A: TSanitizeAgg): string;

// Chunking utilities
function SanitizeSeqNoTruncateWithStats(const S: TArray<Integer>; const VocabSize: Integer; out Info: TSanitizeStats)
	 : TArray<Integer>;
procedure AppendChunks(const Tokens: TArray<Integer>; const ChunkLen, Stride: Integer;
	 const OutList: TList<TArray<Integer>>; out ChunksCreated: Integer);
function BuildSequencesForExample(const Tokens: TArray<Integer>; const VocabSize, SafeMaxSeqLen: Integer;
	 const Mode: TSequenceMode; const ChunkLen, ChunkStride: Integer; out Info: TSanitizeStats;
	 out ChunksCreated: Integer): TArray<TArray<Integer>>;

// Index-based split utilities
function BuildShuffledIndices(N: Integer; Seed: Integer): TArray<Integer>;
procedure SplitIndices(const Indices: TArray<Integer>; ValSplit: Single; out TrainIdx, ValIdx: TArray<Integer>);
procedure SanitizeSequencesByIndex(const Dataset: TPascalGPTDataset; const Vocabulary: TPascalGPTVocabulary;
	 const SafeMaxSeqLen: Integer; const Indices: TArray<Integer>; out AllSeqs: TArray<TArray<Integer>>;
	 out Agg: TSanitizeAgg; const Mode: TSequenceMode = smTruncate; const ChunkLen: Integer = 256;
	 const ChunkStride: Integer = 256; const LogEvery: Integer = 5000; const LogProc: TLogProc = nil;
	 const ShouldStopFunc: TFunc<Boolean> = nil);

procedure AddToLog(const AText: string; Display: Boolean = true);

implementation

var
	FDBufferConn: TFDConnection;
	FDBufferQuery: TFDQuery;
	ProgressProc: TFDBatchMoveProgressEvent;

function PostprocessTokens(const Tokens: TArray<string>): TArray<string>;
var
	i: Integer;
begin
	SetLength(Result, Length(Tokens));
	var
	Count := 0;

	for i := 0 to Length(Tokens) - 1 do
	begin
		if Tokens[i].Trim <> '' then
		begin
			Result[Count] := Tokens[i].Trim;
			Inc(Count);
		end;
	end;

	SetLength(Result, Count);
end;

// Training BPE
function BasicTokenize(const Text: string): TArray<string>;
var
	Regex: TRegEx;
	Matches: TMatchCollection;
	Match: TMatch;
	TokenList: TList<string>;
begin
	// Change the regex to match ONLY letter/number sequences (considered "words")
	// Regex: '(\p{L}|\p{N})+' matches ONE OR MORE letter OR number characters.
	// This is correct for matching words like "sun", "stars", "007".
	Regex := TRegEx.Create('(\p{L}|\p{N})+');
	Matches := Regex.Matches(Text);

	TokenList := TList<string>.Create;
	try
		for Match in Matches do
		begin
			if Match.Value.Length > 0 then
				TokenList.Add(Match.Value);
		end;

		Result := TokenList.ToArray;
	finally
		TokenList.Free;
	end;
end;

procedure ExportWordsToText(FDConn: TFDConnection; const FileName: string; TotalWords: longint);
var
	BatchMove: TFDBatchMove;
	Reader: TFDBatchMoveDataSetReader;
	Writer: TFDBatchMoveTextWriter;
	Query: TFDQuery;
begin
	// Create BatchMove and sub-components at runtime
	BatchMove := TFDBatchMove.Create(nil);
	Reader := TFDBatchMoveDataSetReader.Create(BatchMove);
	Writer := TFDBatchMoveTextWriter.Create(BatchMove);
	Query := TFDQuery.Create(BatchMove);
	try
		// Configure query
		Query.Connection := FDConn;
		Query.SQL.Text := 'SELECT word FROM words ORDER BY word';
		Query.Open;

		// Configure reader
		Reader.Dataset := Query;

		// Configure writer
		Writer.FileName := FileName;
		Writer.DataDef.Separator := #0;
		Writer.DataDef.WithFieldNames := False;
		Writer.DataDef.RecordFormat := rfFieldPerLine;
		Writer.Encoding := ecUTF8;

		// Connect BatchMove
		BatchMove.Reader := Reader;
		BatchMove.Writer := Writer;

		try
			AddToLog('Beginning data export...');
			BatchMove.Execute;

			AddToLog(Format('Export completed successfully: %d total words', [BatchMove.ReadCount]));

		except
			on E: Exception do
			begin
				AddToLog(Format('Error during export: %s', [E.Message]));
				raise;
			end;
		end;

	finally
		BatchMove.Free; // frees Reader, Writer, and Query automatically
	end;

end;

class procedure TPascalGPTDatasetUtils.CloseWordBuffer;
begin
	if Assigned(FDBufferConn) then
	begin
		FDBufferConn.Close;
		FDBufferQuery.Free;
		FDBufferConn.Free;
	end;
end;

class function TPascalGPTDatasetUtils.GetNextWord: TWordFrequency;
begin
	Result.Word := FDBufferQuery.Fields[0].AsString;
	Result.Frequency := FDBufferQuery.Fields[1].AsInteger;
	FDBufferQuery.Next;
end;

class function TPascalGPTDatasetUtils.OpenWordBuffer: Boolean;
begin
	Result := False;
	if not FileExists(TPascalGPTStorage.DBFile(WORDSFREQUENCY_DB)) then
		Exit;

	FDBufferConn := TFDConnection.Create(nil);
	FDBufferQuery := TFDQuery.Create(nil);
	try
		TPascalGPTStorage.TryCreateWordFrequencyCache;
		FDBufferConn.DriverName := 'SQLite';
		FDBufferConn.Params.Values['Database'] := TPascalGPTStorage.DBFile(WORDSFREQUENCY_DB);
		FDBufferConn.LoginPrompt := False;
		FDBufferConn.Connected := true;
		FDBufferQuery.Connection := FDBufferConn;
		FDBufferQuery.SQL.Text := 'SELECT word, frequency FROM word_frequency ORDER BY word';
		FDBufferQuery.Open;
		Result := not FDBufferQuery.IsEmpty;
	except
		FDBufferQuery.Free;
		FDBufferConn.Free;
	end;

end;

class procedure TPascalGPTDatasetUtils.Rewind;
begin
	FDBufferQuery.First;
end;

class function TPascalGPTDatasetUtils.OpenWordEof: Boolean;
begin
	Result := FDBufferQuery.Eof;
end;

class function TPascalGPTDatasetUtils.PrepareWordsForBPETraining(Dataset: TPascalGPTDataset;
	 const TempFileName: string): string;
const
	// Define batch size. 500k unique words is a good starting point.
	// This uses a predictable amount of RAM (~50-100MB). Adjust based on your system.
	BATCH_SIZE = 500000;
var
	Example: TTrainingExample;
	Words: TArray<string>;
	Word: string;
	FDConn: TFDConnection;
	WordBatch: TDictionary<string, Int64>;
	TotalWordsProcessed: Int64;
	UniqueWordsInDB: Int64;
begin
	Exit;
	Result := TempFileName;
	AddToLog('--- Starting BPE Word Preparation ---');

	// Step 1: Create a clean database and table structure.
	TPascalGPTStorage.TryCreateWordFrequencyCache;

	WordBatch := TDictionary<string, Int64>.Create;
	FDConn := TFDConnection.Create(nil);
	TotalWordsProcessed := 0;
	try
		// Step 2: Open a single, persistent connection for the whole process.
		FDConn.DriverName := 'SQLite';
		FDConn.Params.Values['Database'] := TPascalGPTStorage.DBFile(WORDSFREQUENCY_DB);
		FDConn.LoginPrompt := False;
		FDConn.Connected := true;

		// Step 3: Iterate through the dataset and populate the in-memory batch.
		AddToLog('Processing dataset and building word frequency counts...');

		for Example in Dataset.Examples do
		begin
			Words := BasicTokenize(PreprocessText(Example.Text));
			for Word in Words do
			begin
				if Word.IsEmpty then
					Continue;

				Inc(TotalWordsProcessed);

				// Increment the count for the word in the in-memory batch.
				if WordBatch.ContainsKey(Word) then
					WordBatch[Word] := WordBatch[Word] + 1
				else
					WordBatch.Add(Word, 1);

				// Step 4: When the batch is full, flush it to the database.
				if WordBatch.Count >= BATCH_SIZE then
				begin
					// FlushBatchToDB(FDConn, WordBatch);
					WordBatch.Clear; // Reset the batch for the next set of words.
					AddToLog(Format('... %d raw words processed. Batch flushed to database.', [TotalWordsProcessed]));
				end;
			end;
		end;

		// Step 5: Flush the final, partially-filled batch.
		if WordBatch.Count > 0 then
		begin
			AddToLog('Flushing the final batch of words to the database...');
			// FlushBatchToDB(FDConn, WordBatch);
		end;

		// Step 6: Log final statistics.
		UniqueWordsInDB := FDConn.ExecSQLScalar('SELECT COUNT ( * ) FROM word_frequency');
		AddToLog('---');
		AddToLog(Format('Word frequency database created successfully at: %s', [Result]));
		AddToLog(Format('Total words processed (raw): %d', [TotalWordsProcessed]));
		AddToLog(Format('Total unique words in database: %d', [UniqueWordsInDB]));
		AddToLog('---');

		// NOTE: The call to ExportWordsToText has been removed.
		// The new, improved workflow should have the BPE Trainer read
		// directly from this SQLite database, not from an intermediate text file.
	finally
		// Step 7: Clean up all resources.
		WordBatch.Free;
		FDConn.Free;
	end;

end;

// Heaps' Law exponent / "Gross Scale" of Corpus Diversity
// log(V) = log(K) + β * log(N)
// β * log(N) = log(V) - log(K)
// β = (log(V) - log(K)) / log(N)
class function TPascalGPTDatasetUtils.AnalyzeCorpusDiversity(const TotalWords, UniqueWords: Int64)
	 : TCorpusAnalysisResult;
const
	// We fix K to a standard value for this heuristic analysis.
	K_HEAPS_CONSTANT = 50.0;
var
	Beta: Double;
begin
	// --- Input Validation ---
	if (TotalWords <= 0) or (UniqueWords <= 0) or (UniqueWords > TotalWords) then
	begin
		Result.BetaValue := 0;
		Result.Classification := 'Invalid Input';
		Result.Description := 'TotalWords and UniqueWords must be positive, with TotalWords >= UniqueWords.';
		Exit;
	end;

	// --- Calculate Beta ---
	// We use Ln (natural log), as the base cancels out in the division.
	Beta := (Ln(UniqueWords) - Ln(K_HEAPS_CONSTANT)) / Ln(TotalWords);
	Result.BetaValue := Beta;

	// --- Classify Based on the Scale ---
	if Beta < 0.45 then
	begin
		Result.Classification := 'Highly Repetitive';
		Result.Description := 'Vocabulary is very limited and grows slowly. (e.g., technical manuals, legal text)';
	end
	else if Beta < 0.55 then
	begin
		Result.Classification := 'General / Balanced';
		Result.Description := 'Consistent, rich vocabulary. (e.g., news articles, encyclopedias)';
	end
	else if Beta < 0.65 then
	begin
		Result.Classification := 'Highly Diverse';
		Result.Description :=
			 'Vocabulary is very rich and varied. New words appear often. (e.g., social media, web scrapes)';
	end
	else // Beta >= 0.65
	begin
		Result.Classification := 'Extremely Diverse / Unclean';
		Result.Description :=
			 'Explosive vocabulary growth. May indicate multi-language text or unclean data with many unique IDs.';
	end;
end;

procedure AddToLog(const AText: string; Display: Boolean = true);
begin
	if Display then
		Writeln(AText);
	if Assigned(TPascalGPTDatasetUtils.FLogger) then
		TPascalGPTDatasetUtils.FLogger.Add(AText);
end;

function SanitizeSeq(const S: TArray<Integer>; const VocabSize, SafeMaxSeqLen: Integer): TArray<Integer>;
var
	Info: TSanitizeStats;
begin
	Result := SanitizeSeqWithStats(S, VocabSize, SafeMaxSeqLen, Info);
end;

procedure SanitizeAggReset(out A: TSanitizeAgg);
begin
	FillChar(A, SizeOf(A), 0);
end;

procedure SanitizeAggUpdate(var A: TSanitizeAgg; const S: TSanitizeStats);
begin
	Inc(A.TotalSeq);
	Inc(A.SumOrigLen, S.OrigLen);
	Inc(A.SumNewLen, S.NewLen);

	if S.Changed then
		Inc(A.ChangedSeq);
	if S.DroppedInvalid > 0 then
	begin
		Inc(A.SeqWithInvalid);
		Inc(A.InvalidTokensTotal, S.DroppedInvalid);
	end;

	if S.Truncated then
		Inc(A.SeqTruncated);
	if S.ShortFixApplied then
		Inc(A.SeqShortFix);
	if S.NewLen < 2 then
		Inc(A.SeqStillTooShort);
end;

function SanitizeSeqWithStats(const S: TArray<Integer>; const VocabSize, SafeMaxSeqLen: Integer;
	 out Info: TSanitizeStats): TArray<Integer>;
var
	i, v: Integer;
	j: Integer;
	MaxT: Integer;
	UNK_ID, BOS_ID, EOS_ID: Integer;

	procedure AppendToken(const Tok: Integer);
	begin
		if j < MaxT then
		begin
			Result[j] := Tok;
			Inc(j);
		end
		else
			Info.Truncated := true;
	end;

begin
	// Map invalid token IDs to <UNK>, truncate to SafeMaxSeqLen, and ensure len >= 2 using <BOS>/<EOS>.

	Info.OrigLen := Length(S);
	Info.NewLen := 0;
	Info.DroppedInvalid := 0; // Here it means "invalid tokens mapped to UNK"
	Info.Truncated := False;
	Info.ShortFixApplied := False;
	Info.Changed := False;

	MaxT := SafeMaxSeqLen;
	if MaxT < 0 then
		MaxT := 0;

	UNK_ID := Ord(TSpecialToken.stUNK);
	BOS_ID := Ord(TSpecialToken.stBOS);
	EOS_ID := Ord(TSpecialToken.stEOS);

	// Preallocate at most MaxT to avoid SetLength on every append.
	if MaxT > 0 then
		SetLength(Result, MaxT)
	else
		SetLength(Result, 0);

	j := 0;

	// Build sanitized sequence
	for i := 0 to High(S) do
	begin
		if j >= MaxT then
		begin
			Info.Truncated := true;
			Break;
		end;

		v := S[i];

		if (v >= 0) and (v < VocabSize) then
			Result[j] := v
		else
		begin
			// Invalid ID: map to UNK (do NOT drop to avoid shrinking sequences)
			Result[j] := UNK_ID;
			Inc(Info.DroppedInvalid);
		end;

		Inc(j);
	end;

	SetLength(Result, j);
	Info.NewLen := j;

	// Ensure at least length 2 (needed for input→target shift).
	// Prefer injecting BOS/EOS rather than duplicating token.
	if Info.NewLen < 2 then
	begin
		Info.ShortFixApplied := true;

		// If there is room for 2 tokens, force [BOS, EOS].
		if MaxT >= 2 then
		begin
			SetLength(Result, 2);
			Result[0] := BOS_ID;
			Result[1] := EOS_ID;
			Info.NewLen := 2;
			Info.Changed := true;
		end
		else if MaxT = 1 then
		begin
			// Degenerate case: cannot reach len=2. Keep one safe token.
			SetLength(Result, 1);
			Result[0] := EOS_ID;
			Info.NewLen := 1;
			Info.Truncated := true; // signals caller that MaxSeqLen is too small for training
			Info.Changed := true;
		end
		else
		begin
			// MaxT = 0: keep empty; caller must decide what to do.
			SetLength(Result, 0);
			Info.NewLen := 0;
			Info.Truncated := true;
			Info.Changed := true;
		end;
	end
	else
	begin
		// Force exactly one EOS at the end of the sequence for document separation.
		if (MaxT > 0) then
		begin
			if Result[Info.NewLen - 1] <> EOS_ID then
			begin
				if Info.NewLen = MaxT then
				begin
					// Reached max length, replace the last token with EOS
					Result[Info.NewLen - 1] := EOS_ID;
				end
				else
				begin
					// Has room, append EOS
					SetLength(Result, Info.NewLen + 1);
					Result[Info.NewLen] := EOS_ID;
					Inc(Info.NewLen);
				end;
				Info.Changed := true;
			end;
		end;
	end;

	Info.Changed := (Info.NewLen <> Info.OrigLen) or (Info.DroppedInvalid > 0) or Info.Truncated or Info.ShortFixApplied;
end;

function SanitizeAggReport(const A: TSanitizeAgg): string;
var
	AvgOrig, AvgNew: Double;
	PctChanged, PctInvalid, PctTrunc, PctFix: Double;
begin
	if A.TotalSeq > 0 then
	begin
		AvgOrig := A.SumOrigLen / A.TotalSeq;
		AvgNew := A.SumNewLen / A.TotalSeq;

		PctChanged := 100.0 * (A.ChangedSeq / A.TotalSeq);
		PctInvalid := 100.0 * (A.SeqWithInvalid / A.TotalSeq);
		PctTrunc := 100.0 * (A.SeqTruncated / A.TotalSeq);
		PctFix := 100.0 * (A.SeqShortFix / A.TotalSeq);
	end
	else
	begin
		AvgOrig := 0;
		AvgNew := 0;
		PctChanged := 0;
		PctInvalid := 0;
		PctTrunc := 0;
		PctFix := 0;
	end;

	Result := Format
		 ('SanitizeSeq stats: total=%d | changed=%d (%.2f%%) | seq_invalid=%d (%.2f%%) | invalid_tokens=%d | truncated=%d (%.2f%%) | short_fix=%d (%.2f%%) | still<2=%d | avg_len %.2f -> %.2f',
		 [A.TotalSeq, A.ChangedSeq, PctChanged, A.SeqWithInvalid, PctInvalid, A.InvalidTokensTotal, A.SeqTruncated,
		 PctTrunc, A.SeqShortFix, PctFix, A.SeqStillTooShort, AvgOrig, AvgNew]);
end;

{ ============================================================================
	Chunking Functions
	============================================================================ }

function SanitizeSeqNoTruncateWithStats(const S: TArray<Integer>; const VocabSize: Integer; out Info: TSanitizeStats)
	 : TArray<Integer>;
var
	i, v: Integer;
	UNK_ID, BOS_ID, EOS_ID: Integer;
begin
	// Map invalid token IDs to <UNK> WITHOUT truncation, and ensure len >= 2 using <BOS>/<EOS>.
	Info.OrigLen := Length(S);
	Info.DroppedInvalid := 0;
	Info.Truncated := False; // never truncates
	Info.ShortFixApplied := False;
	Info.Changed := False;

	UNK_ID := Ord(TSpecialToken.stUNK);
	BOS_ID := Ord(TSpecialToken.stBOS);
	EOS_ID := Ord(TSpecialToken.stEOS);

	SetLength(Result, Info.OrigLen);

	for i := 0 to High(S) do
	begin
		v := S[i];
		if (v >= 0) and (v < VocabSize) then
			Result[i] := v
		else
		begin
			Result[i] := UNK_ID;
			Inc(Info.DroppedInvalid);
		end;
	end;

	Info.NewLen := Length(Result);

	// Ensure at least length 2 (needed for input→target shift).
	if Info.NewLen < 2 then
	begin
		Info.ShortFixApplied := true;
		SetLength(Result, 2);
		Result[0] := BOS_ID;
		Result[1] := EOS_ID;
		Info.NewLen := 2;
	end
	else
	begin
		// Force exactly one EOS at the end of the document
		if Result[Info.NewLen - 1] <> EOS_ID then
		begin
			SetLength(Result, Info.NewLen + 1);
			Result[Info.NewLen] := EOS_ID;
			Inc(Info.NewLen);
		end;
	end;

	Info.Changed := (Info.DroppedInvalid > 0) or Info.ShortFixApplied or (Info.NewLen <> Info.OrigLen);
end;

procedure AppendChunks(const Tokens: TArray<Integer>; const ChunkLen, Stride: Integer;
	 const OutList: TList<TArray<Integer>>; out ChunksCreated: Integer);
var
	N, startIdx, len: Integer;
	chunk: TArray<Integer>;
begin
	// Split Tokens into windows of ChunkLen with step Stride.
	// Drops last chunk if it has < 2 tokens (LM needs at least 2 tokens).
	ChunksCreated := 0;

	N := Length(Tokens);
	if N < 2 then
		Exit;

	if ChunkLen <= 0 then
		raise Exception.Create('ChunkLen must be > 0');
	if Stride <= 0 then
		raise Exception.Create('ChunkStride must be > 0');

	startIdx := 0;
	while startIdx < N do
	begin
		len := ChunkLen;
		if startIdx + len > N then
			len := N - startIdx;

		if len >= 2 then
		begin
			SetLength(chunk, len);
			Move(Tokens[startIdx], chunk[0], len * SizeOf(Integer));
			OutList.Add(chunk);
			Inc(ChunksCreated);
		end;

		Inc(startIdx, Stride);
	end;
end;

function BuildSequencesForExample(const Tokens: TArray<Integer>; const VocabSize, SafeMaxSeqLen: Integer;
	 const Mode: TSequenceMode; const ChunkLen, ChunkStride: Integer; out Info: TSanitizeStats;
	 out ChunksCreated: Integer): TArray<TArray<Integer>>;
var
	sanitized: TArray<Integer>;
	list: TList<TArray<Integer>>;
begin
	ChunksCreated := 0;

	case Mode of
		smTruncate:
			begin
				// Your existing behavior
				SetLength(Result, 1);
				Result[0] := SanitizeSeqWithStats(Tokens, VocabSize, SafeMaxSeqLen, Info);
				ChunksCreated := 1;
				Exit;
			end;

		smChunk:
			begin
				// Sanitize without truncation, then chunk.
				sanitized := SanitizeSeqNoTruncateWithStats(Tokens, VocabSize, Info);

				// Enforce that ChunkLen does not exceed model limit
				if ChunkLen > SafeMaxSeqLen then
					raise Exception.CreateFmt('ChunkLen (%d) must be <= SafeMaxSeqLen (%d)', [ChunkLen, SafeMaxSeqLen]);

				list := TList < TArray < Integer >>.Create;
				try
					AppendChunks(sanitized, ChunkLen, ChunkStride, list, ChunksCreated);
					Result := list.ToArray;
				finally
					list.Free;
				end;

				// If something weird happened, guarantee at least one safe sequence.
				if Length(Result) = 0 then
				begin
					SetLength(Result, 1);
					Result[0] := SanitizeSeqWithStats(Tokens, VocabSize, SafeMaxSeqLen, Info);
					ChunksCreated := 1;
				end;

				Exit;
			end;
	end;
end;

{ ============================================================================
	Index-Based Split Utilities
	============================================================================ }

function BuildShuffledIndices(N: Integer; Seed: Integer): TArray<Integer>;
var
	i, j, tmp: Integer;
begin
	// Create array [0, 1, 2, ..., N-1]
	SetLength(Result, N);
	for i := 0 to N - 1 do
		Result[i] := i;

	// Fisher-Yates shuffle with specified seed
	RandSeed := Seed;

	for i := N - 1 downto 1 do
	begin
		j := Random(i + 1);
		tmp := Result[i];
		Result[i] := Result[j];
		Result[j] := tmp;
	end;
end;

procedure SplitIndices(const Indices: TArray<Integer>; ValSplit: Single; out TrainIdx, ValIdx: TArray<Integer>);
var
	N, ValCount, TrainCount, i: Integer;
begin
	N := Length(Indices);
	if N = 0 then
	begin
		SetLength(TrainIdx, 0);
		SetLength(ValIdx, 0);
		Exit;
	end;

	// Clamp ValSplit to [0, 0.5]
	if ValSplit < 0 then
		ValSplit := 0;
	if ValSplit > 0.5 then
		ValSplit := 0.5;

	ValCount := Round(N * ValSplit);
	if (ValCount < 1) and (ValSplit > 0) then
		ValCount := 1;
	if ValCount >= N then
		ValCount := N - 1;

	TrainCount := N - ValCount;

	SetLength(TrainIdx, TrainCount);
	SetLength(ValIdx, ValCount);

	// First part goes to training
	for i := 0 to TrainCount - 1 do
		TrainIdx[i] := Indices[i];

	// Last part goes to validation
	for i := 0 to ValCount - 1 do
		ValIdx[i] := Indices[TrainCount + i];
end;

procedure SanitizeSequencesByIndex(const Dataset: TPascalGPTDataset; const Vocabulary: TPascalGPTVocabulary;
	 const SafeMaxSeqLen: Integer; const Indices: TArray<Integer>; out AllSeqs: TArray<TArray<Integer>>;
	 out Agg: TSanitizeAgg; const Mode: TSequenceMode = smTruncate; const ChunkLen: Integer = 256;
	 const ChunkStride: Integer = 256; const LogEvery: Integer = 5000; const LogProc: TLogProc = nil;
	 const ShouldStopFunc: TFunc<Boolean> = nil);
const
	TokenizeBlockSize = 64;
var
	idx, i, k: Integer;
	N: Integer;
	Stats: TSanitizeStats;
	SeqGroups: TArray<TArray<Integer>>;
	SeqList: TList<TArray<Integer>>;
	ChunksCreated: Integer;
	WasInterrupted: Integer;
	TokenizedArr: TArray<TArray<Integer>>;
	VocabSize: Integer;
begin
	N := Length(Indices);
	SetLength(AllSeqs, 0);
	SanitizeAggReset(Agg);

	if N = 0 then
		Exit;

	WasInterrupted := 0;
	VocabSize := Vocabulary.Size;

	// Phase 1: Sequential tokenization
	SetLength(TokenizedArr, N);

	if Assigned(LogProc) then
		LogProc(Format(' - [Sequential] Tokenizing %d examples...', [N]));

	for i := 0 to N - 1 do
	begin
		if Assigned(ShouldStopFunc) and ((i mod TokenizeBlockSize) = 0) and ShouldStopFunc() then
		begin
			WasInterrupted := 1;
			Break;
		end;

		var LExample := Dataset.GetExample(Indices[i]);
		TokenizedArr[i] := Vocabulary.Tokenize(LExample.Text);
	end;

	// Early exit if interrupted during tokenization
	if (WasInterrupted <> 0) then
	begin
		if Assigned(LogProc) then
			LogProc(' - Sanitization interrupted during tokenization.');
		Exit;
	end;

	if Assigned(LogProc) then
		LogProc(Format(' - [Sequential] Building sequences for %d tokenized examples...', [N]));

	// Phase 2: Sequential sequence building (aggregation requires thread safety)
	SeqList := TList<TArray<Integer>>.Create;
	try
		if Mode = smPacked then
		begin
			// Handle Sequence Packing: flatten all documents into one stream with EOS separating them
			var FullStream := TList<Integer>.Create;
			var EOS_ID := Ord(TSpecialToken.stEOS);
			try
				if Assigned(LogProc) then
					LogProc(' - [Packed] Flattening tokenized documents into a single stream...');

				for idx := 0 to N - 1 do
				begin
					// Sanitize (UNK map) but don't truncate or force BOS/EOS here
					var SanitizedSeq := SanitizeSeqNoTruncateWithStats(TokenizedArr[idx], VocabSize, Stats);
					SanitizeAggUpdate(Agg, Stats);

					if Length(SanitizedSeq) > 0 then
					begin
						FullStream.AddRange(SanitizedSeq);
						// Separate documents with EOS
						if FullStream[FullStream.Count - 1] <> EOS_ID then
							FullStream.Add(EOS_ID);
					end;

					if Assigned(LogProc) and (LogEvery > 0) and (idx > 0) and ((idx mod (LogEvery * 2)) = 0) then
						LogProc(Format(' - Packed %d/%d documents...', [idx, N]));
				end;

				if Assigned(LogProc) then
					LogProc(Format(' - Total tokens in stream: %d. Slicing into chunks of %d...', [FullStream.Count, SafeMaxSeqLen]));

				// Slice FullStream into fixed-size chunks
				var startIdx := 0;
				var StreamCount := FullStream.Count;
				while startIdx < StreamCount do
				begin
					var LChunkLen := SafeMaxSeqLen;
					if startIdx + LChunkLen > StreamCount then
						LChunkLen := StreamCount - startIdx;

					if LChunkLen >= 2 then
					begin
						var chunk: TArray<Integer>;
						SetLength(chunk, LChunkLen);
						// Copy data from TList internal array
						Move(FullStream.List[startIdx], chunk[0], LChunkLen * SizeOf(Integer));
						SeqList.Add(chunk);
					end;
					Inc(startIdx, SafeMaxSeqLen);
				end;
			finally
				FullStream.Free;
			end;
		end
		else
		begin
			// Existing Truncate/Chunk logic
			for idx := 0 to N - 1 do
			begin
				// Check for interruption
				if Assigned(ShouldStopFunc) and ShouldStopFunc() then
				begin
					if Assigned(LogProc) then
						LogProc(' - Sanitization interrupted.');
					Break;
				end;

				// Build sequences (1 for Truncate, N for Chunk)
				SeqGroups := BuildSequencesForExample(TokenizedArr[idx], VocabSize, SafeMaxSeqLen, Mode, ChunkLen, ChunkStride,
					Stats, ChunksCreated);

				SanitizeAggUpdate(Agg, Stats);

				// Add all generated sequences to the list
				for k := 0 to High(SeqGroups) do
					SeqList.Add(SeqGroups[k]);

				if Assigned(LogProc) and (LogEvery > 0) and (idx > 0) and ((idx mod LogEvery) = 0) then
					LogProc(Format(' - Processed %d/%d | %s | seqs_out=%d', [idx, N, SanitizeAggReport(Agg), SeqList.Count]));
			end;
		end;

		AllSeqs := SeqList.ToArray;

		if Assigned(LogProc) then
			LogProc(Format('%s | seqs_out=%d', [SanitizeAggReport(Agg), Length(AllSeqs)]));
	finally
		SeqList.Free;
	end;
end;

end.
