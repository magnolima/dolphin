{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	Dataset management for PascalGPT

	# PascalGPT.Dataset v0.11.2  API: 2025-11-12

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(rows, cols). Source:	https://github.com/mikerabat/mrmath/wiki
 =============================================================================== }

unit PascalGPT.Dataset;

interface

uses
	System.SysUtils,
	System.Classes,
	System.IOUtils,
	System.StrUtils,
	System.JSON,
	System.Generics.Collections,
	System.Generics.Defaults,
	System.RegularExpressions,
	System.Math,
	System.Diagnostics,
	PascalGPT.Types,
	PascalGPT.Storage,
	PascalGPT.BPETokenizer;

type
	// Raised when a .csv file does not meet the required spec (must have a 'text' column)
	ECSVFormatError = class(Exception);

	// Training example types - matches RustGPT's dual-phase training
	TExampleType = (etFactual, etInstruction);

	// Individual training example with metadata
	TTrainingExample = record
		Text: string;
		ExampleType: TExampleType;
		OriginalLine: Integer;
		TokenCount: Integer; // Cached for performance

		class function CreateFactual(const AText: string; ALineNum: Integer = 0): TTrainingExample; static;
		class function CreateInstruction(const AText: string; ALineNum: Integer = 0): TTrainingExample; static;
		procedure Clear;
		function IsEmpty: Boolean;
		function WordCount: Integer;
	private
		procedure UpdateTokenCount;
	end;

	// Progress callback for large dataset processing
	TProgressCallback = procedure(ProcessedLines, TotalLines: Integer; const Status: string) of object;

	// Dataset configuration
	TDatasetConfig = record
		MaxExamples: Integer; // Limit number of examples (0 = unlimited)
		MaxVocabularySize: Integer; // Vocabulary limit (0 = unlimited)
		MinWordFrequency: Integer; // Minimum word frequency to include
		ProgressInterval: Integer; // Progress report every N lines
		WordFrequencyBatchSize: Integer; // Unique words per batch flush to DB
		EnableCaseInsensitive: Boolean; // Case-insensitive vocabulary
		FilterShortWords: Boolean;      // Remove words < 2 characters
		FilterNumbers: Boolean;         // Remove pure numeric tokens
		CSVDelimiter: Char;             // Field separator for CSV files (default ',')
		CSVTextColumn: string;          // Header name of the text column (default 'text')

		class function CreateDefault: TDatasetConfig; static;
		class function CreateForBPE: TDatasetConfig; static;
	end;

	// Main dataset class - optimized and BPE-ready
	TPascalGPTDataset = class
	private
		FExamples: TList<TTrainingExample>;
		FHSUniqueWords: THashSet<string>;
		FWordFrequencies: TDictionary<string, Integer>; // BPE input: pre-token -> frequency (S20, see CountPreTokens)
		FPreTokenRegex: TRegEx; // the BPE encoder's pre-tokenizer (GPT2_REGEX_PATTERN)
		FConfig: TDatasetConfig;
		FFileName: string;
		FDatasetName: string; // default based on FFileName;
		FTotalWords: Integer;
		FUniqueWords: Integer;
		FLogger: TStringList;
		FStopwatch: TStopwatch;
		FOnProgress: TProgressCallback;
    FFullLogLevel: Boolean;
    FSkipWordFrequency: Boolean; // Skip word frequency DB when loading from cache
		FPendingWordBatch: TDictionary<string, Integer>;
		// Private processing methods
		function DetectExampleType(const Line: string): TExampleType;
		function CleanText(const Text: string): string;
		function ExtractWordsFromText(const Text: string): TArray<string>;
		procedure ProcessLine(const Line: string; LineNumber: Integer);
		// procedure UpdateWordCounts(const Words: TArray<string>);
		procedure UpdateWordCountsAndPersist(const Words: TArray<string>);
		procedure CountPreTokens(const Text: string);
		procedure AddToLog(const AText: string; Display: Boolean = true);
		function GetExampleCount: Integer;
		function ShouldIncludeWord(const Word: string): Boolean;
		procedure ReportProgress(ProcessedLines, TotalLines: Integer; const Status: string);
		function EstimateSampleSize(const FileName: string): Integer;
		procedure FlushPendingWordBatch;
		// CSV helpers
		function IsCSVFile(const FileName: string): Boolean;
		function ParseCSVRow(const Line: string; Delimiter: Char): TArray<string>;
	public
		constructor Create; overload;
		constructor Create(const Config: TDatasetConfig); overload;
		destructor Destroy; override;

		// Core loading functionality
		procedure LoadFromTextFile(const FileName: string; ACSVTextColumn: string = '');
		procedure LoadFromString(const Data: string; const SourceName: string = 'String Input');
		procedure LoadFromStringList(const Lines: TStringList; const SourceName: string = 'StringList Input');

		// Data access and utilities
		function GetRandomExample: TTrainingExample;
		function GetRandomFactualExample: TTrainingExample;
		function GetRandomInstructionExample: TTrainingExample;
		function GetExample(Index: Integer): TTrainingExample;

		// Statistics and analysis
		procedure ShowStatistics;
		procedure ShowDetailedStats;
		procedure ShowVocabularyStats(TopCount: Integer = 20);
		function GetFactualCount: Integer;
		function GetInstructionCount: Integer;
		function GetAverageWordLength: Double;

		// Export and debugging
		procedure ExportToTextFile(const FileName: string);

		// Validation methods
		function ValidateDataset: Boolean;
		function HasSufficientData: Boolean;

		// BPE preparation methods
		function GetWordFrequency(const Word: string): Integer; // pre-token frequency (BPE input), e.g. ' the'

		// Properties for integration
		property FullLog: boolean read FFullLogLevel;
		property Examples: TList<TTrainingExample> read FExamples;
		property UniqueWords: Integer read FUniqueWords;
		property WordFrequencies: TDictionary<string, Integer> read FWordFrequencies; // BPE pre-tokens, not \w+ words
		property Config: TDatasetConfig read FConfig write FConfig;
		property ExampleCount: Integer read GetExampleCount;
		property TotalWords: Integer read FTotalWords;
		property SourceFileName: string read FFileName;
		property DatasetName: string read FDatasetName write FDatasetName;
		property Logger: TStringList read FLogger write FLogger;
		property OnProgress: TProgressCallback read FOnProgress write FOnProgress;
		property SkipWordFrequency: Boolean read FSkipWordFrequency write FSkipWordFrequency;
	end;

	// Sentence Embeddings support
	TSentencePair = record
		Text1: string;
		Text2: string;
		class function Create(const A, B: string): TSentencePair; static;
	end;

// Load sentence pairs from JSONL with field mapping
function LoadSentencePairsFromJSONL(const FilePath: string; 
	const FieldMap: TDictionary<string, string> = nil): TArray<TSentencePair>;

	// Utility functions for text processing
function IsUserAssistantFormat(const Line: string): Boolean;
function ExtractUserInput(const Line: string): string;
function ExtractAssistantResponse(const Line: string): string;
function CountWords(const Text: string): Integer;
function IsValidWord(const Word: string; FilterShort, FilterNumbers: Boolean): Boolean;

implementation

{ ===============================================================================
	TDatasetConfig Implementation
	=============================================================================== }

class function TDatasetConfig.CreateDefault: TDatasetConfig;
begin
	Result.MaxExamples := 0; // Unlimited
	Result.MaxVocabularySize := 0; // Unlimited
	Result.MinWordFrequency := 100; // Include all words
	Result.ProgressInterval := 10000; // Report every 10k lines
	Result.WordFrequencyBatchSize := 200000; // Flush every 200k unique words
	Result.EnableCaseInsensitive := true;
	Result.FilterShortWords := true;
	Result.FilterNumbers := False;
	Result.CSVDelimiter := ',';
	Result.CSVTextColumn := 'text'; // Column name to extract from CSV files
end;

class function TDatasetConfig.CreateForBPE: TDatasetConfig;
begin
	Result := CreateDefault;
	Result.MaxVocabularySize := 50000; // Reasonable BPE vocab size
	Result.MinWordFrequency := 2; // Remove singleton words
	Result.FilterShortWords := true; // Remove very short words
	Result.FilterNumbers := true; // Remove pure numbers for BPE
end;

{ ===============================================================================
	TTrainingExample Implementation
	=============================================================================== }

class function TTrainingExample.CreateFactual(const AText: string; ALineNum: Integer): TTrainingExample;
begin
	Result.Text := AText.Trim;
	Result.ExampleType := etFactual;
	Result.OriginalLine := ALineNum;
	Result.UpdateTokenCount;
end;

class function TTrainingExample.CreateInstruction(const AText: string; ALineNum: Integer): TTrainingExample;
begin
	Result.Text := AText.Trim;
	Result.ExampleType := etInstruction;
	Result.OriginalLine := ALineNum;
	Result.UpdateTokenCount;
end;

procedure TTrainingExample.Clear;
begin
	Text := '';
	ExampleType := etFactual;
	OriginalLine := 0;
	TokenCount := 0;
end;

function TTrainingExample.IsEmpty: Boolean;
begin
	Result := Text.Trim.IsEmpty;
end;

function TTrainingExample.WordCount: Integer;
begin
	if TokenCount = 0 then
		UpdateTokenCount;
	Result := TokenCount;
end;

procedure TTrainingExample.UpdateTokenCount;
begin
	TokenCount := CountWords(Text);
end;

{ ===============================================================================
	TPascalGPTDataset Implementation
	=============================================================================== }

constructor TPascalGPTDataset.Create;
begin
	Create(TDatasetConfig.CreateDefault);
end;

constructor TPascalGPTDataset.Create(const Config: TDatasetConfig);
begin
	inherited Create;
	FConfig := Config;
	FExamples := TList<TTrainingExample>.Create;

	FWordFrequencies := TDictionary<string, Integer>.Create;
	FPreTokenRegex := TRegEx.Create(GPT2_REGEX_PATTERN, [roCompiled, roSingleLine]); // same options as TBPEProcessor
	FPendingWordBatch := TDictionary<string, Integer>.Create;
	FTotalWords := 0;
	FFileName := '';
	FStopwatch := TStopwatch.Create;
end;

destructor TPascalGPTDataset.Destroy;
begin
	FlushPendingWordBatch;
	FExamples.Free;
	FWordFrequencies.Free;
	FPendingWordBatch.Free;
	inherited;
end;

{ ===============================================================================
	Core Loading Methods - Optimized for Large Files
	=============================================================================== }

function TPascalGPTDataset.EstimateSampleSize(const FileName: string): Integer;
var
	FileSize: Int64;
	SampleReader: TStreamReader;
	SampleLines, SampleBytes: Integer;
	Line: string;
begin
	// Estimate total lines by sampling first 1000 lines
	Result := 0;
	FileSize := TFile.GetSize(FileName);

	if FileSize < 1024 then
	begin
		Result := 100; // Small file estimate
		Exit;
	end;

	SampleReader := TStreamReader.Create(FileName, TEncoding.UTF8);
	try
		SampleLines := 0;
		SampleBytes := 0;

		while (not SampleReader.EndOfStream) and (SampleLines < 1000) do
		begin
			Line := SampleReader.ReadLine;
			Inc(SampleLines);
			Inc(SampleBytes, Length(Line) + 2); // +2 for CRLF
		end;

		if SampleLines > 0 then
			Result := Round((FileSize / SampleBytes) * SampleLines)
		else
			Result := 1000;

	finally
		SampleReader.Free;
	end;
end;

procedure TPascalGPTDataset.LoadFromTextFile(const FileName: string; ACSVTextColumn: string = '');
var
  Reader: TStreamReader;
  Line: string;
  LineNumber, ProcessedCount, EstimatedLines: Integer;
  NextPct, Pct: Integer;
  Rate: Double;
  // CSV-specific locals
  IsCsv: Boolean;
  CSVHeaders: TArray<string>;
  CSVFields: TArray<string>;
  TextColIdx, i: Integer;
  Delim: Char; // CSV only

  // S11: a quoted CSV field may span lines; a record ends where its quotes are balanced
  // ("" inside a field counts twice, so the parity of '"' tells whether a quote is open).
  function QuoteOpen(const S: string): Boolean;
  var
    C: Char;
    N: Integer;
  begin
    N := 0;
    for C in S do
      if C = '"' then
        Inc(N);
    Result := Odd(N);
  end;

  function ReadRecord: string;
  begin
    Result := Reader.ReadLine;
    if IsCsv then
      while QuoteOpen(Result) and not Reader.EndOfStream do
        Result := Result + #10 + Reader.ReadLine;
  end;

  // Delimiter: tab for .tsv; for .csv the most frequent of , ; tab in the header row
  function DetectDelimiter(const Header: string): Char;
  var
    C: Char;
    Best, N: Integer;
  begin
    if SameText(TPath.GetExtension(FileName), '.tsv') then
      Exit(#9);
    Result := FConfig.CSVDelimiter;
    Best := 0;
    for C in [',', ';', #9] do
    begin
      N := Header.CountChar(C);
      if N > Best then
      begin
        Best := N;
        Result := C;
      end;
    end;
  end;

begin
  if not TFile.Exists(FileName) then
    raise EFileNotFoundException.CreateFmt('Dataset file not found: %s', [FileName]);

//  AddToLog(Format('Loading dataset from: %s (%.1f MB)', [FileName, TFile.GetSize(FileName) / 1024 / 1024]));
  FFileName := FileName;
	FConfig.CSVTextColumn := ACSVTextColumn;
  FDatasetName := ExtractFileName(FFileName);
  FDatasetName := StringReplace(FDatasetName, TPath.GetExtension(FDatasetName), '', []);

  // Only create/update word frequency DB if not skipping (i.e., fresh run)
  if not FSkipWordFrequency then
  begin
    if not TPascalGPTStorage.TryCreateWordFrequencyCache then
    begin
      AddToLog('Database "' + WORDSFREQUENCY_DB + '" couldn''t be created. Already in use?');
      ExitCode := 1;
      Exit;
    end;
    AddToLog(' - Created/opened "' + WORDSFREQUENCY_DB + '" words persistent database');
    Assert(TPascalGPTStorage.ConnWordsFrequency.Connected, 'wf closed');
  end
  else
  begin
    // Loading from cache - skip text file processing entirely
    AddToLog(' - Loading from cache (skipping text file processing)');
    if TPascalGPTStorage.TryCreateWordFrequencyCache then
    begin
      FUniqueWords := TPascalGPTStorage.RowCount(dtWordsFrequency);
      TPascalGPTStorage.CloseDatabase(dtWordsFrequency);
      AddToLog(Format(' - Loaded word count from cache: %d unique words', [FUniqueWords]));
    end;
    Exit;
  end;

  // Clear previous data
  FExamples.Clear;
  FWordFrequencies.Clear;
  FTotalWords := 0;
  ProcessedCount := 0;
  LineNumber := 0;

  IsCsv := IsCSVFile(FileName);
  Delim := FConfig.CSVDelimiter;
  TextColIdx := -1;

  // Estimate total lines for progress reporting
  EstimatedLines := EstimateSampleSize(FileName);
  AddToLog(Format(' - Estimated sample size: %d', [EstimatedLines]));

  NextPct := 10;

  FStopwatch.Reset;
  FStopwatch.Start;
  Reader := TStreamReader.Create(FileName, TEncoding.UTF8);
  try
    // ---------- CSV header resolution ----------
    if IsCsv then
    begin
      if Reader.EndOfStream then
        raise ECSVFormatError.Create('CSV file has no header row');

      Line := Reader.ReadLine;
      Delim := DetectDelimiter(Line);
      CSVHeaders := ParseCSVRow(Line, Delim);

      // Locate the configured text column (case-insensitive)
      for i := 0 to High(CSVHeaders) do
        if SameText(CSVHeaders[i].Trim, FConfig.CSVTextColumn) then
        begin
          TextColIdx := i;
          Break;
        end;

      if TextColIdx < 0 then
        raise ECSVFormatError.CreateFmt(
          'CSV file "%s" has no "%s" column.' + sLineBreak +
          'Found columns: [%s]',
					[ExtractFileName(FileName), FConfig.CSVTextColumn, String.Join(', ', CSVHeaders)]);

      AddToLog(Format(' - CSV mode: reading column %d ("%s"), delimiter %s', [TextColIdx, CSVHeaders[TextColIdx],
        System.StrUtils.IfThen(Delim = #9, 'TAB', '"' + Delim + '"')]));
    end;
    // ------------------------------------------

    while not Reader.EndOfStream do
    begin
      Line := ReadRecord;
      Inc(LineNumber);

      if Line = '' then
        Continue;

      // Check limits
      if (FConfig.MaxExamples > 0) and (ProcessedCount >= FConfig.MaxExamples) then
      begin
        AddToLog(Format('Reached maximum examples limit: %d', [FConfig.MaxExamples]));
        Break;
      end;

      // For CSV: extract only the text column value
      if IsCsv then
      begin
        CSVFields := ParseCSVRow(Line, Delim);
        // Silently skip malformed rows that are too short
        if TextColIdx >= Length(CSVFields) then
          Continue;
        Line := CSVFields[TextColIdx];
        if Line.Trim.IsEmpty then
          Continue;
      end;

      ProcessLine(Line, LineNumber);
      Inc(ProcessedCount);

      // Progress reporting (every 10% based on line count)
      if EstimatedLines > 0 then
      begin
        Pct := (LineNumber * 100) div EstimatedLines;
        if Pct >= NextPct then
        begin
          AddToLog(Format(' - %d%% | lines=%d/%d | examples=%d | vocab=%d',
            [NextPct, LineNumber, EstimatedLines, ProcessedCount, FUniqueWords]));
          while (NextPct <= Pct) do
            Inc(NextPct, 10);
        end;
      end;

      // Vocabulary size limit check
      if (FConfig.MaxVocabularySize > 0) and (FUniqueWords >= FConfig.MaxVocabularySize) then
      begin
        AddToLog(Format('Reached vocabulary size limit: %d', [FConfig.MaxVocabularySize]));
        Break;
      end;
    end;
  finally
    Reader.Free;
    FlushPendingWordBatch;
    FUniqueWords := TPascalGPTStorage.RowCount(dtWordsFrequency);
    TPascalGPTStorage.CloseDatabase(dtWordsFrequency);
    FStopwatch.Stop;
  end;

  AddToLog(Format('Dataset loading completed in %.2f seconds', [FStopwatch.Elapsed.TotalSeconds]));

  if FStopwatch.Elapsed.TotalSeconds > 0 then
    Rate := LineNumber / FStopwatch.Elapsed.TotalSeconds
  else
    Rate := 0;

  AddToLog(Format('Processing rate: %.0f lines/second', [Rate]));
end;


procedure TPascalGPTDataset.LoadFromString(const Data: string; const SourceName: string);
var
	Lines: TStringList;
begin
	Lines := TStringList.Create;
	try
		Lines.Text := Data;
		LoadFromStringList(Lines, SourceName);
	finally
		Lines.Free;
	end;
end;

procedure TPascalGPTDataset.LoadFromStringList(const Lines: TStringList; const SourceName: string);
var
	i: Integer;
	Line: string;
	ProcessedCount: Integer;
begin
	AddToLog(Format('Processing %d lines from %s', [Lines.Count, SourceName]));

	// Clear existing data
	FExamples.Clear;
	FUniqueWords := 0;
	FWordFrequencies.Clear;
	FTotalWords := 0;
	ProcessedCount := 0;

	FStopwatch.Start;
	for i := 0 to Lines.Count - 1 do
	begin
		Line := Lines[i].Trim;

		// Skip empty lines and comments
		if (Line = '') or (Line.StartsWith('#')) or (Line.StartsWith('//')) then
			Continue;

		ProcessLine(Line, i + 1);
		Inc(ProcessedCount);

		// Progress for large StringLists
		if (ProcessedCount mod FConfig.ProgressInterval = 0) and (Lines.Count > FConfig.ProgressInterval) then
			ReportProgress(i + 1, Lines.Count, Format('Processing line %d', [i + 1]));
	end;
	FStopwatch.Stop;

	AddToLog(Format('StringList processing completed in %.2f seconds', [FStopwatch.Elapsed.TotalSeconds]));
	AddToLog(Format('Successfully processed %d examples from %d lines', [ProcessedCount, Lines.Count]));
	AddToLog(Format('Vocabulary size: %d unique words', [FUniqueWords]));
	AddToLog(Format('Total words: %d', [FTotalWords]));
end;

{ ===============================================================================
	CSV Helpers
	=============================================================================== }

function TPascalGPTDataset.IsCSVFile(const FileName: string): Boolean;
var
  Ext: string;
begin
  Ext := LowerCase(TPath.GetExtension(FileName));
  Result := (Ext = '.csv') or (Ext = '.tsv');
end;

function TPascalGPTDataset.ParseCSVRow(const Line: string; Delimiter: Char): TArray<string>;
var
  Fields: TList<string>;
  Buf: string;
  InQuote: Boolean;
  Ch: Char;
  i: Integer;
begin
  // RFC-4180 single-line parser.
  // Supports:
  //   plain fields:          hello,world
  //   quoted fields:         "hello, world"
  //   embedded double-quote: "she said ""hi"""  -> she said "hi"
  Fields := TList<string>.Create;
  try
    Buf    := '';
    InQuote := False;
    i := 1;

    while i <= Length(Line) do
    begin
      Ch := Line[i];

      if InQuote then
      begin
        if Ch = '"' then
        begin
          // Peek ahead: "" inside a quoted field = a single literal quote
          if (i < Length(Line)) and (Line[i + 1] = '"') then
          begin
            Buf := Buf + '"';
            Inc(i); // skip the second "
          end
          else
            InQuote := False; // closing quote
        end
        else
          Buf := Buf + Ch;
      end
      else
      begin
        if Ch = '"' then
          InQuote := True     // opening quote
        else if Ch = Delimiter then
        begin
          Fields.Add(Buf);    // field boundary
          Buf := '';
        end
        else
          Buf := Buf + Ch;
      end;

      Inc(i);
    end;

    Fields.Add(Buf); // last (or only) field
    Result := Fields.ToArray;
  finally
    Fields.Free;
  end;
end;

{ ===============================================================================
	Text Processing Methods - Enhanced
	=============================================================================== }

procedure TPascalGPTDataset.ProcessLine(const Line: string; LineNumber: Integer);
var
	CleanedText: string;
	ExampleType: TExampleType;
	Example: TTrainingExample;
	Words: TArray<string>;
begin
	CleanedText := CleanText(Line);

	if CleanedText.IsEmpty then
		Exit;

	ExampleType := DetectExampleType(Line);

	// Create training example
	case ExampleType of
		etFactual:
			Example := TTrainingExample.CreateFactual(CleanedText, LineNumber);
		etInstruction:
			Example := TTrainingExample.CreateInstruction(CleanedText, LineNumber);
	end;

	// Add to collection
	FExamples.Add(Example);

	// Extract and count words (skip persistence when loading from cache)
	Words := ExtractWordsFromText(CleanedText);
	if not FSkipWordFrequency then
	begin
		UpdateWordCountsAndPersist(Words); // word statistics (words DB, TotalWords)
		CountPreTokens(CleanedText); // BPE training input
	end;
end;

function TPascalGPTDataset.DetectExampleType(const Line: string): TExampleType;
begin
	// Check for User:/Assistant: pattern (instruction tuning format)
	if IsUserAssistantFormat(Line) then
		Result := etInstruction
	else
		Result := etFactual; // Default to factual (pre-training)
end;

function TPascalGPTDataset.CleanText(const Text: string): string;
var
	Regex: TRegEx;
begin
	Result := Text.Trim;

	// Remove multiple spaces
	Regex := TRegEx.Create('\s+');
	Result := Regex.Replace(Result, ' ');

	// Remove problematic characters but keep punctuation
	Result := StringReplace(Result, #13#10, ' ', [rfReplaceAll]);
	Result := StringReplace(Result, #9, ' ', [rfReplaceAll]);

	// Ensure sentence ends with punctuation (like RustGPT expects)
	if (Result <> '') and not CharInSet(Result[Length(Result)], ['.', '!', '?', ':']) then
		Result := Result + '.';
end;

function TPascalGPTDataset.ExtractWordsFromText(const Text: string): TArray<string>;
var
	Regex: TRegEx;
	Matches: TMatchCollection;
	Match: TMatch;
	WordList: TList<string>;
	ProcessedWord: string;
begin
	// Extract words (alphanumeric sequences) - similar to basic tokenization
	Regex := TRegEx.Create('\b\w+\b');
	Matches := Regex.Matches(Text);

	WordList := TList<string>.Create;
	try
		for Match in Matches do
		begin
			if Match.Value.Length > 0 then
			begin
				ProcessedWord := Match.Value;
				if FConfig.EnableCaseInsensitive then
					ProcessedWord := ProcessedWord.ToLower;

				// if ShouldIncludeWord(ProcessedWord) then
				WordList.Add(ProcessedWord);
			end;
		end;
		Result := WordList.ToArray;
	finally
		WordList.Free;
	end;
end;

function TPascalGPTDataset.ShouldIncludeWord(const Word: string): Boolean;
begin
	Result := IsValidWord(Word, FConfig.FilterShortWords, FConfig.FilterNumbers);

	// Additional frequency-based filtering could be added here
	if Result and (FConfig.MinWordFrequency > 1) then
	begin
		// For now, we include all words and filter later
		// This could be optimized in a second pass
		Result := true;
	end;
end;

// Directy Pesirsts into SQLite
procedure TPascalGPTDataset.UpdateWordCountsAndPersist(const Words: TArray<string>);
var
	Word: string;
	CurrentFreq: Integer;
begin

	// 1. Contar as palavras do lote atual (na memória)
	for Word in Words do
	begin
		if FPendingWordBatch.TryGetValue(Word, CurrentFreq) then
			FPendingWordBatch[Word] := CurrentFreq + 1
		else
		begin
			Inc(FUniqueWords);
			FPendingWordBatch.Add(Word, 1);
		end;
		Inc(FTotalWords); // Manter o contador total
	end;

	if (FConfig.WordFrequencyBatchSize > 0) and (FPendingWordBatch.Count >= FConfig.WordFrequencyBatchSize) then
		FlushPendingWordBatch;
end;

// S20: the BPE merges are learned from the same pre-tokens that TBPEProcessor.Encode later splits
// the text into (GPT-2 pattern: ' word', ' 123', ' ...', whitespace runs), case preserved. Learning
// them from the \w+ words of ExtractWordsFromText (lowercased when EnableCaseInsensitive) meant no
// merge ever covered a space, punctuation or an uppercase word the way the encoder sees it.
procedure TPascalGPTDataset.CountPreTokens(const Text: string);
var
	Match: TMatch;
	Freq: Integer;
begin
	for Match in FPreTokenRegex.Matches(Text) do
		if FWordFrequencies.TryGetValue(Match.Value, Freq) then
			FWordFrequencies[Match.Value] := Freq + 1
		else
			FWordFrequencies.Add(Match.Value, 1);
end;

procedure TPascalGPTDataset.FlushPendingWordBatch;
begin
	if (FPendingWordBatch.Count = 0) or FSkipWordFrequency then
		Exit;

	TPascalGPTStorage.FlushWordsFrequency(FPendingWordBatch);
	FPendingWordBatch.Clear;
end;

{ ===============================================================================
	Enhanced Statistics and Analysis
	=============================================================================== }

procedure TPascalGPTDataset.ShowStatistics;
begin
	AddToLog('=== PascalGPT Dataset Statistics ===');
	AddToLog(Format('Source: %s', [IfThen(FFileName <> '', FFileName, 'String input')]));
	AddToLog(Format('Total Examples: %d', [FTotalWords]));
	AddToLog(Format('Factual Examples: %d', [GetFactualCount]));
	AddToLog(Format('Instruction Examples: %d', [GetInstructionCount]));
	AddToLog(Format('Vocabulary Size: %d unique words', [FUniqueWords]));
	AddToLog(Format('Total Words: %d', [FTotalWords]));
	AddToLog(Format('Average Length: %.1f words per example', [GetAverageWordLength]));
	if FStopwatch.IsRunning or (FStopwatch.ElapsedMilliseconds > 0) then
		AddToLog(Format('Processing Time: %.2f seconds', [FStopwatch.Elapsed.TotalSeconds]));
	AddToLog('');
end;

procedure TPascalGPTDataset.ShowVocabularyStats(TopCount: Integer);
var
	TopWords: TArray<TWordFrequency>;
	i: Integer;
begin
	AddToLog('=== Vocabulary Analysis ===');
	AddToLog(Format('Total unique words: %d', [FUniqueWords]));
	AddToLog(Format('Total word occurrences: %d', [FTotalWords]));
	AddToLog(Format('Average word frequency: %.2f', [FTotalWords / Max(1, FUniqueWords)]));

	// TopWords := GetVocabularyDistribution;
	AddToLog(Format('Top %d most frequent words:', [Min(TopCount, Length(TopWords))]));

	for i := 0 to Min(TopCount - 1, Length(TopWords) - 1) do
	begin
		AddToLog(Format('%3d. %-15s (freq: %6d)', [i + 1, TopWords[i].Word, TopWords[i].Frequency]));
	end;

end;

{ ===============================================================================
	BPE Preparation Methods
	=============================================================================== }

function TPascalGPTDataset.GetWordFrequency(const Word: string): Integer;
begin
	if not FWordFrequencies.TryGetValue(Word, Result) then
		Result := 0;
end;

{ ===============================================================================
	Utility Methods
	=============================================================================== }

procedure TPascalGPTDataset.ReportProgress(ProcessedLines, TotalLines: Integer; const Status: string);
var
	ProgressPct: Double;
begin
	if TotalLines > 0 then
		ProgressPct := (ProcessedLines / TotalLines) * 100
	else
		ProgressPct := 0;

	AddToLog(Format('Progress: %d/%d (%.1f%%) - %s', [ProcessedLines, TotalLines, ProgressPct, Status]));

	if Assigned(FOnProgress) then
		FOnProgress(ProcessedLines, TotalLines, Status);
end;

{ ===============================================================================
	Remaining Original Implementation
	=============================================================================== }

procedure TPascalGPTDataset.ShowDetailedStats;
var
	i: Integer;
	Example: TTrainingExample;
begin
	ShowStatistics;
	Writeln;
	AddToLog('=== First 5 Examples Preview ===');

	for i := 0 to Min(4, FExamples.Count - 1) do
	begin
		Example := FExamples[i];
		AddToLog(Format('%d. [%s] %s', [i + 1, IfThen(Example.ExampleType = etFactual, 'FACTUAL', 'INSTRUCTION'),
			 Copy(Example.Text, 1, 80) + IfThen(Length(Example.Text) > 80, '...', '')]));
	end;

	if FExamples.Count > 5 then
		AddToLog(Format('... and %d more examples', [FExamples.Count - 5]));

end;

function TPascalGPTDataset.GetRandomExample: TTrainingExample;
begin
	if FExamples.Count = 0 then
		raise Exception.Create('No examples available');
	Result := FExamples[Random(FExamples.Count)];
end;

function TPascalGPTDataset.GetRandomFactualExample: TTrainingExample;
var
	FactualExamples: TList<TTrainingExample>;
	Example: TTrainingExample;
begin
	FactualExamples := TList<TTrainingExample>.Create;
	try
		for Example in FExamples do
		begin
			if Example.ExampleType = etFactual then
				FactualExamples.Add(Example);
		end;

		if FactualExamples.Count = 0 then
			raise Exception.Create('No factual examples available');
		Result := FactualExamples[Random(FactualExamples.Count)];
	finally
		FactualExamples.Free;
	end;
end;

function TPascalGPTDataset.GetRandomInstructionExample: TTrainingExample;
var
	InstructionExamples: TList<TTrainingExample>;
	Example: TTrainingExample;
begin
	InstructionExamples := TList<TTrainingExample>.Create;
	try
		for Example in FExamples do
		begin
			if Example.ExampleType = etInstruction then
				InstructionExamples.Add(Example);
		end;

		if InstructionExamples.Count = 0 then
			raise Exception.Create('No instruction examples available');
		Result := InstructionExamples[Random(InstructionExamples.Count)];
	finally
		InstructionExamples.Free;
	end;
end;

function TPascalGPTDataset.GetExample(Index: Integer): TTrainingExample;
begin
	if (Index < 0) or (Index >= FExamples.Count) then
		raise EArgumentOutOfRangeException.CreateFmt('Index %d out of range (0-%d)', [Index, FExamples.Count - 1]);
	Result := FExamples[Index];
end;

function TPascalGPTDataset.GetFactualCount: Integer;
var
	Example: TTrainingExample;
begin
	Result := 0;
	for Example in FExamples do
	begin
		if Example.ExampleType = etFactual then
			Inc(Result);
	end;
end;

function TPascalGPTDataset.GetInstructionCount: Integer;
var
	Example: TTrainingExample;
begin
	Result := 0;
	for Example in FExamples do
	begin
		if Example.ExampleType = etInstruction then
			Inc(Result);
	end;
end;

function TPascalGPTDataset.GetAverageWordLength: Double;
begin
	if FTotalWords = 0 then
		Result := 0
	else
		Result := FTotalWords / FTotalWords;
end;

function TPascalGPTDataset.ValidateDataset: Boolean;
begin
	Result := (FTotalWords > 0) and (FUniqueWords > 0) and (FTotalWords > 0);

	if not Result then
	begin
		AddToLog('Dataset validation failed - insufficient data');
		Exit;
	end;

	if GetFactualCount = 0 then
		AddToLog('Warning: No factual examples found');

	if FUniqueWords < 10 then
		AddToLog('Warning: Very small vocabulary (< 10 words)');

	AddToLog('Dataset validation passed');
end;

function TPascalGPTDataset.HasSufficientData: Boolean;
begin
	Result := (FTotalWords >= 5) and (FUniqueWords >= 10) and (FTotalWords >= 50);
end;

procedure TPascalGPTDataset.ExportToTextFile(const FileName: string);
var
	Output: TStringList;
	Example: TTrainingExample;
begin
	Output := TStringList.Create;
	try
		Output.Add('# PascalGPT Dataset Export');
		Output.Add(Format('# Generated: %s', [DateTimeToStr(Now)]));
		Output.Add(Format('# Source: %s', [FFileName]));
		Output.Add(Format('# Words: %d', [FTotalWords]));
		Output.Add(Format('# Examples: %d', [FExamples.Count]));

		for Example in FExamples do
		begin
			Output.Add(Format('# Type: %s, Line: %d', [IfThen(Example.ExampleType = etFactual, 'Factual', 'Instruction'),
				 Example.OriginalLine]));
			Output.Add(Example.Text);
			Output.Add('');
		end;

		Output.SaveToFile(FileName);
		AddToLog(Format('Dataset exported to: %s', [FileName]));
	finally
		Output.Free;
	end;
end;

function TPascalGPTDataset.GetExampleCount: Integer;
begin
	// Return number of training examples (lines), not total word count.
	Result := FExamples.Count;
end;

procedure TPascalGPTDataset.AddToLog(const AText: string; Display: Boolean = true);
begin
	if Display then
		Writeln(AText);
	if Assigned(FLogger) then
		FLogger.Add(AText);
end;

{ ===============================================================================
	Utility Functions - Enhanced
	=============================================================================== }

function IsUserAssistantFormat(const Line: string): Boolean;
var
	TrimmedLine: string;
begin
	TrimmedLine := Line.Trim.ToLower;
	Result := TrimmedLine.StartsWith('user:') or TrimmedLine.StartsWith('assistant:');
end;

function ExtractUserInput(const Line: string): string;
begin
	if Line.Trim.ToLower.StartsWith('user:') then
		Result := Line.Substring(Line.IndexOf(':') + 1).Trim
	else
		Result := '';
end;

function ExtractAssistantResponse(const Line: string): string;
begin
	if Line.Trim.ToLower.StartsWith('assistant:') then
		Result := Line.Substring(Line.IndexOf(':') + 1).Trim
	else
		Result := '';
end;

function CountWords(const Text: string): Integer;
var
	Words: TArray<string>;
begin
	Words := Text.Split([' ', #9, #10, #13], TStringSplitOptions.ExcludeEmpty);
	Result := Length(Words);
end;

function IsValidWord(const Word: string; FilterShort, FilterNumbers: Boolean): Boolean;
var
	i: Integer;
	IsAllDigits: Boolean;
begin
	Result := true;

	// Check minimum length
	if FilterShort and (Length(Word) < 2) then
	begin
		Result := False;
		Exit;
	end;

	// Check if word is all numbers
	if FilterNumbers then
	begin
		IsAllDigits := true;
		for i := 1 to Length(Word) do
		begin
			if not CharInSet(Word[i], ['0' .. '9']) then
			begin
				IsAllDigits := False;
				Break;
			end;
		end;

		if IsAllDigits then
		begin
			Result := False;
			Exit;
		end;
	end;

	// Additional validation could be added here
	// e.g., check for special characters, Unicode validity, etc.

end;

{ TSentencePair }

class function TSentencePair.Create(const A, B: string): TSentencePair;
begin
	Result.Text1 := A;
	Result.Text2 := B;
end;

function LoadSentencePairsFromJSONL(const FilePath: string;
	const FieldMap: TDictionary<string, string> = nil): TArray<TSentencePair>;
const
	// Common field aliases for sentence pair detection (JSONL mode)
	Aliases_A: array[0..13] of string = (
		'sentence1', 's1', 'text_a', 'text1', 'text_left',
		'anchor', 'premise', 'question', 'query', 'prompt',
		'title', 'input', 'subject', 'source');
	Aliases_B: array[0..18] of string = (
		'sentence2', 's2', 'text_b', 'text2', 'text_right',
		'positive', 'hypothesis', 'answer', 'passage',
		'document', 'doc', 'context', 'completion',
		'description', 'output', 'response', 'summary', 'content', 'body');

	// Pipe-delimited format labels for Text1 (before the pipe)
	PipeLabels_A: array[0..3] of string = ('title', 'question', 'anchor', 'prompt');
	// Pipe-delimited format labels for Text2 (after the pipe)
	PipeLabels_B: array[0..3] of string = ('description', 'answer', 'positive', 'context');
var
	Reader: TStreamReader;
	Line, TrimmedLine: string;
	JSONObj: TJSONObject;
	Pairs: TList<TSentencePair>;
	FieldA, FieldB: string;
	Text1, Text2: string;
	Found: Boolean;
	Alias: string;
	ParsedValue: TJSONValue;
	DiagLogged: Boolean;
	PipePos: Integer;
	PartA, PartB: string;
	LabelA, LabelB, ValueA, ValueB: string;
	ColonPos: Integer;
	i: Integer;
	FieldNames: string;
begin
	if not TFile.Exists(FilePath) then
		raise Exception.CreateFmt('JSONL file not found: %s', [FilePath]);

	Reader := TStreamReader.Create(FilePath, TEncoding.UTF8);
	Pairs := TList<TSentencePair>.Create;
	DiagLogged := False;
	try
		while not Reader.EndOfStream do
		begin
			Line := Reader.ReadLine;
			TrimmedLine := Line.Trim;
			if TrimmedLine.IsEmpty then
				Continue;

			// --- Strategy 1: Try JSON parsing ---
			ParsedValue := TJSONObject.ParseJSONValue(TrimmedLine);
			if (ParsedValue <> nil) and (ParsedValue is TJSONObject) then
			begin
				JSONObj := TJSONObject(ParsedValue);
				try
					Text1 := '';
					Text2 := '';

					// Use explicit field map if provided
					if Assigned(FieldMap) then
					begin
						if FieldMap.TryGetValue('sentence1', FieldA) then
							Text1 := JSONObj.GetValue<string>(FieldA, '');
						if FieldMap.TryGetValue('sentence2', FieldB) then
							Text2 := JSONObj.GetValue<string>(FieldB, '');
					end
					else
					begin
						// Auto-detect: try common aliases for Text1
						Found := False;
						for Alias in Aliases_A do
						begin
							if JSONObj.TryGetValue<string>(Alias, Text1) then
							begin
								Found := True;
								Break;
							end;
						end;

						if Found then
						begin
							// Auto-detect: try common aliases for Text2
							Found := False;
							for Alias in Aliases_B do
							begin
								if JSONObj.TryGetValue<string>(Alias, Text2) then
								begin
									Found := True;
									Break;
								end;
							end;
						end;

						// Diagnostic: log fields from first unmatched JSON line
						if (not Found) and (not DiagLogged) then
						begin
							DiagLogged := True;
							FieldNames := '';
							for i := 0 to JSONObj.Count - 1 do
							begin
								if FieldNames <> '' then
									FieldNames := FieldNames + ', ';
								FieldNames := FieldNames + JSONObj.Pairs[i].JsonString.Value;
							end;
							Writeln('LoadSentencePairs: No matching field aliases found in JSONL.');
							Writeln('  Available fields: [' + FieldNames + ']');
							Writeln('  Expected aliases for Text1: sentence1, title, question, anchor, ...');
							Writeln('  Expected aliases for Text2: description, answer, positive, ...');
						end;

						if not Found then
							Continue;
					end;

					// Validate non-empty
					if (not Text1.Trim.IsEmpty) and (not Text2.Trim.IsEmpty) then
						Pairs.Add(TSentencePair.Create(Text1.Trim, Text2.Trim));
				finally
					JSONObj.Free;
				end;
				Continue; // Line handled as JSON, move to next
			end;

			// Free failed parse attempt
			if ParsedValue <> nil then
				ParsedValue.Free;

			// --- Strategy 2: Pipe-delimited plain text ---
			// Format: "Label1: value1 | Label2: value2 <EOS>"
			// Remove trailing <EOS> marker if present
			if TrimmedLine.EndsWith('<EOS>') then
				TrimmedLine := Copy(TrimmedLine, 1, Length(TrimmedLine) - 5).TrimRight;

			PipePos := Pos(' | ', TrimmedLine);
			if PipePos > 0 then
			begin
				PartA := Copy(TrimmedLine, 1, PipePos - 1).Trim;
				PartB := Copy(TrimmedLine, PipePos + 3, Length(TrimmedLine)).Trim;

				// Extract value after "Label: " for each part
				ValueA := '';
				ValueB := '';

				// Parse PartA - look for known labels
				ColonPos := Pos(':', PartA);
				if ColonPos > 0 then
				begin
					LabelA := LowerCase(Copy(PartA, 1, ColonPos - 1).Trim);
					for Alias in PipeLabels_A do
					begin
						if LabelA = Alias then
						begin
							ValueA := Copy(PartA, ColonPos + 1, Length(PartA)).Trim;
							Break;
						end;
					end;
				end;

				// Parse PartB - look for known labels
				ColonPos := Pos(':', PartB);
				if ColonPos > 0 then
				begin
					LabelB := LowerCase(Copy(PartB, 1, ColonPos - 1).Trim);
					for Alias in PipeLabels_B do
					begin
						if LabelB = Alias then
						begin
							ValueB := Copy(PartB, ColonPos + 1, Length(PartB)).Trim;
							Break;
						end;
					end;
				end;

				// If labels weren't recognized but pipe format is present,
				// fall back: treat everything after first colon as value
				if (ValueA = '') and (Pos(':', PartA) > 0) then
					ValueA := Copy(PartA, Pos(':', PartA) + 1, Length(PartA)).Trim;
				if (ValueB = '') and (Pos(':', PartB) > 0) then
					ValueB := Copy(PartB, Pos(':', PartB) + 1, Length(PartB)).Trim;

				if (ValueA <> '') and (ValueB <> '') then
					Pairs.Add(TSentencePair.Create(ValueA, ValueB));
			end
			else if not DiagLogged then
			begin
				// Not JSON and not pipe-delimited: log diagnostic for first problematic line
				DiagLogged := True;
				Writeln('LoadSentencePairs: Line is neither valid JSON nor pipe-delimited format.');
				Writeln('  Sample line: ' + Copy(TrimmedLine, 1, 120));
				Writeln('  Expected JSONL: {"field1": "...", "field2": "..."}');
				Writeln('  Expected pipe:  Title: ... | Description: ... <EOS>');
			end;
		end;

		Result := Pairs.ToArray;
	finally
		Reader.Free;
		Pairs.Free;
	end;
end;

end.
