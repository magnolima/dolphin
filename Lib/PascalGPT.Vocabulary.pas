{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	Dataset management for PascalGPT

	# PascalGPT.Vocabulary v0.11.1  API: 2025-11-11

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(rows, cols). Source:	https://github.com/mikerabat/mrmath/wiki
	=============================================================================== }

unit PascalGPT.Vocabulary;

interface

uses
	System.SysUtils,
	System.Classes,
	System.Generics.Collections,
	System.Generics.Defaults,
	System.StrUtils,
	System.RegularExpressions,
	System.Math,
	PascalGPT.Types,
	PascalGPT.Dataset,
	PascalGPT.BPETokenizer;

// PascalGPT.DatasetUtils,
const
	// Important: BPE Byte-Level needs at least 256 tokens base + 1 special
	SAFE_MIN_VOCAB = 257;

type
	// Main vocabulary class
	TPascalGPTVocabulary = class
	private
		FTokenToId: TDictionary<string, Integer>;
		FIdToToken: TDictionary<Integer, string>;
		FSpecialTokens: TSpecialTokens;
		FFrequencies: TDictionary<string, Integer>;
		FMaxTokenLength: Integer;
		FMinFrequency: Integer;
		FBPEProcessor: TBPEProcessor;
		FLogger: TStringList;
		FFullLogLevel: Boolean;
		// Private processing methods
		procedure AddToken(const Token: string; Frequency: Integer = 1);
		procedure AddSpecialTokens;
		procedure CalculateStatistics;
		procedure AddToLog(const AMessage: string; ADisplay: Boolean = false);
		function SanitizeToken(const Token: string): string;
		function GetSize: Integer;
		function HasUsefulTokenFrequencies: Boolean;
	public
		constructor Create; overload;
		constructor Create(AFrequencies: TDictionary<string, Integer>); overload;
		constructor Create(const TokenDict: TDictionary<Integer, string>); overload;
		constructor CreateFromDataset(Dataset: TPascalGPTDataset; const MinFrequency: Integer = 0;
			 const VocabSize: Integer = 0);
		destructor Destroy; override;

		// Vocabulary building - core functionality
		// BuildFromDataset now does not accept BPETargetVocabSize directly
		procedure BuildFromDataset(Dataset: TPascalGPTDataset; VocabSize: Integer = 0);

		// Tokenization - string ↔ integer conversion (using BPE internally)
		function Tokenize(const Text: string): TArray<Integer>;
		function Detokenize(const TokenIds: TArray<Integer>): string;
		function DetokenizeWithSpaces(const TokenIds: TArray<Integer>): string;

		// Token lookup methods
		function GetTokenId(const Token: string): Integer;
		function GetToken(TokenId: Integer): string;
		function ContainsToken(const Token: string): Boolean;
		function GetTokenFrequency(const Token: string): Integer;

		// Statistics and validation
		procedure ShowStatistics;
		procedure ShowDetailedStats;
		function GetMostFrequentTokens(Count: Integer = 10): TArray<TPair<string, Integer>>;
		function GetRareTokens(MaxFrequency: Integer = 1): TArray<string>;

		// Export and debugging
		procedure ExportToTextFile(const FileName: string);
		procedure SaveBPEModel(const FileName: string);
		procedure LoadBPEModel(const FileName: string);
		procedure RebuildDictionariesFromBPE;

		// Validation methods
		function ValidateVocabulary(ATestString: String): Boolean;
		function TestRoundTrip(const TestText: string): Boolean;

		// Properties for integration with next units
		property FullLog: Boolean read FFullLogLevel;
		property TokenDictionary: TDictionary<Integer, string> read FIdToToken write FIdToToken;
		property Size: Integer read GetSize;
		property SpecialTokens: TSpecialTokens read FSpecialTokens;
		property MaxTokenLength: Integer read FMaxTokenLength;
		property Logger: TStringList read FLogger write FLogger;
		property Frequencies: TDictionary<string, Integer> read FFrequencies;
		property BPEProcessor: TBPEProcessor read FBPEProcessor;
	end;

function PreprocessText(const Text: string): string;

implementation

{ ===============================================================================
	TPascalGPTVocabulary Implementation
	=============================================================================== }

constructor TPascalGPTVocabulary.Create;
begin
	inherited Create;
	FTokenToId := TDictionary<string, Integer>.Create;
	FIdToToken := TDictionary<Integer, string>.Create;
	FFrequencies := TDictionary<string, Integer>.Create;
	FLogger := nil;
	FMaxTokenLength := 0;
end;

constructor TPascalGPTVocabulary.Create(AFrequencies: TDictionary<string, Integer>);
begin
	Create;
	FBPEProcessor := TBPEProcessor.Create(AFrequencies);
end;

constructor TPascalGPTVocabulary.Create(const TokenDict: TDictionary<Integer, string>);
var
	Pair: TPair<Integer, string>;
begin
	Create;
	for Pair in TokenDict do
	begin
		FIdToToken.Add(Pair.Key, Pair.Value);
		FTokenToId.Add(Pair.Value, Pair.Key);
		FFrequencies.Add(Pair.Value, 0);
		if Length(Pair.Value) > FMaxTokenLength then
			FMaxTokenLength := Length(Pair.Value);
	end;

	// Initialize BPE processor and load merges from database
	FBPEProcessor := TBPEProcessor.Create(nil);
	FBPEProcessor.LoadMergesFromDB;
end;

constructor TPascalGPTVocabulary.CreateFromDataset(Dataset: TPascalGPTDataset; const MinFrequency: Integer = 0;
	 const VocabSize: Integer = 0);
begin
	FMinFrequency := MinFrequency;
	Create(Dataset.WordFrequencies);
	BuildFromDataset(Dataset, VocabSize);
end;

destructor TPascalGPTVocabulary.Destroy;
begin
	FTokenToId.Free;
	FIdToToken.Free;
	FFrequencies.Free;
	FBPEProcessor.Free;
	inherited;
end;

{ ===============================================================================
	Vocabulary Building Methods
	=============================================================================== }

procedure TPascalGPTVocabulary.BuildFromDataset(Dataset: TPascalGPTDataset; VocabSize: Integer = 0);
var
	TempWordsFileName: string;
	MaxSafeVocab, CalculatedBPETargetVocabSize: Integer;
begin
	if not Assigned(Dataset) then
		raise EArgumentException.Create('Dataset cannot be nil');

	if Dataset.ExampleCount = 0 then
		raise EArgumentException.Create('Dataset is empty');

	MaxSafeVocab := Dataset.TotalWords;

	// Initial target
	if VocabSize > 0 then
		CalculatedBPETargetVocabSize := VocabSize
	else
		CalculatedBPETargetVocabSize := MAX_BPE_VOCABSIZE; // Default

	if CalculatedBPETargetVocabSize > MaxSafeVocab then
		CalculatedBPETargetVocabSize := MaxSafeVocab;

	if CalculatedBPETargetVocabSize < SAFE_MIN_VOCAB then
		CalculatedBPETargetVocabSize := SAFE_MIN_VOCAB;

	if CalculatedBPETargetVocabSize > MAX_BPE_VOCABSIZE then
		CalculatedBPETargetVocabSize := MAX_BPE_VOCABSIZE;

	AddToLog(Format(' - Building BPE merge rules vocabulary: %d examples, target vocab size = %d',
		 [Dataset.ExampleCount, CalculatedBPETargetVocabSize]), true);

	// ****************************************
	// Build the BPE merge rules from word frequency table
	// Not a neural network training — this just generates merge pairs
	FBPEProcessor.BuildMergeRules(CalculatedBPETargetVocabSize, FMinFrequency);
	// ****************************************

	try
		if FileExists(TempWordsFileName) then
			DeleteFile(TempWordsFileName);
	except
		on E: Exception do
			AddToLog(Format('Failed to delete temporary BPE words file "%s": %s', [TempWordsFileName, E.Message]));
	end;

	// 4. Populate the core vocabulary with the exact BPE tokens and IDs
	for var ID := 0 to High(FBPEProcessor.IdToBytes) do
	begin
		var
		TokenBytes := FBPEProcessor.IdToBytes[ID];
		var
			TokenStr: string;

			// individual byte (0-255) and not printable ASCII
		if (Length(TokenBytes) = 1) and ((TokenBytes[0] < 32) or (TokenBytes[0] > 126)) then
		begin
			// escape bytes non-ASCII
			TokenStr := FBPEProcessor.EscapeBytesForDisplay(TokenBytes);
		end
		else
		begin
			// Well, try decode as UTF-8
			try
				TokenStr := FBPEProcessor.BytesToString(TokenBytes);
				if TokenStr.IsEmpty then
				begin
					if TSpecialTokens.IsSpecialToken(ID) then
						TokenStr := TSpecialTokens.GetSpecialTokenName(ID)
					else
						TokenStr := FBPEProcessor.EscapeBytesForDisplay(TokenBytes);
				end;
			except
				// fall-back to escaped version
				TokenStr := FBPEProcessor.EscapeBytesForDisplay(TokenBytes);
			end;
		end;

		if not FTokenToId.ContainsKey(TokenStr) then
		begin
			try
				FTokenToId.Add(TokenStr, ID);
				FIdToToken.Add(ID, TokenStr);
				FFrequencies.AddOrSetValue(TokenStr, 0);
				if Length(TokenStr) > FMaxTokenLength then
					FMaxTokenLength := Length(TokenStr);
			except
				raise Exception.Create('Duplicate token: ' + TokenStr + ', ID: ' + ID.ToString);
			end;
		end;
	end;

	CalculateStatistics;

	AddToLog(Format(' - Vocabulary built (BPE): %d tokens, max length: %d', [Size, FMaxTokenLength]));
	AddToLog('--- BPE Training Log ---');
	// FLogger.AddStrings(FBPEProcessor.BuildLog);
	AddToLog('------------------------');
end;

{ ===============================================================================
	Tokenization Methods - Core Functionality
	=============================================================================== }
// Superseeded by BPE Tokenization, but useful for small tests
function BasicTokenizeFull(const Text: string): TArray<string>;
var
	Regex: TRegEx;
	Matches: TMatchCollection;
	Match: TMatch;
	TokenList: TList<string>;
begin
	// Captures sequences of letters/numbers, or sequences of punctuation, or sequences of spaces
	Regex := TRegEx.Create('(\p{L}+|\p{N}+|[^\p{L}\p{N}\s]+|\s+)');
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

function PreprocessText(const Text: string): string;
var
	i, j, Len: Integer;
	InSpace: Boolean;
	Ch: Char;
begin

	i := 1;
	Len := Length(Text);
	while (i <= Len) and (Text[i] <= ' ') do
		Inc(i);

	while (Len >= i) and (Text[Len] <= ' ') do
		Dec(Len);

	if i > Len then
	begin
		Result := '';
		Exit;
	end;

	// Pre-allocate result (worst case: same length as trimmed input)
	SetLength(Result, Len - i + 1);

	j := 0;
	InSpace := false;

	// Single pass: replace whitespace and convert to lowercase
	while i <= Len do
	begin
		Ch := Text[i];

		// Check if character is whitespace (space, tab, CR, LF)
		if (Ch = ' ') or (Ch = #9) or (Ch = #13) or (Ch = #10) then
		begin
			if not InSpace then
			begin
				Inc(j);
				Result[j] := ' ';
				InSpace := true;
			end;
		end
		else
		begin
			Inc(j);
			// Convert to lowercase inline
			if (Ch >= 'A') and (Ch <= 'Z') then
				Result[j] := Chr(Ord(Ch) + 32)
			else
				Result[j] := Ch;
			InSpace := false;
		end;

		Inc(i);
	end;

	// Adjust final length
	SetLength(Result, j);
end;

function TPascalGPTVocabulary.Tokenize(const Text: string): TArray<Integer>;
begin
	if Text.Trim.IsEmpty then
	begin
		SetLength(Result, 0);
		Exit;
	end;

	// Use the new byte-level BPE Encode, which handles pre-tokenization, byte conversion, and merges
	Result := FBPEProcessor.Encode(PreprocessText(Text));
end;

function TPascalGPTVocabulary.Detokenize(const TokenIds: TArray<Integer>): string;
var
	TokenId: Integer;
	Tokens: TStringList;
begin
	Tokens := TStringList.Create;
	try
		for TokenId in TokenIds do
		begin
			if not FSpecialTokens.IsSpecialToken(TokenId) then
				Tokens.Add(GetToken(TokenId));
		end;
		Result := String.Join('', Tokens.ToStringArray);
	finally
		Tokens.Free;
	end;
end;

function TPascalGPTVocabulary.DetokenizeWithSpaces(const TokenIds: TArray<Integer>): string;
var
	TokenId: Integer;
	Tokens: TStringList;
begin
	Tokens := TStringList.Create;
	try
		for TokenId in TokenIds do
			Tokens.Add(GetToken(TokenId));

		Result := String.Join(' ', Tokens.ToStringArray);
	finally
		Tokens.Free;
	end;
end;

{ ===============================================================================
	Token Lookup Methods (inalterado)
	=============================================================================== }

function TPascalGPTVocabulary.GetTokenId(const Token: string): Integer;
begin
	if FTokenToId.TryGetValue(Token, Result) then
		Exit;

	Result := Ord(TSpecialToken.stUNK);
end;

function TPascalGPTVocabulary.GetToken(TokenId: Integer): string;
begin
	if FIdToToken.TryGetValue(TokenId, Result) then
		Exit;

	Result := '<UNK>';
end;

function TPascalGPTVocabulary.ContainsToken(const Token: string): Boolean;
begin
	Result := FTokenToId.ContainsKey(Token);
end;

function TPascalGPTVocabulary.GetTokenFrequency(const Token: string): Integer;
begin
	if not FFrequencies.TryGetValue(Token, Result) then
		Result := 0;
end;

{ ===============================================================================
	Statistics and Analysis (inalterado, mas mostrará o vocab size calculado)
	=============================================================================== }

function TPascalGPTVocabulary.HasUsefulTokenFrequencies: Boolean;
var
	Pair: TPair<string, Integer>;
	NonTrivial: Integer;
begin
	NonTrivial := 0;
	for Pair in FFrequencies do
		if Pair.Value > 1 then
		begin
			Inc(NonTrivial);
			if NonTrivial >= 10 then
				Break;
		end;
	Result := NonTrivial >= 10;
end;

procedure TPascalGPTVocabulary.ShowStatistics;
var
	SpecialCount: Integer;
begin
	SpecialCount := 4;

	writeln('=== PascalGPT Vocabulary Statistics ===');
	writeln(Format('Total Tokens: %d', [Size]));
	writeln(Format('Regular Tokens: %d', [Size - SpecialCount]));
	writeln(Format('Special Tokens: %d (PAD, UNK, BOS, EOS)', [SpecialCount]));
	writeln(Format('Max Token Length: %d characters', [FMaxTokenLength]));
	writeln(Format('Token ID Range: 0 to %d', [Size - 1]));
	writeln(Format('BPE Merges learned: %d', [FBPEProcessor.Merges.Count]));
	AddToLog('');
end;

procedure TPascalGPTVocabulary.ShowDetailedStats;
var
	MostFrequent: TArray<TPair<string, Integer>>;
	RareTokens: TArray<string>;
	i: Integer;
begin

	if not HasUsefulTokenFrequencies then
	begin
		writeln('Token frequency stats: not available (FFrequencies not populated for BPE tokens).');
		Exit;
	end;

	ShowStatistics;
	writeln;

	MostFrequent := GetMostFrequentTokens(5);
	writeln('=== Top 5 Most Frequent Tokens (BPE) ===');

	for i := 0 to Length(MostFrequent) - 1 do
		writeln(Format('%d. "%s" (frequency: %d, id: %d)', [i + 1, MostFrequent[i].Key, MostFrequent[i].Value,
			 GetTokenId(MostFrequent[i].Key)]));

	writeln;

	RareTokens := GetRareTokens(1);
	writeln(Format('=== Rare Tokens (frequency = 1) in BPE vocab: %d tokens ===', [Length(RareTokens)]));
	for i := 0 to Min(4, Length(RareTokens) - 1) do
		writeln(Format('%d. "%s" (id: %d)', [i + 1, RareTokens[i], GetTokenId(RareTokens[i])]));

	if Length(RareTokens) > 5 then
		writeln(Format('... and %d more rare tokens', [Length(RareTokens) - 5]));

	writeln('=====================================');
end;

function TPascalGPTVocabulary.GetMostFrequentTokens(Count: Integer): TArray<TPair<string, Integer>>;
var
	FreqList: TList<TPair<string, Integer>>;
	Pair: TPair<string, Integer>;
begin
	FreqList := TList < TPair < string, Integer >>.Create;
	try
		for Pair in FFrequencies do
			FreqList.Add(Pair);

		FreqList.Sort(TComparer < TPair < string, Integer >>.Construct(
			function(const A, B: TPair<string, Integer>): Integer
			begin
				Result := B.Value - A.Value;
			end));

		SetLength(Result, Min(Count, FreqList.Count));
		for var i := 0 to Length(Result) - 1 do
			Result[i] := FreqList[i];

	finally
		FreqList.Free;
	end;
end;

function TPascalGPTVocabulary.GetRareTokens(MaxFrequency: Integer): TArray<string>;
var
	RareList: TList<string>;
	Pair: TPair<string, Integer>;
begin
	RareList := TList<string>.Create;
	try
		for Pair in FFrequencies do
		begin
			if Pair.Value <= MaxFrequency then
				RareList.Add(Pair.Key);
		end;

		RareList.Sort;
		Result := RareList.ToArray;
	finally
		RareList.Free;
	end;
end;

{ ===============================================================================
	Validation Methods - WARNING: Hardcode detected
	=============================================================================== }

function TPascalGPTVocabulary.ValidateVocabulary(ATestString: String): Boolean;
var
	TestTokens: TArray<Integer>;
	TestString: string;
begin
	Result := true;

	if Size <= Ord(TSpecialToken.stBOS) + 1 then
	begin
		AddToLog('Validation failed: Vocabulary too small (only special tokens or less).');
		Result := false;
	end;

	if FTokenToId.Count <> FIdToToken.Count then
	begin
		AddToLog('Validation failed: Token mappings inconsistent (TokenToId count differs from IdToToken count).');
		Result := false;
	end;

	if not TestRoundTrip(TestString) then
	begin
		AddToLog('Validation failed: Round-trip test failed.');
		Result := false;
	end;

	if Result then
		AddToLog('Vocabulary validation passed.');
end;

function TPascalGPTVocabulary.TestRoundTrip(const TestText: string): Boolean;
var
	Tokens: TArray<Integer>;
	Reconstructed: string;
	OriginalProcessed: string;
begin
	try
		OriginalProcessed := PreprocessText(TestText);
		Tokens := Tokenize(TestText);
		Reconstructed := Detokenize(Tokens);

		Result := (Length(Tokens) > 0) and (Reconstructed <> '');

		AddToLog(Format('Round-trip test: "%s" -> %d tokens -> "%s"', [TestText, Length(Tokens), Reconstructed]));
	except
		on E: Exception do
		begin
			AddToLog('Round-trip test failed with exception: ' + E.Message);
			Result := false;
		end;
	end;
end;

{ ===============================================================================
	Export and Debugging Methods
	=============================================================================== }
procedure TPascalGPTVocabulary.ExportToTextFile(const FileName: string);
var
	Output: TStringList;
	Pair: TPair<string, Integer>;
	SortedTokens: TList<TPair<Integer, string>>;
	SortedPair: TPair<Integer, string>;
begin
	Output := TStringList.Create;
	SortedTokens := TList < TPair < Integer, string >>.Create;
	try
		Output.Add('# Vocabulary Export');
		Output.Add(Format('# Generated: %s', [DateTimeToStr(Now)]));
		Output.Add(Format('# Total tokens: %d', [Size]));
		Output.Add('# Format: TokenID<tab>Token<tab>Frequency');
		Output.Add('');

		for Pair in FTokenToId do
			SortedTokens.Add(TPair<Integer, string>.Create(Pair.Value, Pair.Key));

		SortedTokens.Sort(TComparer < TPair < Integer, string >>.Construct(
			function(const A, B: TPair<Integer, string>): Integer
			begin
				Result := A.Key - B.Key;
			end));

		for SortedPair in SortedTokens do
		begin
			Output.Add(Format('%d'#9'%s'#9'%d', [SortedPair.Key, SortedPair.Value, GetTokenFrequency(SortedPair.Value)]));
		end;

		Output.SaveToFile(FileName);
		AddToLog(Format('Vocabulary exported to: %s', [FileName]));
	finally
		Output.Free;
		SortedTokens.Free;
	end;
end;

procedure TPascalGPTVocabulary.SaveBPEModel(const FileName: string);
begin
	FBPEProcessor.SaveRules(FileName);
	AddToLog(Format('BPE model (rules and internal vocab) saved to: %s', [FileName]));
end;

procedure TPascalGPTVocabulary.LoadBPEModel(const FileName: string);
begin
	if not Assigned(FBPEProcessor) then
		FBPEProcessor := TBPEProcessor.Create(nil); // Initialize without frequencies if loading

	FBPEProcessor.LoadRules(FileName);
	RebuildDictionariesFromBPE;
	AddToLog(Format('BPE model loaded from: %s', [FileName]));
end;

procedure TPascalGPTVocabulary.RebuildDictionariesFromBPE;
begin
	FTokenToId.Clear;
	FIdToToken.Clear;

	for var ID := 0 to High(FBPEProcessor.IdToBytes) do
	begin
		var
		TokenBytes := FBPEProcessor.IdToBytes[ID];
		var
			TokenStr: string;

		if (Length(TokenBytes) = 1) and ((TokenBytes[0] < 32) or (TokenBytes[0] > 126)) then
		begin
			TokenStr := FBPEProcessor.EscapeBytesForDisplay(TokenBytes);
		end
		else
		begin
			try
				TokenStr := FBPEProcessor.BytesToString(TokenBytes);
				if TokenStr.IsEmpty then
				begin
					if TSpecialTokens.IsSpecialToken(ID) then
						TokenStr := TSpecialTokens.GetSpecialTokenName(ID)
					else
						TokenStr := FBPEProcessor.EscapeBytesForDisplay(TokenBytes);
				end;
			except
				TokenStr := FBPEProcessor.EscapeBytesForDisplay(TokenBytes);
			end;
		end;

		if not FTokenToId.ContainsKey(TokenStr) then
		begin
			FTokenToId.Add(TokenStr, ID);
			FIdToToken.Add(ID, TokenStr);
			FFrequencies.AddOrSetValue(TokenStr, 0);
			if Length(TokenStr) > FMaxTokenLength then
				FMaxTokenLength := Length(TokenStr);
		end;
	end;

	CalculateStatistics;
end;

{ ===============================================================================
	Private Methods
	=============================================================================== }

procedure TPascalGPTVocabulary.AddToken(const Token: string; Frequency: Integer);
var
	TokenId: Integer;
	CurrentFreq: Integer;
begin
	if Token = '' then
		Exit;

	if Length(Token) > FMaxTokenLength then
		FMaxTokenLength := Length(Token);

	if not FTokenToId.TryGetValue(Token, TokenId) then
	begin
		TokenId := FTokenToId.Count;
		FTokenToId.Add(Token, TokenId);
		FIdToToken.Add(TokenId, Token);
		FFrequencies.Add(Token, Frequency);
	end
	else
	begin
		if FFrequencies.TryGetValue(Token, CurrentFreq) then
			FFrequencies[Token] := CurrentFreq + Frequency
		else
			FFrequencies.Add(Token, Frequency);
	end;
end;

procedure TPascalGPTVocabulary.AddSpecialTokens;
begin
	FTokenToId.Add('<PAD>', Ord(TSpecialToken.stPAD));
	FTokenToId.Add('<UNK>', Ord(TSpecialToken.stUNK));
	FTokenToId.Add('<BOS>', Ord(TSpecialToken.stBOS));
	FTokenToId.Add('<EOS>', Ord(TSpecialToken.stEOS));

	FIdToToken.Add(Ord(TSpecialToken.stPAD), '<PAD>');
	FIdToToken.Add(Ord(TSpecialToken.stUNK), '<UNK>');
	FIdToToken.Add(Ord(TSpecialToken.stBOS), '<BOS>');
	FIdToToken.Add(Ord(TSpecialToken.stEOS), '<EOS>');

	FFrequencies.Add('<PAD>', 1);
	FFrequencies.Add('<UNK>', 1);
	FFrequencies.Add('<BOS>', 1);
	FFrequencies.Add('<EOS>', 1);
end;

procedure TPascalGPTVocabulary.CalculateStatistics;
begin
	AddToLog(Format
		 ('Vocabulary statistics calculated: %d tokens, %d unique frequencies (including special and BPE tokens).',
		 [Size, FFrequencies.Count]));
end;

function TPascalGPTVocabulary.GetSize: Integer;
begin
	Result := FTokenToId.Count;
end;

procedure TPascalGPTVocabulary.AddToLog(const AMessage: string; ADisplay: Boolean = false);
begin
	if ADisplay then
		writeln(AMessage);
	if Assigned(FLogger) then
		FLogger.Add(AMessage);
end;

function TPascalGPTVocabulary.SanitizeToken(const Token: string): string;
begin
	Result := Token.Trim;

	Result := StringReplace(Result, #13#10, '', [rfReplaceAll]);
	Result := StringReplace(Result, #9, '', [rfReplaceAll]);
	Result := StringReplace(Result, #0, '', [rfReplaceAll]);

	for var i := 0 to Length(Result) - 1 do
	begin
		var
		CharCode := Ord(Result[i + 1]);
		if (CharCode <= 31) and not((CharCode = 9) or (CharCode = 10) or (CharCode = 13)) then
			Result[i + 1] := ' ';
	end;

	Result := Result.Trim;
end;

end.
