{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	BPE Pure Byte Tokenizer PascalGPT

	# PascalGPT.BPETokenizer v0.11.1  API: 2025-11-11

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(rows, cols). Source:	https://github.com/mikerabat/mrmath/wiki
	===============================================================================

	NOTE: Byte-level BPE. Text is split with the GPT-2 pattern (GPT2_REGEX_PATTERN), so a leading space
	belongs to the word after it (' word'); the merges are learned from those same pre-tokens
	(TPascalGPTDataset.CountPreTokens), so ' word' can become one token. ExportHFTokenizer writes the
	tokens through the GPT-2 byte map ('Ġword').
	=============================================================================== }
unit PascalGPT.BPETokenizer;

interface

uses
	System.SysUtils,
	System.Classes,
	System.Generics.Defaults,
	System.Generics.Collections,
	System.StrUtils,
	System.Math,
	System.RegularExpressions,
	System.IOUtils,
	System.JSON,
	PascalGPT.Types,
	PascalGPT.Helpers,
	PascalGPT.Storage;
// PascalGPT.DatasetUtils;

type
	TBPEProcessor = class
	private
		FMerges: TList<TBPEMergeRule>;
		FMergeDict: TDictionary<TPairMerge, Integer>; // For fast lookup (pair -> merged_id)
		FMergeRank: TDictionary<TPairMerge, Integer>; // For merge priority (lower rank = higher priority)
		FEncodedPreTokenCache: TDictionary<string, TArray<Integer>>; // Cached encoded pretokens
		FIdToBytes: TArray<TBytes>; // ID -> byte sequence (for decoding)
		FWordFrequencies: TDictionary<string, Integer>; // Pre-token (string) -> frequency
		FNextTokenID: Integer;
		Logger: TStringList;
		FWordTokens: TDictionary<string, TArray<Integer>>; // Pre-token -> current token IDs
		// Pair (int,int) -> set of words containing it (string->byte)
		FPairToWords: TDictionary<TPairMerge, TDictionary<string, Byte>>;
		FFullLogLevel: Boolean;
		FPreTokenizeRegex: TRegEx; // Cached compiled regex for PreTokenize (avoids re-compilation per call)
		procedure InitializeVocabulary;
		procedure AddSpecialTokens;
		procedure AddToLog(const AText: string; Display: Boolean = false);
		function GetNewTokenID: Integer;
		function GetVocabularyCount: Integer;
		function CountPairs(const Tokens: TArray<Integer>): TDictionary<TPairMerge, Integer>;
		procedure CountPairsInto(const Tokens: TArray<Integer>; Pairs: TDictionary<TPairMerge, Integer>);
		procedure ApplyMergeToWordCopyAndCountPairs(const ATokens: TArray<Integer>; const PairToMerge: TPairMerge;
			 const NewTokenId: Integer; out NewTokens: TArray<Integer>; NewPairs: TDictionary<TPairMerge, Integer>);
		function GetMaxFrequencyPair(const APairCounts: TDictionary<TPairMerge, Int64>): TPairMerge;
		// procedure ApplyMergeToWord(const Word: string; const Pair: TPairMerge; MergedId: Integer);
		procedure UpdatePairIndexAfterMerge(const OldPair: TPairMerge; NewId: Integer; const Word: string;
			 PairCounts: TDictionary<TPairMerge, Int64>; const OldTokens: TArray<Integer>);
		function PreTokenize(const Text: string): TArray<string>; // Regex split
		function StringToBytes(const S: string): TBytes; // UTF-8
		function EncodePreToken(const PreToken: string): TArray<Integer>;
		function ApplyMergesByRank(const BaseIds: TArray<Integer>): TArray<Integer>;
	public
		constructor Create(AWordFrequencies: TDictionary<string, Integer>);
		destructor Destroy; override;
		function BytesToString(const B: TBytes): string; // UTF-8 to string
		function EscapeBytesForDisplay(const B: TBytes; LegacyBackslash: Boolean = False): string; // For logging/saving
		procedure BuildMergeRules(const AVocabSize, AMinFrequency: Integer);
		function ApplyMergeToWordCopy(const ATokens: TArray<Integer>; const PairToMerge: TPairMerge;
			 const NewTokenId: Integer): TArray<Integer>;
		function Encode(const Text: string): TArray<Integer>; // Returns IDs
		function Decode(const AIds: TArray<Integer>): string;
		procedure SaveRules(const FileName: string);
		procedure LoadRules(const FileName: string);
		procedure LoadMergesFromDB;
		// Phase 3: Hugging Face tokenizer files (tokenizer.json for PreTrainedTokenizerFast, plus GPT-2
		// style vocab.json/merges.txt, tokenizer_config.json, special_tokens_map.json) written from the
		// in-memory byte vocabulary and merge ranks. Returns the number of ids whose bytes duplicate an
		// earlier id (HF cannot represent those; should be 0).
		function ExportHFTokenizer(const OutputDir: string; ModelMaxLength: Integer): Integer;
		//
		property FullLog: Boolean read FFullLogLevel;
		property IdToBytes: TArray<TBytes> read FIdToBytes write FIdToBytes;
		property CurrentVocabSize: Integer read GetVocabularyCount;
		property BuildLog: TStringList read Logger;
		property Merges: TList<TBPEMergeRule> read FMerges;
		property WordFrequency: TDictionary<string, Integer> read FWordFrequencies write FWordFrequencies;
		procedure DebugHashDistribution;
	end;

const
	GPT2_REGEX_PATTERN = '''s|''t|''re|''ve|''m|''ll|''d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+';
	ENCODE_PRETOKEN_CACHE_MAX = 50000; // Max cached pretokens before clearing

implementation

{ TBPEProcessor }

constructor TBPEProcessor.Create(AWordFrequencies: TDictionary<string, Integer>);
begin
	FMerges := TList<TBPEMergeRule>.Create;
	FMergeDict := TDictionary<TPairMerge, Integer>.Create(TPairMergeComparer.Default);
	FMergeRank := TDictionary<TPairMerge, Integer>.Create(TPairMergeComparer.Default);
	FEncodedPreTokenCache := TDictionary<string, TArray<Integer>>.Create;
	FWordFrequencies := AWordFrequencies;
	Logger := TStringList.Create;
	FWordTokens := TDictionary < string, TArray < Integer >>.Create;
	FPairToWords := TDictionary < TPairMerge, TDictionary<string, Byte> >.Create(TPairMergeComparer.Default);
	FNextTokenID := 0;
	SetLength(FIdToBytes, 0);
	FPreTokenizeRegex := TRegEx.Create(GPT2_REGEX_PATTERN, [roCompiled, roSingleLine]);
	AddToLog('BPE Processor initialized (byte-level with integer pairs).');
end;

destructor TBPEProcessor.Destroy;
var
	WordSet: TDictionary<string, Byte>;
begin
	FMerges.Free;
	FMergeDict.Free;
	FMergeRank.Free;
	FEncodedPreTokenCache.Free;
	Logger.Free;
	FWordTokens.Free;
	for WordSet in FPairToWords.Values do
		WordSet.Free;
	FPairToWords.Free;
	inherited;
end;

procedure TBPEProcessor.InitializeVocabulary;
var
	I: Integer;
begin
	// Fixed base: 256 bytes
	SetLength(FIdToBytes, 256);
	for I := 0 to 255 do
		FIdToBytes[I] := [I];
	FNextTokenID := 256;
	AddSpecialTokens; // Adds after base, updates FNextTokenID
end;

procedure TBPEProcessor.AddSpecialTokens;
var
	SpecialId: Integer;
	TokenName: string;
begin
	for var ST := Low(TSpecialToken) to High(TSpecialToken) do
	begin
		TokenName := TSpecialTokens.TokenNames[ST];
		SpecialId := GetNewTokenID;
		// Specials have no bytes (or placeholder); adjust if needed
		SetLength(FIdToBytes, SpecialId + 1);
		FIdToBytes[SpecialId] := StringToBytes(TokenName); // Or empty TBytes
	end;
end;

procedure TBPEProcessor.AddToLog(const AText: string; Display: Boolean = false);
begin
	if Display then
		Writeln(AText);
	if Assigned(Logger) then
		Logger.Add(AText);
end;

function TBPEProcessor.GetNewTokenID: Integer;
begin
	Result := FNextTokenID;
	Inc(FNextTokenID);
end;

function TBPEProcessor.GetVocabularyCount: Integer;
begin
	Result := Length(FIdToBytes);
end;

function TBPEProcessor.PreTokenize(const Text: string): TArray<string>;
var
	Matches: TMatchCollection;
	I: Integer;
begin
	Matches := FPreTokenizeRegex.Matches(Text);
	SetLength(Result, Matches.Count);
	for I := 0 to Matches.Count - 1 do
		Result[I] := Matches[I].Value;
end;

function TBPEProcessor.StringToBytes(const S: string): TBytes;
begin
	Result := TEncoding.UTF8.GetBytes(S);
end;

function TBPEProcessor.BytesToString(const B: TBytes): string;
var
	Encoding: TEncoding;
begin
	if Length(B) = 0 then
		Exit('');
	Encoding := TEncoding.UTF8;
	Result := Encoding.GetString(B, 0, Length(B));
end;

// Token text as stored in the tokens/merges tables: printable ASCII as is, every other byte as \xNN.
// S21: the backslash itself is written as \x5C too, so a token holding the text '\x41' no longer reads
// back as 'A'. LegacyBackslash = True gives the old form (raw '\'), still found in databases written
// before the fix; LoadMergesFromDB accepts both.
function TBPEProcessor.EscapeBytesForDisplay(const B: TBytes; LegacyBackslash: Boolean = False): string;
var
	I: Integer;
begin
	Result := '';
	for I := 0 to High(B) do
	begin
		if (B[I] >= 32) and (B[I] <= 126) and ((B[I] <> Ord('\')) or LegacyBackslash) then
			Result := Result + Chr(B[I])
		else
			Result := Result + Format('\x%.2x', [B[I]]);
	end;
end;

function TBPEProcessor.ApplyMergeToWordCopy(const ATokens: TArray<Integer>; const PairToMerge: TPairMerge;
	 const NewTokenId: Integer): TArray<Integer>;
var
	NewTokens: TArray<Integer>;
	I, WriteIndex: Integer;
begin
	// linear pass; replace (First,Second) -> NewTokenId
	SetLength(NewTokens, Length(ATokens)); // upper bound
	I := 0;
	WriteIndex := 0;
	while I < Length(ATokens) do
	begin
		if (I < Length(ATokens) - 1) and (ATokens[I] = PairToMerge.First) and (ATokens[I + 1] = PairToMerge.Second) then
		begin
			NewTokens[WriteIndex] := NewTokenId;
			Inc(WriteIndex);
			Inc(I, 2);
		end
		else
		begin
			NewTokens[WriteIndex] := ATokens[I];
			Inc(WriteIndex);
			Inc(I);
		end;
	end;
	SetLength(NewTokens, WriteIndex);
	Result := NewTokens;
end;

procedure TBPEProcessor.ApplyMergeToWordCopyAndCountPairs(const ATokens: TArray<Integer>; const PairToMerge: TPairMerge;
	 const NewTokenId: Integer; out NewTokens: TArray<Integer>; NewPairs: TDictionary<TPairMerge, Integer>);
var
	I, WriteIndex: Integer;
	PrevToken, CurToken: Integer;
	HasPrev: Boolean;
	Pair: TPairMerge;
	Count: Integer;
begin
	NewPairs.Clear;
	SetLength(NewTokens, Length(ATokens)); // upper bound
	I := 0;
	WriteIndex := 0;
	HasPrev := False;
	while I < Length(ATokens) do
	begin
		if (I < Length(ATokens) - 1) and (ATokens[I] = PairToMerge.First) and (ATokens[I + 1] = PairToMerge.Second) then
		begin
			CurToken := NewTokenId;
			Inc(I, 2);
		end
		else
		begin
			CurToken := ATokens[I];
			Inc(I);
		end;

		NewTokens[WriteIndex] := CurToken;
		Inc(WriteIndex);

		if HasPrev then
		begin
			Pair.First := PrevToken;
			Pair.Second := CurToken;
			if NewPairs.TryGetValue(Pair, Count) then
				NewPairs[Pair] := Count + 1
			else
				NewPairs.Add(Pair, 1);
		end;

		PrevToken := CurToken;
		HasPrev := True;
	end;
	SetLength(NewTokens, WriteIndex);
end;

procedure TBPEProcessor.BuildMergeRules(const AVocabSize, AMinFrequency: Integer);
var
	PairCounts: TDictionary<TPairMerge, Int64>;
	MaxPair: TPairMerge;
	MergeRule: TBPEMergeRule;
	NewId: Integer;
	WordsWithPair: TDictionary<string, Byte>;
	Word: string;

	// --- atomic step temps ---
	NewWordTokens: TDictionary<string, TArray<Integer>>;
	PairsToDecrement: TDictionary<TPairMerge, Int64>;
	PairsToIncrement: TDictionary<TPairMerge, Int64>;
	WordsToRemoveFromPair: TDictionary<TPairMerge, TList<string>>;
	WordsToAddToPair: TDictionary<TPairMerge, TList<string>>;
	OldPairsTmp: TDictionary<TPairMerge, Integer>;
	NewPairsTmp: TDictionary<TPairMerge, Integer>;

	TempWordSet: TDictionary<string, Byte>;
begin
	if AVocabSize <= 256 then
		raise EArgumentException.Create('Vocab size must be > 256 for merges.');

	// Clear state for safe re-invocation
	FMerges.Clear;
	FMergeDict.Clear;
	FMergeRank.Clear;
	FEncodedPreTokenCache.Clear;

	AddToLog(Format('*** Byte-level BPE training started. Target size: %d', [AVocabSize]), True);

	// Create database BEFORE InitializeVocabulary
	TPascalGPTStorage.TryCreateTokensCache;

	InitializeVocabulary;

	PairCounts := TDictionary<TPairMerge, Int64>.Create(TPairMergeComparer.Default);
	try
		AddToLog('=== PHASE A: Initialize Tokenization ===', True);

		// Save the 256 base byte tokens + special tokens to DB
		for var I := 0 to High(FIdToBytes) do
		begin
			var
			TokenStr := EscapeBytesForDisplay(FIdToBytes[I]); // always use escaped representation
			TPascalGPTStorage.SaveToken(TokenStr, I);
		end;

		for Word in FWordFrequencies.Keys do
		begin
			if FWordFrequencies[Word] < AMinFrequency then
				Continue;

			var
			Bytes := StringToBytes(Word);
			var
				Tokens: TArray<Integer>;
			SetLength(Tokens, Length(Bytes));
			for var J := 0 to High(Bytes) do
				Tokens[J] := Bytes[J];

			// Be defensive if this function can be called twice
			// would be faster, mas unsafe, without If
			if FWordTokens.ContainsKey(Word) then
				FWordTokens[Word] := Tokens
			else
				FWordTokens.Add(Word, Tokens);
		end;

		AddToLog('=== PHASE B: Calculate Initial Pair Counts ===', True);
		var
		LocalPairs := TDictionary<TPairMerge, Integer>.Create(TPairMergeComparer.Default);
		try
			for var WT in FWordTokens do
			begin
				Word := WT.Key;
				var
				Tokens := WT.Value;

				var
					Freq: Integer;
				if not FWordFrequencies.TryGetValue(Word, Freq) then
					Continue;

				CountPairsInto(Tokens, LocalPairs);
				for var LP in LocalPairs do
				begin
					var
					Pair := LP.Key;
					var
					IncCount := Int64(LP.Value) * Freq;

					var
						Total: Int64;
					if PairCounts.TryGetValue(Pair, Total) then
						PairCounts[Pair] := Total + IncCount
					else
						PairCounts.Add(Pair, IncCount);

					var
						WordSet: TDictionary<string, Byte>;
					if not FPairToWords.TryGetValue(Pair, WordSet) then
					begin
						WordSet := TDictionary<string, Byte>.Create;
						FPairToWords.Add(Pair, WordSet);
					end;
					WordSet.AddOrSetValue(Word, 0);
				end;
			end;
		finally
			LocalPairs.Free;
		end;

		DebugHashDistribution;

		AddToLog('=== PHASE C: Incremental Merge Loop ===', True);
		NewWordTokens := TDictionary < string, TArray < Integer >>.Create;
		PairsToDecrement := TDictionary<TPairMerge, Int64>.Create(TPairMergeComparer.Default);
		PairsToIncrement := TDictionary<TPairMerge, Int64>.Create(TPairMergeComparer.Default);
		WordsToRemoveFromPair := TDictionary < TPairMerge, TList < string >>.Create(TPairMergeComparer.Default);
		WordsToAddToPair := TDictionary < TPairMerge, TList < string >>.Create(TPairMergeComparer.Default);
		OldPairsTmp := TDictionary<TPairMerge, Integer>.Create(TPairMergeComparer.Default);
		NewPairsTmp := TDictionary<TPairMerge, Integer>.Create(TPairMergeComparer.Default);
		try
			var
			MergeStep := 0;
			while Length(FIdToBytes) < AVocabSize do
			begin
				NewWordTokens.Clear;
				PairsToDecrement.Clear;
				PairsToIncrement.Clear;
				WordsToRemoveFromPair.Clear;
				WordsToAddToPair.Clear;

				Inc(MergeStep);
				if MergeStep mod 1000 = 0 then
				begin
					if Assigned(TPascalGPTStorage.ConnTokens) then
						TPascalGPTStorage.ConnTokens.Commit;
					if FFullLogLevel then
						AddToLog(Format('Step %d  |  Distinct pairs: %d  |  Vocab size: %d', [MergeStep, PairCounts.Count,
							 Length(FIdToBytes)]), True);
				end;

				MaxPair := GetMaxFrequencyPair(PairCounts);
				if MaxPair.First = -1 then
					Break;
				if (not PairCounts.ContainsKey(MaxPair)) or (PairCounts[MaxPair] <= 0) then
					Break;

				// prevent duplicate insertion into merge dict
				if FMergeDict.ContainsKey(MaxPair) then
				begin
					// Already merged somehow; clean up and move on
					PairCounts.Remove(MaxPair);
					if FPairToWords.TryGetValue(MaxPair, TempWordSet) then
					begin
						TempWordSet.Free;
						FPairToWords.Remove(MaxPair);
					end;
					Continue;
				end;

				NewId := GetNewTokenID;
				var
				NewBytes := ConcatBytes(FIdToBytes[MaxPair.First], FIdToBytes[MaxPair.Second]);
				SetLength(FIdToBytes, NewId + 1);
				FIdToBytes[NewId] := NewBytes;

				// Save new token FIRST (before merge rule)
				TPascalGPTStorage.SaveToken(EscapeBytesForDisplay(NewBytes), NewId);

				// Save to database immediately
				var
				TokenAStr := EscapeBytesForDisplay(FIdToBytes[MaxPair.First]);
				var
				TokenBStr := EscapeBytesForDisplay(FIdToBytes[MaxPair.Second]);
				TPascalGPTStorage.SaveMerge(TokenAStr, TokenBStr, FMerges.Count);

				MergeRule.Pair := MaxPair;
				MergeRule.MergedId := NewId;
				FMerges.Add(MergeRule);
				FMergeDict.Add(MaxPair, NewId);
				// Store rank for fast lookup during encoding
				if not FMergeRank.ContainsKey(MaxPair) then
					FMergeRank.Add(MaxPair, FMerges.Count - 1);

				// ================== ATOMIC MERGE ==================

				WordsWithPair := nil; // make sure it's nil if not found
				if FPairToWords.TryGetValue(MaxPair, WordsWithPair) then
				begin
					if (WordsWithPair.Count > 0) and (NewWordTokens.Capacity < WordsWithPair.Count) then
						NewWordTokens.Capacity := WordsWithPair.Count;

					for Word in WordsWithPair.Keys do
					begin
						var
						Freq := FWordFrequencies[Word];
						var
						OldTokens := FWordTokens[Word];

						// Compute new tokens + pair counts for the word (single pass)
						var
						NewTokensForWord: TArray<Integer>;
						ApplyMergeToWordCopyAndCountPairs(OldTokens, MaxPair, NewId, NewTokensForWord, NewPairsTmp);
						// Use AddOrSetValue to prevent duplicate-key exception
						NewWordTokens.AddOrSetValue(Word, NewTokensForWord);

						// Decrements from OLD tokens
						CountPairsInto(OldTokens, OldPairsTmp);
						for var LP in OldPairsTmp do
						begin
							var
							Pair := LP.Key;
							var
							DecCount := Int64(LP.Value) * Freq;

							var
								Cur: Int64;
							if PairsToDecrement.TryGetValue(Pair, Cur) then
								PairsToDecrement[Pair] := Cur + DecCount
							else
								PairsToDecrement.Add(Pair, DecCount);

							var
								Lrm: TList<string>;
							if not WordsToRemoveFromPair.TryGetValue(Pair, Lrm) then
							begin
								Lrm := TList<string>.Create;
								WordsToRemoveFromPair.Add(Pair, Lrm);
							end;
							Lrm.Add(Word);
						end;

						// Increments from NEW tokens
						for var LP in NewPairsTmp do
						begin
							var
							Pair := LP.Key;
							var
							IncCount := Int64(LP.Value) * Freq;

							var
								Cur: Int64;
							if PairsToIncrement.TryGetValue(Pair, Cur) then
								PairsToIncrement[Pair] := Cur + IncCount
							else
								PairsToIncrement.Add(Pair, IncCount);

							var
								Lad: TList<string>;
							if not WordsToAddToPair.TryGetValue(Pair, Lad) then
							begin
								Lad := TList<string>.Create;
								WordsToAddToPair.Add(Pair, Lad);
							end;
							Lad.Add(Word);
						end;
					end;
				end;

				// --- Apply all updates ---

				// Update word tokenizations
				for var NW in NewWordTokens do
					FWordTokens[NW.Key] := NW.Value;

				// Update global pair counts
				for var PD in PairsToDecrement do
				begin
					var
					Pair := PD.Key;
					var
					DecVal := PD.Value;
					var
						Total: Int64;
					if PairCounts.TryGetValue(Pair, Total) then
					begin
						Total := Total - DecVal;
						if Total <= 0 then
							PairCounts.Remove(Pair)
						else
							PairCounts[Pair] := Total;
					end;
				end;

				for var PI in PairsToIncrement do
				begin
					var
					Pair := PI.Key;
					var
					IncVal := PI.Value;
					var
						Total: Int64;
					if PairCounts.TryGetValue(Pair, Total) then
						PairCounts[Pair] := Total + IncVal
					else
						PairCounts.Add(Pair, IncVal);
				end;

				// Update FPairToWords (removals) - hash-set based
				for var WR in WordsToRemoveFromPair do
				begin
					var
					Pair := WR.Key;
					var
					RemoveList := WR.Value;

					var
						WordSet: TDictionary<string, Byte>;
					if FPairToWords.TryGetValue(Pair, WordSet) then
					begin
						// Remove each word in O(1) amortized (no linear scan)
						for var theWord in RemoveList do
							WordSet.Remove(theWord);

						if WordSet.Count = 0 then
						begin
							WordSet.Free;
							FPairToWords.Remove(Pair);
						end;
					end;

					RemoveList.Free; // free temp per-pair list
				end;

				// Update FPairToWords (additions)
				for var WA in WordsToAddToPair do
				begin
					var
					Pair := WA.Key;
					var
					AddList := WA.Value;
					if not FPairToWords.TryGetValue(Pair, TempWordSet) then
					begin
						TempWordSet := TDictionary<string, Byte>.Create;
						FPairToWords.Add(Pair, TempWordSet);
					end;
					for Word in AddList do
						TempWordSet.AddOrSetValue(Word, 0);
					AddList.Free; // free temp per-pair list
				end;

				// Post-merge cleanup for the merged pair itself:
				// 1) Remove MaxPair from PairCounts so it cannot be selected again.
				PairCounts.Remove(MaxPair);
				// 2) Remove its word index list (avoid re-use and potential dups later)
				if FPairToWords.TryGetValue(MaxPair, TempWordSet) then
				begin
					TempWordSet.Free;
					FPairToWords.Remove(MaxPair);
				end;

				// If WordsWithPair was obtained, clear it (owned by FPairToWords; do NOT free here)
				if Assigned(WordsWithPair) then
					WordsWithPair := nil;

				// ================== END ATOMIC MERGE ==================
			end;
		finally
			NewWordTokens.Free;
			PairsToDecrement.Free;
			PairsToIncrement.Free;
			WordsToRemoveFromPair.Free;
			WordsToAddToPair.Free;
			OldPairsTmp.Free;
			NewPairsTmp.Free;
		end;

	finally
		PairCounts.Free;
	end;

	AddToLog(Format('*** BPE training finished. Final vocab size: %d. Merges: %d FIdToBytes: %d',
		 [CurrentVocabSize, FMerges.Count, Length(FIdToBytes)]), True);
end;

procedure TBPEProcessor.CountPairsInto(const Tokens: TArray<Integer>; Pairs: TDictionary<TPairMerge, Integer>);
var
	Pair: TPairMerge;
	I, C: Integer;
begin
	Pairs.Clear;
	if Length(Tokens) < 2 then
		Exit;

	for I := 0 to Length(Tokens) - 2 do
	begin
		// Skip pairs that include a special token (PAD, UNK, BOS, EOS)
		if TSpecialTokens.IsSpecialToken(Tokens[I]) or TSpecialTokens.IsSpecialToken(Tokens[I + 1]) then
			Continue;

		Pair.First := Tokens[I];
		Pair.Second := Tokens[I + 1];
		if Pairs.TryGetValue(Pair, C) then
			Pairs[Pair] := C + 1
		else
			Pairs.Add(Pair, 1);
	end;
end;

function TBPEProcessor.CountPairs(const Tokens: TArray<Integer>): TDictionary<TPairMerge, Integer>;
var
	Cap: Integer;
begin
	Cap := Length(Tokens) - 1;
	if Cap < 0 then
		Cap := 0;
	Result := TDictionary<TPairMerge, Integer>.Create(Cap, TPairMergeComparer.Default);
	CountPairsInto(Tokens, Result);
end;

function TBPEProcessor.GetMaxFrequencyPair(const APairCounts: TDictionary<TPairMerge, Int64>): TPairMerge;
var
	MaxCount: Int64;
	CurrentPair: TPairMerge;
begin
	MaxCount := -1;
	Result.First := -1;
	Result.Second := -1;
	for CurrentPair in APairCounts.Keys do
	begin
		if APairCounts[CurrentPair] > MaxCount then
		begin
			MaxCount := APairCounts[CurrentPair];
			Result := CurrentPair;
		end;
	end;
end;

procedure TBPEProcessor.UpdatePairIndexAfterMerge(const OldPair: TPairMerge; NewId: Integer; const Word: string;
	 PairCounts: TDictionary<TPairMerge, Int64>; const OldTokens: TArray<Integer>);
var
	OldLocalPairs, NewLocalPairs: TDictionary<TPairMerge, Integer>;
	TempWordSet: TDictionary<string, Byte>;
	Freq: Integer;
begin
	// OldPair and NewId are kept in the signature for compatibility with older code paths.
	if not FWordFrequencies.TryGetValue(Word, Freq) then
		Exit;

	OldLocalPairs := TDictionary<TPairMerge, Integer>.Create(TPairMergeComparer.Default);
	NewLocalPairs := TDictionary<TPairMerge, Integer>.Create(TPairMergeComparer.Default);
	try
		CountPairsInto(OldTokens, OldLocalPairs);
		CountPairsInto(FWordTokens[Word], NewLocalPairs);

		// Subtract old pairs from global counts
		for var LP in OldLocalPairs do
		begin
			var
			Pair := LP.Key;
			var
			DecVal := Int64(LP.Value) * Freq;
			var
				Total: Int64;
			if PairCounts.TryGetValue(Pair, Total) then
			begin
				Total := Total - DecVal;
				if Total <= 0 then
					PairCounts.Remove(Pair)
				else
					PairCounts[Pair] := Total;
			end;

			// Update index: remove word if no longer present
			if FPairToWords.TryGetValue(Pair, TempWordSet) then
			begin
				TempWordSet.Remove(Word);
				if TempWordSet.Count = 0 then
				begin
					TempWordSet.Free;
					FPairToWords.Remove(Pair);
				end;
			end;
		end;

		// Add new pairs to global counts
		for var LP in NewLocalPairs do
		begin
			var
			Pair := LP.Key;
			var
			IncVal := Int64(LP.Value) * Freq;
			var
				Total: Int64;
			if PairCounts.TryGetValue(Pair, Total) then
				PairCounts[Pair] := Total + IncVal
			else
				PairCounts.Add(Pair, IncVal);

			// Update index
			if not FPairToWords.TryGetValue(Pair, TempWordSet) then
			begin
				TempWordSet := TDictionary<string, Byte>.Create;
				FPairToWords.Add(Pair, TempWordSet);
			end;
			TempWordSet.AddOrSetValue(Word, 0);
		end;
	finally
		OldLocalPairs.Free;
		NewLocalPairs.Free;
	end;
end;

function TBPEProcessor.ApplyMergesByRank(const BaseIds: TArray<Integer>): TArray<Integer>;
var
	CurIds, NextIds: TArray<Integer>;
	BestPair, Pair: TPairMerge;
	BestRank, Rank, BestMergedId: Integer;
	I, WriteIndex, N: Integer;
	Changed: Boolean;
begin
	CurIds := BaseIds;
	N := Length(CurIds);
	if N < 2 then
		Exit(CurIds);

	while True do
	begin
		// Pick the highest-priority merge pair (lowest rank) in this token sequence
		BestRank := MaxInt;
		BestMergedId := -1;
		BestPair.First := -1;
		BestPair.Second := -1;

		for I := 0 to N - 2 do
		begin
			Pair.First := CurIds[I];
			Pair.Second := CurIds[I + 1];
			if FMergeRank.TryGetValue(Pair, Rank) then
			begin
				if Rank < BestRank then
				begin
					BestRank := Rank;
					BestPair := Pair;
					if not FMergeDict.TryGetValue(BestPair, BestMergedId) then
						BestMergedId := -1;
					// Rank 0 is the best possible candidate, no need to search further
					if BestRank = 0 then
						Break;
				end;
			end;
		end;

		if (BestRank = MaxInt) or (BestMergedId < 0) then
			Break;

		// Apply the best merge across the sequence
		SetLength(NextIds, N); // upper bound
		WriteIndex := 0;
		I := 0;
		Changed := False;

		while I < N do
		begin
			if (I + 1 < N) and (CurIds[I] = BestPair.First) and (CurIds[I + 1] = BestPair.Second) then
			begin
				NextIds[WriteIndex] := BestMergedId;
				Inc(WriteIndex);
				Inc(I, 2);
				Changed := True;
			end
			else
			begin
				NextIds[WriteIndex] := CurIds[I];
				Inc(WriteIndex);
				Inc(I);
			end;
		end;

		if not Changed then
			Break;

		SetLength(NextIds, WriteIndex);
		CurIds := NextIds;
		N := Length(CurIds);
		if N < 2 then
			Break;
	end;

	Result := CurIds;
end;

function TBPEProcessor.EncodePreToken(const PreToken: string): TArray<Integer>;
var
	Bytes: TBytes;
	BaseIds: TArray<Integer>;
	J: Integer;
begin
	// Check cache first to avoid redundant work
	if FEncodedPreTokenCache.TryGetValue(PreToken, Result) then
		Exit;

	Bytes := StringToBytes(PreToken);
	SetLength(BaseIds, Length(Bytes));
	for J := 0 to High(Bytes) do
		BaseIds[J] := Bytes[J]; // Base byte IDs

	Result := ApplyMergesByRank(BaseIds);

	// Keep memory bounded for large corpora with many unique strings
	if FEncodedPreTokenCache.Count >= ENCODE_PRETOKEN_CACHE_MAX then
		FEncodedPreTokenCache.Clear;
	FEncodedPreTokenCache.AddOrSetValue(PreToken, Result);
end;

function TBPEProcessor.Encode(const Text: string): TArray<Integer>;
var
	PreTokens: TArray<string>;
	PreToken: string;
	Ids: TList<Integer>;
	EncodedPreToken: TArray<Integer>;
begin
	PreTokens := PreTokenize(Text);
	Ids := TList<Integer>.Create;
	try
		for PreToken in PreTokens do
		begin
			EncodedPreToken := EncodePreToken(PreToken);
			for var Id in EncodedPreToken do
				Ids.Add(Id);
		end;
		Result := Ids.ToArray;
	finally
		Ids.Free;
	end;
end;

function TBPEProcessor.Decode(const AIds: TArray<Integer>): string;
var
	TotalBytes: TBytes;
	Id: Integer;
	Offset: Integer;
begin
	SetLength(TotalBytes, 0);
	for Id in AIds do
	begin
		var
		TokenBytes := FIdToBytes[Id];
		Offset := Length(TotalBytes);
		SetLength(TotalBytes, Offset + Length(TokenBytes));
		if Length(TokenBytes) > 0 then
			Move(TokenBytes[0], TotalBytes[Offset], Length(TokenBytes));
	end;
	Result := BytesToString(TotalBytes);
end;

procedure TBPEProcessor.SaveRules(const FileName: string);
var
	SL: TStringList;
	Rule: TBPEMergeRule;
	I: Integer;
begin
	SL := TStringList.Create;
	try
		SL.Add('[MERGES]');
		for Rule in FMerges do
			SL.Add(Format('%d %d %d', [Rule.Pair.First, Rule.Pair.Second, Rule.MergedId]));

		SL.Add('[VOCAB]');
		for I := 0 to High(FIdToBytes) do
			SL.Add(Format('%d=%s', [I, EscapeBytesForDisplay(FIdToBytes[I])]));

		SL.SaveToFile(FileName);
		AddToLog(Format('BPE rules saved to: %s', [FileName]));
	finally
		SL.Free;
	end;
end;

function ParseEscapedBytes(const S: string): TBytes;
var
	I, Code: Integer;
	HexStr: string;
begin
	I := 1;
	SetLength(Result, 0);
	while I <= Length(S) do
	begin
		if (S[I] = '\') and (I + 2 < Length(S)) and (S[I + 1] = 'x') then
		begin
			HexStr := Copy(S, I + 2, 2);
			if TryStrToInt('$' + HexStr, Code) then
			begin
				SetLength(Result, Length(Result) + 1);
				Result[High(Result)] := Code;
				Inc(I, 4); // Pula \xHH
			end
			else
				Inc(I); // inválido, apenas avança
		end
		else
		begin
			// não deveria acontecer mas é seguro, caracter normal
			SetLength(Result, Length(Result) + 1);
			Result[High(Result)] := Ord(S[I]);
			Inc(I);
		end;
	end;
end;

procedure TBPEProcessor.LoadRules(const FileName: string);
var
	SL: TStringList;
	Line: string;
	Parts: TArray<string>;
	InMerges, InVocab: Boolean;
	Rule: TBPEMergeRule;
	Id: Integer;
	ByteStr: string;
begin
	SL := TStringList.Create;
	try
		SL.LoadFromFile(FileName);
		FMerges.Clear;
		FMergeDict.Clear;
		FMergeRank.Clear;
		FEncodedPreTokenCache.Clear;
		SetLength(FIdToBytes, 0);
		FNextTokenID := 0;
		InMerges := false;
		InVocab := false;

		for Line in SL do
		begin
			if Line = '[MERGES]' then
			begin
				InMerges := True;
				InVocab := false;
				Continue;
			end;
			if Line = '[VOCAB]' then
			begin
				InVocab := True;
				InMerges := false;
				Continue;
			end;

			if InMerges then
			begin
				Parts := Line.Split([' ']);
				if Length(Parts) = 3 then
				begin
					Rule.Pair := TPairMerge.Create(StrToInt(Parts[0]), StrToInt(Parts[1]));
					Rule.MergedId := StrToInt(Parts[2]);
					FMerges.Add(Rule);
					FMergeDict.Add(Rule.Pair, Rule.MergedId);
					if not FMergeRank.ContainsKey(Rule.Pair) then
						FMergeRank.Add(Rule.Pair, FMerges.Count - 1);
				end;
			end
			else if InVocab then
			begin
				// split on the first '=' only: the token text may contain '=' itself
				if (Line.IndexOf('=') > 0) and TryStrToInt(Line.Substring(0, Line.IndexOf('=')), Id) then
				begin
					ByteStr := Line.Substring(Line.IndexOf('=') + 1);
					// Parse escaped bytes back to TBytes (implement parser for \xHH)
					var
					Bytes := ParseEscapedBytes(ByteStr);
					// Placeholder: implement byte parsing from escaped string
					SetLength(FIdToBytes, Max(Length(FIdToBytes), Id + 1));
					FIdToBytes[Id] := Bytes;
					if Id >= FNextTokenID then
						FNextTokenID := Id + 1;
				end;
			end;
		end;
		AddToLog(Format('BPE rules loaded from: %s', [FileName]));
	finally
		SL.Free;
	end;
end;

procedure TBPEProcessor.LoadMergesFromDB;
var
	MergeLines: TStringList;
	Line: string;
	Parts: TArray<string>;
	TokenAStr, TokenBStr: string;
	TokenAId, TokenBId, NewId: Integer;
	Rule: TBPEMergeRule;
	TokenToId: TDictionary<string, Integer>;
	I: Integer;
begin
	// Clear existing merge data
	FMerges.Clear;
	FMergeDict.Clear;
	FMergeRank.Clear;
	FEncodedPreTokenCache.Clear;

	// Load from database
	MergeLines := TPascalGPTStorage.LoadMergesFromDB(FIdToBytes);
	try
		if MergeLines.Count = 0 then
		begin
			AddToLog('No merges found in database.');
			Exit;
		end;

		// Build token-to-id lookup from FIdToBytes
		TokenToId := TDictionary<string, Integer>.Create;
		try
			for I := 0 to High(FIdToBytes) do
				TokenToId.AddOrSetValue(EscapeBytesForDisplay(FIdToBytes[I]), I);
			// S21: databases written before the backslash fix store '\' raw; accept that spelling too
			for I := 0 to High(FIdToBytes) do
				TokenToId.TryAdd(EscapeBytesForDisplay(FIdToBytes[I], True), I);

			FNextTokenID := Length(FIdToBytes);

			// Process each merge line (format: token_a #9 token_b; tab is always escaped inside a token, while
			// '|', the old separator, is a printable byte that a merged token can contain)
			for Line in MergeLines do
			begin
				Parts := Line.Split([#9]);
				if Length(Parts) <> 2 then
					Continue;

				TokenAStr := Parts[0];
				TokenBStr := Parts[1];

				// Look up token IDs
				if not TokenToId.TryGetValue(TokenAStr, TokenAId) then
					Continue;
				if not TokenToId.TryGetValue(TokenBStr, TokenBId) then
					Continue;

				// The merged token bytes = concat of A and B
				var
				MergedBytes := ConcatBytes(FIdToBytes[TokenAId], FIdToBytes[TokenBId]);
				var
				MergedStr := EscapeBytesForDisplay(MergedBytes);

				// Look up or assign merged ID
				if not TokenToId.TryGetValue(MergedStr, NewId) then
					Continue; // Should exist if DB is consistent

				// Build the merge rule
				Rule.Pair := TPairMerge.Create(TokenAId, TokenBId);
				Rule.MergedId := NewId;
				FMerges.Add(Rule);
				FMergeDict.AddOrSetValue(Rule.Pair, NewId);
				if not FMergeRank.ContainsKey(Rule.Pair) then
					FMergeRank.Add(Rule.Pair, FMerges.Count - 1);
			end;

			AddToLog(Format('Loaded %d merge rules from database. Vocab size: %d', [FMerges.Count, Length(FIdToBytes)]));

		finally
			TokenToId.Free;
		end;
	finally
		MergeLines.Free;
	end;
end;

{ Test Hash Distribuition }
procedure TBPEProcessor.DebugHashDistribution;
var
	Pair: TPairMerge;
	Hash, Bucket: Integer;
	Collisions, Total: Integer;
	Seen: TDictionary<Integer, Integer>;
begin
	Writeln('--- Hash Distribution Diagnostic ---');
	Seen := TDictionary<Integer, Integer>.Create;
	try
		Collisions := 0;
		Total := 0;

		for Pair in FPairToWords.Keys do
		begin
			Hash := TPairMergeComparer.Default.GetHashCode(Pair);
			Bucket := Hash and $7FFFFFFF; // same mask used by TDictionary
			if Seen.ContainsKey(Bucket) then
			begin
				Inc(Collisions);
				Seen[Bucket] := Seen[Bucket] + 1;
			end
			else
				Seen.Add(Bucket, 1);

			Inc(Total);
		end;

		Writeln(Format('Total pairs: %d  |  Unique buckets: %d  |  Collisions: %d (%.2f%%)', [Total, Seen.Count, Collisions,
			 (Collisions / Total) * 100]));
	finally
		Seen.Free;
	end;
end;

{ Hugging Face export }

// GPT-2 bytes_to_unicode: printable Latin-1 bytes map to themselves, the rest to U+0100.. in order.
function GPT2ByteToUnicode: TArray<Char>;
var
	b, n: Integer;
begin
	SetLength(Result, 256);
	n := 0;
	for b := 0 to 255 do
		if ((b >= Ord('!')) and (b <= Ord('~'))) or ((b >= $A1) and (b <= $AC)) or ((b >= $AE) and (b <= $FF)) then
			Result[b] := Char(b)
		else
		begin
			Result[b] := Char(256 + n);
			Inc(n);
		end;
end;

function TBPEProcessor.ExportHFTokenizer(const OutputDir: string; ModelMaxLength: Integer): Integer;
const
	// Dolphin's PreTokenize regex (GPT2_REGEX_PATTERN, run by Delphi's PCRE without UCP: \s is ASCII
	// whitespace) written with explicit ASCII classes so Oniguruma matches the same way.
	WS = '\t\n\x0B\f\r ';
	HF_SPLIT_REGEX = '''s|''t|''re|''ve|''m|''ll|''d| ?\p{L}+| ?\p{N}+| ?[^' + WS + '\p{L}\p{N}]+|[' + WS +
		']+(?![^' + WS + '])|[' + WS + ']+';
var
	ByteMap: TArray<Char>;
	TokStr: TArray<string>;
	Seen: TDictionary<string, Integer>;
	Id, i: Integer;
	S: string;
	Vocab, VocabCopy, Model, Root, Obj, Norm, Pre, Dec, Cfg, Map: TJSONObject;
	MergesArr, Added, Normalizers, PreTokenizers: TJSONArray;
	MergeLines: TStringList;
	Utf8: TEncoding;
	ST: TSpecialToken;

	function Mapped(const B: TBytes): string;
	var
		k: Integer;
	begin
		SetLength(Result, Length(B));
		for k := 0 to High(B) do
			Result[k + 1] := ByteMap[B[k]];
	end;

	function ReplaceNormalizer(const Pattern: string; IsRegex: Boolean; const Content: string): TJSONObject;
	var
		P: TJSONObject;
	begin
		Result := TJSONObject.Create;
		Result.AddPair('type', 'Replace');
		P := TJSONObject.Create;
		if IsRegex then
			P.AddPair('Regex', Pattern)
		else
			P.AddPair('String', Pattern);
		Result.AddPair('pattern', P);
		Result.AddPair('content', Content);
	end;

	procedure Save(const Name: string; J: TJSONValue);
	begin
		TFile.WriteAllText(TPath.Combine(OutputDir, Name), J.ToJSON, Utf8);
	end;

begin
	Result := 0;
	ForceDirectories(OutputDir);
	ByteMap := GPT2ByteToUnicode;
	Utf8 := TUTF8Encoding.Create(False);
	Seen := TDictionary<string, Integer>.Create;
	Root := TJSONObject.Create;
	Cfg := TJSONObject.Create;
	Map := TJSONObject.Create;
	VocabCopy := TJSONObject.Create;
	MergeLines := TStringList.Create;
	try
		// token strings: specials by name, everything else by its bytes through the GPT-2 byte map
		SetLength(TokStr, Length(FIdToBytes));
		Vocab := TJSONObject.Create;
		for Id := 0 to High(FIdToBytes) do
		begin
			if TSpecialTokens.IsSpecialToken(Id) then
				S := TSpecialTokens.GetSpecialTokenName(Id)
			else
				S := Mapped(FIdToBytes[Id]);
			TokStr[Id] := S;
			if (S = '') or Seen.ContainsKey(S) then
			begin
				Inc(Result); // duplicate bytes (or empty): HF vocab keys must be unique
				Continue;
			end;
			Seen.Add(S, Id);
			Vocab.AddPair(S, TJSONNumber.Create(Id));
			VocabCopy.AddPair(S, TJSONNumber.Create(Id));
		end;

		MergesArr := TJSONArray.Create;
		MergeLines.Add('#version: 0.2');
		for i := 0 to FMerges.Count - 1 do // list order = merge rank
		begin
			S := TokStr[FMerges[i].Pair.First] + ' ' + TokStr[FMerges[i].Pair.Second];
			MergesArr.Add(S);
			MergeLines.Add(S);
		end;

		Model := TJSONObject.Create;
		Model.AddPair('type', 'BPE');
		Model.AddPair('dropout', TJSONNull.Create);
		Model.AddPair('unk_token', TJSONNull.Create); // byte-level: every byte has an id
		Model.AddPair('continuing_subword_prefix', TJSONNull.Create);
		Model.AddPair('end_of_word_suffix', TJSONNull.Create);
		Model.AddPair('fuse_unk', TJSONBool.Create(False));
		Model.AddPair('byte_fallback', TJSONBool.Create(False));
		Model.AddPair('ignore_merges', TJSONBool.Create(False));
		Model.AddPair('vocab', Vocab);
		Model.AddPair('merges', MergesArr);

		Added := TJSONArray.Create;
		for ST := Low(TSpecialToken) to High(TSpecialToken) do
		begin
			Obj := TJSONObject.Create;
			Obj.AddPair('id', TJSONNumber.Create(Ord(ST)));
			Obj.AddPair('content', TSpecialTokens.TokenNames[ST]);
			Obj.AddPair('single_word', TJSONBool.Create(False));
			Obj.AddPair('lstrip', TJSONBool.Create(False));
			Obj.AddPair('rstrip', TJSONBool.Create(False));
			Obj.AddPair('normalized', TJSONBool.Create(False));
			Obj.AddPair('special', TJSONBool.Create(True));
			Added.Add(Obj);
		end;

		// normalizer = PascalGPT.Vocabulary.PreprocessText: trim chars <= ' ', collapse runs of
		// space/tab/CR/LF to one space, lowercase A-Z only (not other letters)
		Normalizers := TJSONArray.Create;
		Normalizers.Add(ReplaceNormalizer('\A[\x00-\x20]+|[\x00-\x20]+\z', True, ''));
		Normalizers.Add(ReplaceNormalizer('[ \t\r\n]+', True, ' '));
		for i := Ord('A') to Ord('Z') do
			Normalizers.Add(ReplaceNormalizer(Char(i), False, Char(i + 32)));
		Norm := TJSONObject.Create;
		Norm.AddPair('type', 'Sequence');
		Norm.AddPair('normalizers', Normalizers);

		PreTokenizers := TJSONArray.Create;
		Obj := TJSONObject.Create;
		Obj.AddPair('type', 'Split');
		Obj.AddPair('pattern', TJSONObject.Create(TJSONPair.Create('Regex', HF_SPLIT_REGEX)));
		Obj.AddPair('behavior', 'Isolated');
		Obj.AddPair('invert', TJSONBool.Create(False));
		PreTokenizers.Add(Obj);
		Obj := TJSONObject.Create;
		Obj.AddPair('type', 'ByteLevel');
		Obj.AddPair('add_prefix_space', TJSONBool.Create(False));
		Obj.AddPair('trim_offsets', TJSONBool.Create(False));
		Obj.AddPair('use_regex', TJSONBool.Create(False));
		PreTokenizers.Add(Obj);
		Pre := TJSONObject.Create;
		Pre.AddPair('type', 'Sequence');
		Pre.AddPair('pretokenizers', PreTokenizers);

		Dec := TJSONObject.Create;
		Dec.AddPair('type', 'ByteLevel');
		Dec.AddPair('add_prefix_space', TJSONBool.Create(False));
		Dec.AddPair('trim_offsets', TJSONBool.Create(False));
		Dec.AddPair('use_regex', TJSONBool.Create(False));

		Root.AddPair('version', '1.0');
		Root.AddPair('truncation', TJSONNull.Create);
		Root.AddPair('padding', TJSONNull.Create);
		Root.AddPair('added_tokens', Added);
		Root.AddPair('normalizer', Norm);
		Root.AddPair('pre_tokenizer', Pre);
		Root.AddPair('post_processor', TJSONNull.Create); // training adds no BOS; EOS ends each sequence
		Root.AddPair('decoder', Dec);
		Root.AddPair('model', Model);
		Save('tokenizer.json', Root);

		Save('vocab.json', VocabCopy);
		MergeLines.WriteBOM := False;
		MergeLines.SaveToFile(TPath.Combine(OutputDir, 'merges.txt'), Utf8);

		Map.AddPair('pad_token', TSpecialTokens.TokenNames[stPAD]);
		Map.AddPair('unk_token', TSpecialTokens.TokenNames[stUNK]);
		Map.AddPair('bos_token', TSpecialTokens.TokenNames[stBOS]);
		Map.AddPair('eos_token', TSpecialTokens.TokenNames[stEOS]);
		Save('special_tokens_map.json', Map);

		Cfg.AddPair('tokenizer_class', 'PreTrainedTokenizerFast');
		Cfg.AddPair('model_max_length', TJSONNumber.Create(ModelMaxLength));
		Cfg.AddPair('pad_token', TSpecialTokens.TokenNames[stPAD]);
		Cfg.AddPair('unk_token', TSpecialTokens.TokenNames[stUNK]);
		Cfg.AddPair('bos_token', TSpecialTokens.TokenNames[stBOS]);
		Cfg.AddPair('eos_token', TSpecialTokens.TokenNames[stEOS]);
		Cfg.AddPair('add_bos_token', TJSONBool.Create(False));
		Cfg.AddPair('add_eos_token', TJSONBool.Create(False));
		Cfg.AddPair('clean_up_tokenization_spaces', TJSONBool.Create(False));
		// Dolphin never maps text to special ids: a literal "<EOS>" in the input is ordinary text
		Cfg.AddPair('split_special_tokens', TJSONBool.Create(True));
		Save('tokenizer_config.json', Cfg);
	finally
		Root.Free; // owns Model, Vocab, merges, normalizer, pre-tokenizer, decoder
		VocabCopy.Free;
		Cfg.Free;
		Map.Free;
		MergeLines.Free;
		Seen.Free;
		Utf8.Free;
	end;
end;

end.
