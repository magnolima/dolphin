{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	# PascalGPT.Generation v0.1.0  API: 2026-01-01

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(rows, cols). Source:	https://github.com/mikerabat/mrmath/wiki
	=============================================================================== }

unit PascalGPT.Generation;

interface

uses
	System.SysUtils,
	System.Math,
	System.Generics.Defaults,
	System.Generics.Collections,
	Matrix,
	PascalGPT.Model,
	PascalGPT.BPETokenizer;

type
	TGenerationConfig = record
		MaxTokens: Integer;            // Max tokens to generate
		Temperature: Double;           // 0 = greedy
		TopK: Integer;                 // 0 = disabled
		TopP: Double;                  // 0..1 (0 = disabled)
		StopTokens: TArray<Integer>;   // Stop when any of these tokens appear
		ContextWindow: Integer;        // 0 = use full prompt; otherwise keep last N tokens

		class function Default: TGenerationConfig; static;
	end;

	TPascalGPTGenerator = class
	private
		FModel: TPascalGPTModel;
		FTokenizer: TBPEProcessor;

		function IsStopToken(const Token: Integer; const Stop: TArray<Integer>): Boolean;
		procedure Softmax1D(const Logits: TArray<Double>; out Probs: TArray<Double>);
		function SampleToken(const Logits: TDoubleMatrix; const Config: TGenerationConfig): Integer;
	public
		constructor Create(const Model: TPascalGPTModel; const Tokenizer: TBPEProcessor);

		function Generate(const Prompt: string; const Config: TGenerationConfig): string;
		function GenerateStream(const Prompt: string; const Config: TGenerationConfig; const OnToken: TProc<string>): string;
	end;

implementation

class function TGenerationConfig.Default: TGenerationConfig;
begin
	Result.MaxTokens := 100;
	Result.Temperature := 0.8;
	Result.TopK := 50;
	Result.TopP := 0.9;
	Result.StopTokens := [];
	Result.ContextWindow := 0;
end;

constructor TPascalGPTGenerator.Create(const Model: TPascalGPTModel; const Tokenizer: TBPEProcessor);
begin
	inherited Create;
	FModel := Model;
	FTokenizer := Tokenizer;
end;

function TPascalGPTGenerator.IsStopToken(const Token: Integer; const Stop: TArray<Integer>): Boolean;
begin
	Result := False;
	for var i := 0 to High(Stop) do
		if Stop[i] = Token then
			Exit(True);
end;

procedure TPascalGPTGenerator.Softmax1D(const Logits: TArray<Double>; out Probs: TArray<Double>);
var
	MaxV, SumExp: Double;
	i: Integer;
begin
	SetLength(Probs, Length(Logits));
	if Length(Logits) = 0 then
		Exit;

	// Numerical stability: subtract max
	MaxV := Logits[0];
	for i := 1 to High(Logits) do
		if Logits[i] > MaxV then
			MaxV := Logits[i];

	SumExp := 0.0;
	for i := 0 to High(Logits) do
	begin
		Probs[i] := Exp(Logits[i] - MaxV);
		SumExp := SumExp + Probs[i];
	end;

	// Fallback if all underflowed
	if SumExp <= 0 then
	begin
		for i := 0 to High(Logits) do
			Probs[i] := 1.0 / Length(Logits);
		Exit;
	end;

	for i := 0 to High(Probs) do
		Probs[i] := Probs[i] / SumExp;
end;

function TPascalGPTGenerator.SampleToken(const Logits: TDoubleMatrix; const Config: TGenerationConfig): Integer;
var
	Vocab, i: Integer;
	L: TArray<Double>;
	Idx: TArray<Integer>;
	Probs: TArray<Double>;
	Cum, R: Double;

	function ArgMax(const A: TArray<Double>): Integer;
	var
		k: Integer;
		bestIdx: Integer;
		bestVal: Double;
	begin
		bestIdx := 0;
		bestVal := A[0];
		for k := 1 to High(A) do
			if A[k] > bestVal then
			begin
				bestVal := A[k];
				bestIdx := k;
			end;
		Result := bestIdx;
	end;

	procedure ApplyTopK(var A: TArray<Double>; K: Integer);
	var
		SortedVals: TArray<Double>;
		Threshold: Double;
	begin
		if (K <= 0) or (K >= Length(A)) then
			Exit;

		SortedVals := Copy(A);
		TArray.Sort<Double>(SortedVals, TComparer<Double>.Construct(
			function(const x, y: Double): Integer
			begin
				if x > y then Result := -1
				else if x < y then Result := 1
				else Result := 0;
			end));

		Threshold := SortedVals[K - 1];
		for var t := 0 to High(A) do
			if A[t] < Threshold then
				A[t] := -1E10;
	end;

	procedure ApplyTopP(var A: TArray<Double>; P: Double);
	var
		LocalProbs: TArray<Double>;
		Cumulative: Double;
		cut: Integer;
	begin
		if (P <= 0) or (P >= 1) then
			Exit;

		Softmax1D(A, LocalProbs);

		// Sort indices by probability desc
		SetLength(Idx, Length(A));
		for var t := 0 to High(Idx) do
			Idx[t] := t;

		TArray.Sort<Integer>(Idx, TComparer<Integer>.Construct(
			function(const a, b: Integer): Integer
			begin
				if LocalProbs[a] > LocalProbs[b] then Result := -1
				else if LocalProbs[a] < LocalProbs[b] then Result := 1
				else Result := 0;
			end));

		Cumulative := 0.0;
		cut := High(Idx);
		for var rank := 0 to High(Idx) do
		begin
			Cumulative := Cumulative + LocalProbs[Idx[rank]];
			if Cumulative >= P then
			begin
				cut := rank;
				Break;
			end;
		end;

		// Mask everything after nucleus
		for var rank := cut + 1 to High(Idx) do
			A[Idx[rank]] := -1E10;
	end;

begin
	Vocab := Logits.Width;
	if Vocab <= 0 then
		Exit(0);

	SetLength(L, Vocab);
	for i := 0 to Vocab - 1 do
		L[i] := Logits[i, 0];

	// Greedy if Temperature ~ 0
	if Config.Temperature <= 1e-6 then
		Exit(ArgMax(L));

	// Apply temperature
	for i := 0 to High(L) do
		L[i] := L[i] / Config.Temperature;

	// Top-K / Top-P
	ApplyTopK(L, Config.TopK);
	ApplyTopP(L, Config.TopP);

	// Softmax probabilities
	Softmax1D(L, Probs);

	// Sample
	R := Random;
	Cum := 0.0;
	for i := 0 to High(Probs) do
	begin
		Cum := Cum + Probs[i];
		if Cum >= R then
			Exit(i);
	end;

	Result := High(Probs);
end;

function TPascalGPTGenerator.Generate(const Prompt: string; const Config: TGenerationConfig): string;
begin
	Result := GenerateStream(Prompt, Config, nil);
end;

function TPascalGPTGenerator.GenerateStream(const Prompt: string; const Config: TGenerationConfig;
	const OnToken: TProc<string>): string;
var
	Tokens, InputTokens: TArray<Integer>;
	Output, Logits: TDoubleMatrix;
	NextToken: Integer;
	GeneratedText, Piece: string;
	Step: Integer;
begin
	// Encode prompt
	Tokens := FTokenizer.Encode(Prompt);
	GeneratedText := Prompt;

	for Step := 1 to Config.MaxTokens do
	begin
		// Truncate context window if requested
		if (Config.ContextWindow > 0) and (Length(Tokens) > Config.ContextWindow) then
			InputTokens := Copy(Tokens, Length(Tokens) - Config.ContextWindow, Config.ContextWindow)
		else
			InputTokens := Tokens;

		// Forward pass: logits are [Vocab x SeqLen]
		Output := FModel.ForwardWithTokens(InputTokens);
		try
			// Take last timestep as a [Vocab x 1] clone (safe and simple)
			Output.SetSubMatrix(0, Output.Height - 1, Output.Width, 1);
			Logits := Output.Clone;
			Output.UseFullMatrix;
		finally
			Output.Free;
		end;

		try
			NextToken := SampleToken(Logits, Config);
		finally
			Logits.Free;
		end;

		// Stop condition
		if IsStopToken(NextToken, Config.StopTokens) then
			Break;

		// Append token
		Tokens := Tokens + [NextToken];
		Piece := FTokenizer.Decode([NextToken]);
		GeneratedText := GeneratedText + Piece;

		if Assigned(OnToken) then
			OnToken(Piece);
	end;

	Result := GeneratedText;
end;

end.

