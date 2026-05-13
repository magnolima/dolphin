{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	
	Instruction Tuning Dataset management for PascalGPT

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)
 =============================================================================== }

unit PascalGPT.InstructionData;

interface

uses
	System.SysUtils,
	System.Classes,
  System.Generics.Collections,
	System.JSON,
	PascalGPT.Types,
	PascalGPT.Vocabulary;

type
	TInstructionExample = record
		Instruction: string;
		Input: string;
		Output: string;
	end;

	TInstructionDataset = class
	private
		FExamples: TArray<TInstructionExample>;
		FLogger: TStringList;
		procedure AddToLog(const AText: string);
	public
		constructor Create(ALogger: TStringList = nil);
		destructor Destroy; override;

		procedure LoadFromJSONLine(const FileName: string);
		procedure LoadFromJSONArray(const FileName: string);

		// Formats using an Alpaca-style template
		function FormatPrompt(const Example: TInstructionExample): string;
		
		// Tokenizes the example into an input sequence and a target sequence.
		// The target sequence will have IGNORE_INDEX for all tokens belonging to the prompt.
		procedure TokenizeExample(const Example: TInstructionExample; Vocab: TPascalGPTVocabulary; 
			MaxSeqLen: Integer; out Tokens, Targets: TArray<Integer>);

		property Examples: TArray<TInstructionExample> read FExamples;
	end;

implementation

constructor TInstructionDataset.Create(ALogger: TStringList);
begin
	inherited Create;
	FLogger := ALogger;
end;

destructor TInstructionDataset.Destroy;
begin
	inherited;
end;

procedure TInstructionDataset.AddToLog(const AText: string);
begin
	if Assigned(FLogger) then
		FLogger.Add(AText)
	else
		Writeln(AText);
end;

procedure TInstructionDataset.LoadFromJSONArray(const FileName: string);
var
	JSONStr: string;
	JSONArr: TJSONArray;
	JSONObj: TJSONObject;
	i: Integer;
	LList: TList<TInstructionExample>;
	LItem: TInstructionExample;
begin
	if not FileExists(FileName) then
		raise Exception.CreateFmt('Instruction dataset file not found: %s', [FileName]);

	AddToLog(Format('Loading JSON array dataset: %s', [FileName]));
	
	try
		var List: TStringList := TStringList.Create;
		try
			List.LoadFromFile(FileName, TEncoding.UTF8);
			JSONStr := List.Text;
		finally
			List.Free;
		end;

		JSONArr := TJSONObject.ParseJSONValue(JSONStr) as TJSONArray;
		if not Assigned(JSONArr) then
			raise Exception.Create('Failed to parse JSON array.');

		LList := TList<TInstructionExample>.Create;
		try
			for i := 0 to JSONArr.Count - 1 do
			begin
				JSONObj := JSONArr.Items[i] as TJSONObject;
				if Assigned(JSONObj) then
				begin
					LItem.Instruction := '';
					LItem.Input := '';
					LItem.Output := '';

					if JSONObj.TryGetValue<string>('instruction', LItem.Instruction) then
					begin
						JSONObj.TryGetValue<string>('input', LItem.Input);
						if JSONObj.TryGetValue<string>('output', LItem.Output) then
							LList.Add(LItem);
					end;
				end;
			end;
			FExamples := LList.ToArray;
			AddToLog(Format('Loaded %d instruction examples.', [Length(FExamples)]));
		finally
			LList.Free;
			JSONArr.Free;
		end;
	except
		on E: Exception do
			raise Exception.Create('Error reading instruction JSON: ' + E.Message);
	end;
end;

procedure TInstructionDataset.LoadFromJSONLine(const FileName: string);
var
	List: TStringList;
	JSONObj: TJSONObject;
	i: Integer;
	LList: TList<TInstructionExample>;
	LItem: TInstructionExample;
begin
	if not FileExists(FileName) then
		raise Exception.CreateFmt('Instruction dataset file not found: %s', [FileName]);

	AddToLog(Format('Loading JSONL dataset: %s', [FileName]));
	
	List := TStringList.Create;
	LList := TList<TInstructionExample>.Create;
	try
		List.LoadFromFile(FileName, TEncoding.UTF8);
		
		for i := 0 to List.Count - 1 do
		begin
			if List[i].Trim = '' then Continue;
			
			JSONObj := TJSONObject.ParseJSONValue(List[i]) as TJSONObject;
			if Assigned(JSONObj) then
			begin
				try
					LItem.Instruction := '';
					LItem.Input := '';
					LItem.Output := '';

					if JSONObj.TryGetValue<string>('instruction', LItem.Instruction) then
					begin
						JSONObj.TryGetValue<string>('input', LItem.Input);
						if JSONObj.TryGetValue<string>('output', LItem.Output) then
							LList.Add(LItem);
					end;
				finally
					JSONObj.Free;
				end;
			end;
		end;
		
		FExamples := LList.ToArray;
		AddToLog(Format('Loaded %d instruction examples.', [Length(FExamples)]));
	finally
		LList.Free;
		List.Free;
	end;
end;

function TInstructionDataset.FormatPrompt(const Example: TInstructionExample): string;
begin
	// Standard Alpaca Template
	if Example.Input.Trim <> '' then
	begin
		Result := 'Below is an instruction that describes a task, paired with an input that provides further context. ' +
				  'Write a response that appropriately completes the request.' + #13#10#13#10 +
				  '### Instruction:'#13#10 + Example.Instruction + #13#10#13#10 +
				  '### Input:'#13#10 + Example.Input + #13#10#13#10 +
				  '### Response:'#13#10;
	end
	else
	begin
		Result := 'Below is an instruction that describes a task. ' +
				  'Write a response that appropriately completes the request.' + #13#10#13#10 +
				  '### Instruction:'#13#10 + Example.Instruction + #13#10#13#10 +
				  '### Response:'#13#10;
	end;
end;

procedure TInstructionDataset.TokenizeExample(const Example: TInstructionExample; Vocab: TPascalGPTVocabulary; 
	MaxSeqLen: Integer; out Tokens, Targets: TArray<Integer>);
var
	PromptText, FullText: string;
	PromptTokens, FullTokens: TArray<Integer>;
	i, PromptLen, TotalLen: Integer;
begin
	PromptText := FormatPrompt(Example);
	FullText := PromptText + Example.Output; // Model sees this entirely

	// Tokenize
	PromptTokens := Vocab.Tokenize(PromptText);
	FullTokens := Vocab.Tokenize(FullText);
	
	// Add EOS token at the end of FullTokens
	SetLength(FullTokens, Length(FullTokens) + 1);
	FullTokens[High(FullTokens)] := Ord(stEOS);

	PromptLen := Length(PromptTokens);
	TotalLen := Length(FullTokens);

	// Truncate to MaxSeqLen + 1 (since we shift targets by 1)
	if TotalLen > MaxSeqLen + 1 then
		TotalLen := MaxSeqLen + 1;

	// Prepare Output arrays (shifted mapping)
	SetLength(Tokens, TotalLen - 1);
	SetLength(Targets, TotalLen - 1);

	for i := 0 to TotalLen - 2 do
	begin
		Tokens[i] := FullTokens[i];
		
		// If the token is part of the prompt, ignore it in the loss calculation.
		// Note that Targets[i] corresponds to predicting FullTokens[i+1].
		// Therefore, we mask if the *target* token (i.e. i+1) is within the prompt.
		if (i + 1) < PromptLen then
			Targets[i] := IGNORE_INDEX
		else
			Targets[i] := FullTokens[i + 1];
	end;
end;

end.
