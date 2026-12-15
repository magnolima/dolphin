{ ===============================================================================
	Dolphin - Phase 0 parity probe

	After the model is exported to safetensors, run Dolphin's own forward pass on a
	few held-out token sequences and write what it computed next to the export:

		parity_probe.json    - token ids, targets, per-sequence loss, batch losses
		parity_logits.f64    - raw logits, little-endian float64, row-major [rows x vocab]

	Demos\trainer\parity\parity_check.py reloads the safetensors + config.json with an
	independent NumPy implementation and compares logits and losses.

	Two views are recorded:
	* "sequences": every sequence is forwarded alone (Model.ForwardBatch with one item).
		This is the reference behaviour of the network and must match the export.
	* "batch": all probe sequences forwarded together through ForwardBatchForTraining,
		exactly like TPascalGPTTrainer does, and the loss computed the way
		TPascalGPTTrainer.ComputeLoss does (targets packed back-to-back, logits row t
		for target t). If this differs from the mean of the per-sequence losses, the
		batched training path does not train the network it exports.
	=============================================================================== }
unit ParityProbe;

interface

uses
	System.SysUtils,
	System.Classes,
	System.Math,
	System.JSON,
	System.IOUtils,
	Matrix,
	PascalGPT.Model,
	PascalGPT.Types,
	PascalGPT.Training,
	PascalGPT.TransformerBlock,
	PascalGPT.Vocabulary,
	PascalGPT.CUDA.Math;

type
	TProbeLogProc = reference to procedure(const Msg: string);

	// Picks up to MaxCount sequences with at least MinLen tokens, preferring distinct lengths
	// (so the batched view exercises padding).
function PickProbeSequences(const Source: TArray<TArray<Integer>>; MaxCount, MinLen: Integer)
	: TArray<TArray<Integer>>;

procedure RunParityProbe(Model: TPascalGPTModel; const Seqs: TArray<TArray<Integer>>;
	const OutDir, SafetensorsFile: string; const Log: TProbeLogProc);

// Phase 3: Dolphin's own token ids for raw texts (the given samples plus fixed edge cases), written to
// tokenizer_probe.json so Demos\trainer\parity\hf_check.py can compare the exported HF tokenizer.
procedure RunTokenizerProbe(Vocabulary: TPascalGPTVocabulary; const Samples: TArray<string>;
	const OutDir: string; const Log: TProbeLogProc);

implementation

const
	PROBE_FORMAT = 'dolphin-parity-probe/1';
	PROBE_JSON = 'parity_probe.json';
	PROBE_LOGITS = 'parity_logits.f64';
	PROBE_LAYERS = 'parity_layers.f64';

function PickProbeSequences(const Source: TArray<TArray<Integer>>; MaxCount, MinLen: Integer)
	: TArray<TArray<Integer>>;
var
	i, j, n: Integer;
	Used: TArray<Integer>;
	Taken: TArray<Boolean>;
	Seen: Boolean;
begin
	SetLength(Result, 0);
	SetLength(Used, 0);
	SetLength(Taken, Length(Source));
	// First pass: distinct lengths
	for i := 0 to High(Source) do
	begin
		if Length(Result) >= MaxCount then
			Break;
		n := Length(Source[i]);
		if n < MinLen then
			Continue;
		Seen := False;
		for j := 0 to High(Used) do
			if Used[j] = n then
			begin
				Seen := True;
				Break;
			end;
		if Seen then
			Continue;
		Used := Used + [n];
		Taken[i] := True;
		Result := Result + [Copy(Source[i])];
	end;
	// Second pass: fill up with anything long enough
	for i := 0 to High(Source) do
	begin
		if Length(Result) >= MaxCount then
			Break;
		if Taken[i] or (Length(Source[i]) < MinLen) then
			Continue;
		Result := Result + [Copy(Source[i])];
	end;
end;

// -log softmax(row)[Target], computed in float64 with the max-shift trick
function RowNLL(Logits: TDoubleMatrix; Row, Target: Integer): Double;
var
	c: Integer;
	MaxV, S: Double;
begin
	MaxV := -MaxDouble;
	for c := 0 to Logits.Width - 1 do
		if Logits[c, Row] > MaxV then
			MaxV := Logits[c, Row];
	S := 0;
	for c := 0 to Logits.Width - 1 do
		S := S + Exp(Logits[c, Row] - MaxV);
	Result := MaxV + Ln(S) - Logits[Target, Row];
end;

function IntArrayToJSON(const A: TArray<Integer>): TJSONArray;
var
	v: Integer;
begin
	Result := TJSONArray.Create;
	for v in A do
		Result.Add(v);
end;

// F12 diagnostics: forward one sequence stage by stage and dump every intermediate matrix
// (row = token position, row-major float64) so parity_check.py can find the first stage
// where Dolphin and the reference diverge.
procedure TraceLayers(Model: TPascalGPTModel; const Inputs: TArray<Integer>; const FileName: string;
	Index: TJSONArray);
var
	Stream: TFileStream;
	Hidden, Next, Normed, Logits, AttnW: TDoubleMatrix;
	States: TArray<TDoubleMatrix>;
	b, k: Integer;

	procedure Dump(const Name: string; M: TDoubleMatrix);
	var
		Obj: TJSONObject;
		r, c: Integer;
		v: Double;
	begin
		Obj := TJSONObject.Create;
		Obj.AddPair('name', Name);
		Obj.AddPair('offset', TJSONNumber.Create(Stream.Position div SizeOf(Double)));
		Obj.AddPair('rows', TJSONNumber.Create(M.Height));
		Obj.AddPair('cols', TJSONNumber.Create(M.Width));
		Index.AddElement(Obj);
		for r := 0 to M.Height - 1 do
			for c := 0 to M.Width - 1 do
			begin
				v := M[c, r];
				Stream.WriteBuffer(v, SizeOf(Double));
			end;
	end;

begin
	Stream := TFileStream.Create(FileName, fmCreate);
	try
		Hidden := Model.EmbeddingLayer.ForwardBatch(TArray < TArray < Integer >>.Create(Inputs));
		try
			Dump('embed', Hidden);
			for b := 0 to High(Model.TransformerBlocks) do
			begin
				// States: [0] LN1 out, [1] residual after attention, [2] LN2 out, [3] block out
				Next := Model.TransformerBlocks[b].ForwardWithDetails(Hidden, AttnW, States, 0);
				try
					Dump(Format('block%d.ln1', [b]), States[0]);
					Dump(Format('block%d.resid_attn', [b]), States[1]);
					Dump(Format('block%d.ln2', [b]), States[2]);
					if Assigned(AttnW) then
						Dump(Format('block%d.attn_probs_mean', [b]), AttnW); // owned by the attention cache
					Dump(Format('block%d.out', [b]), Next);
				finally
					for k := 0 to High(States) do
						States[k].Free;
					States := nil;
				end;
				Hidden.Free;
				Hidden := Next;
			end;
			Normed := Model.FinalLayerNorm.RunForwardPass(Hidden);
			try
				Dump('final_ln', Normed);
				Logits := Model.FinalLinearLayer.RunForwardPass(Normed);
				try
					Dump('logits', Logits);
				finally
					Logits.Free;
				end;
			finally
				Normed.Free;
			end;
		finally
			Hidden.Free;
		end;
	finally
		Stream.Free;
	end;
end;

// Appends Logits rows [0..Rows-1] as float64 to Stream; returns the element offset where they start.
function AppendLogits(Stream: TStream; Logits: TDoubleMatrix; Rows: Integer): Int64;
var
	r, c: Integer;
	v: Double;
begin
	Result := Stream.Position div SizeOf(Double);
	for r := 0 to Rows - 1 do
		for c := 0 to Logits.Width - 1 do
		begin
			v := Logits[c, r];
			Stream.WriteBuffer(v, SizeOf(Double));
		end;
end;

procedure RunParityProbeCore(Model: TPascalGPTModel; const Seqs: TArray<TArray<Integer>>;
	const OutDir, SafetensorsFile: string; const Log: TProbeLogProc); forward;

// The probe is a float64 reference check of the exported weights, so it always runs on the CPU
// math path, whatever mode training used (GPU runs leave ForceCUDA on and the blocks in UseGPU).
// The model is left on the CPU path afterwards: the probe is the last thing the trainer runs.
// Set DOLPHIN_PROBE_GPU=1 to probe on the trainer's own path instead (GPU forward check).
procedure RunParityProbe(Model: TPascalGPTModel; const Seqs: TArray<TArray<Integer>>;
	const OutDir, SafetensorsFile: string; const Log: TProbeLogProc);
var
	SavedCfg, CpuCfg: TCUDAMathConfig;
begin
	// Diagnostic: DOLPHIN_PROBE_GPU=1 keeps the trainer's math path, to test the GPU forward itself.
	if GetEnvironmentVariable('DOLPHIN_PROBE_GPU') = '1' then
	begin
		Log('* Parity probe on the trainer''s math path (DOLPHIN_PROBE_GPU=1)');
		RunParityProbeCore(Model, Seqs, OutDir, SafetensorsFile, Log);
		Exit;
	end;
	SavedCfg := TCUDAMath.Config;
	CpuCfg := SavedCfg;
	CpuCfg.ForceCUDA := False;
	CpuCfg.MinFLOPs := High(Int64) div 4;
	TCUDAMath.Config := CpuCfg;
	Model.SetUseGPU(False);
	try
		RunParityProbeCore(Model, Seqs, OutDir, SafetensorsFile, Log);
	finally
		TCUDAMath.Config := SavedCfg;
	end;
end;

procedure RunParityProbeCore(Model: TPascalGPTModel; const Seqs: TArray<TArray<Integer>>;
	const OutDir, SafetensorsFile: string; const Log: TProbeLogProc);
var
	Root, SeqObj, BatchObj: TJSONObject;
	SeqArr: TJSONArray;
	Stream: TFileStream;
	Inputs, Targets, FlatTargets: TArray<Integer>;
	AllInputs: TArray<TArray<Integer>>;
	Logits: TDoubleMatrix;
	i, t, n, MaxLen, VocabSize: Integer;
	Loss, SumLoss, TrainerLoss, PaddedLoss: Double;
	TotalTargets, Offset: Integer;
	Off: Int64;
begin
	if Length(Seqs) = 0 then
		Exit;

	Log('');
	Log(Format('* Parity probe: %d held-out sequences -> %s', [Length(Seqs), TPath.Combine(OutDir, PROBE_JSON)]));

	Root := TJSONObject.Create;
	Stream := TFileStream.Create(TPath.Combine(OutDir, PROBE_LOGITS), fmCreate);
	try
		Root.AddPair('format', PROBE_FORMAT);
		Root.AddPair('safetensors', SafetensorsFile);
		Root.AddPair('logits_file', PROBE_LOGITS);
		Root.AddPair('logits_dtype', '<f8');

		// ---------- per-sequence forward ----------
		SeqArr := TJSONArray.Create;
		Root.AddPair('sequences', SeqArr);
		SumLoss := 0;
		VocabSize := 0;
		TotalTargets := 0;
		MaxLen := 0;
		SetLength(AllInputs, Length(Seqs));
		for i := 0 to High(Seqs) do
		begin
			n := Length(Seqs[i]);
			Inputs := Copy(Seqs[i], 0, n - 1);
			Targets := Copy(Seqs[i], 1, n - 1);
			AllInputs[i] := Inputs;
			Inc(TotalTargets, Length(Targets));
			MaxLen := Max(MaxLen, Length(Inputs));

			Logits := Model.ForwardBatch(TArray < TArray < Integer >>.Create(Inputs));
			try
				VocabSize := Logits.Width;
				if Logits.Height <> Length(Inputs) then
					raise Exception.CreateFmt('Probe seq %d: expected %d logit rows, got %d',
						[i, Length(Inputs), Logits.Height]);
				Loss := 0;
				for t := 0 to High(Targets) do
					Loss := Loss + RowNLL(Logits, t, Targets[t]);
				Loss := Loss / Length(Targets);
				SumLoss := SumLoss + Loss * Length(Targets);
				Off := AppendLogits(Stream, Logits, Logits.Height);
			finally
				Logits.Free;
			end;

			SeqObj := TJSONObject.Create;
			SeqObj.AddPair('input_ids', IntArrayToJSON(Inputs));
			SeqObj.AddPair('target_ids', IntArrayToJSON(Targets));
			SeqObj.AddPair('loss', TJSONNumber.Create(Loss));
			SeqObj.AddPair('logits_offset', TJSONNumber.Create(Off));
			SeqObj.AddPair('logits_rows', TJSONNumber.Create(Length(Inputs)));
			SeqArr.AddElement(SeqObj);
			Log(Format('  - seq %d: %d tokens, loss=%.6f', [i, n, Loss]));
		end;
		Root.AddPair('vocab_size', TJSONNumber.Create(VocabSize));

		// ---------- layer-by-layer trace of sequence 0 (F12 diagnostics) ----------
		try
			var LayerIndex := TJSONArray.Create;
			Root.AddPair('layers_file', PROBE_LAYERS);
			Root.AddPair('layers', LayerIndex);
			// DOLPHIN_PROBE_TRACE=k traces sequence k instead of 0 (diagnostics)
			var TraceSeq := StrToIntDef(GetEnvironmentVariable('DOLPHIN_PROBE_TRACE'), 0);
			if (TraceSeq < 0) or (TraceSeq > High(AllInputs)) then
				TraceSeq := 0;
			Root.AddPair('layers_seq', TJSONNumber.Create(TraceSeq));
			TraceLayers(Model, AllInputs[TraceSeq], TPath.Combine(OutDir, PROBE_LAYERS), LayerIndex);
		except
			on E: Exception do
				Log('  - layer trace failed: ' + E.Message);
		end;
		Root.AddPair('mean_token_loss', TJSONNumber.Create(SumLoss / Max(1, TotalTargets)));

		// ---------- batched forward, exactly as the trainer does it ----------
		SetLength(FlatTargets, TotalTargets);
		Offset := 0;
		for i := 0 to High(Seqs) do
			for t := 1 to High(Seqs[i]) do
			begin
				FlatTargets[Offset] := Seqs[i][t];
				Inc(Offset);
			end;

		Logits := Model.ForwardBatchForTraining(AllInputs);
		try
			Model.ClearTrainingBatch;
			BatchObj := TJSONObject.Create;
			Root.AddPair('batch', BatchObj);
			BatchObj.AddPair('logits_rows', TJSONNumber.Create(Logits.Height));
			BatchObj.AddPair('padded_len', TJSONNumber.Create(MaxLen));
			BatchObj.AddPair('num_targets', TJSONNumber.Create(TotalTargets));

			// Trainer view: the targets exactly as TPascalGPTTrainer lays them out (BuildPaddedBatchTargets,
			// IGNORE_INDEX on padding) scored row by row like ComputeLoss
			var PerSeqTargets: TArray<TArray<Integer>>;
			SetLength(PerSeqTargets, Length(Seqs));
			for i := 0 to High(Seqs) do
				PerSeqTargets[i] := Copy(Seqs[i], 1, Length(Seqs[i]) - 1);
			var TrainerTargets := BuildPaddedBatchTargets(PerSeqTargets, MaxLen);
			TrainerLoss := 0;
			var Counted := 0;
			for t := 0 to Min(High(TrainerTargets), Logits.Height - 1) do
				if TrainerTargets[t] <> IGNORE_INDEX then
				begin
					TrainerLoss := TrainerLoss + RowNLL(Logits, t, TrainerTargets[t]);
					Inc(Counted);
				end;
			TrainerLoss := TrainerLoss / Max(1, Counted);
			BatchObj.AddPair('isolated', TJSONBool.Create(Model.BatchIsolationEnabled));
			BatchObj.AddPair('trainer_loss', TJSONNumber.Create(TrainerLoss));

			// Padded view: sequence i, position j lives at row i*MaxLen + j
			PaddedLoss := NaN;
			if Logits.Height = Length(Seqs) * MaxLen then
			begin
				PaddedLoss := 0;
				for i := 0 to High(Seqs) do
					for t := 1 to High(Seqs[i]) do
						PaddedLoss := PaddedLoss + RowNLL(Logits, i * MaxLen + (t - 1), Seqs[i][t]);
				PaddedLoss := PaddedLoss / TotalTargets;
				BatchObj.AddPair('padded_layout_loss', TJSONNumber.Create(PaddedLoss));
			end;

			Off := AppendLogits(Stream, Logits, Logits.Height);
			BatchObj.AddPair('logits_offset', TJSONNumber.Create(Off));
		finally
			Logits.Free;
		end;

		Log(Format('  - mean per-sequence loss : %.6f', [SumLoss / Max(1, TotalTargets)]));
		Log(Format('  - batched (trainer) loss : %.6f', [TrainerLoss]));
		if not IsNan(PaddedLoss) then
			Log(Format('  - batched (padded rows)  : %.6f', [PaddedLoss]));
		Log('  Run: python Demos\trainer\parity\parity_check.py ' + ExcludeTrailingPathDelimiter(OutDir));

		TFile.WriteAllText(TPath.Combine(OutDir, PROBE_JSON), Root.Format(2), TEncoding.UTF8);
	finally
		Stream.Free;
		Root.Free;
	end;
end;

procedure RunTokenizerProbe(Vocabulary: TPascalGPTVocabulary; const Samples: TArray<string>;
	const OutDir: string; const Log: TProbeLogProc);
var
	Texts: TArray<string>;
	Root, Item: TJSONObject;
	Arr: TJSONArray;
	Ids: TJSONArray;
	Text: string;
	Id: Integer;
	Utf8: TEncoding;
begin
	// normalisation, contractions, digits, punctuation, non-ASCII letters (not lowercased by Dolphin),
	// emoji (4-byte UTF-8), non-ASCII whitespace (NBSP, ideographic space), control characters
	Texts := ['Hello World', '   Leading and trailing   ', 'Tabs'#9'and'#10'newlines'#13#10'mixed  runs',
		#$00C9'COLE '#$00DC'n'#$00EF'c'#$00F6'd'#$00E9' fa'#$00E7'ade '#$00C0#$00C7#$00D5, 'don''t you''ll we''ve I''m they''re she''d', 'numbers 12345 and 3.14, 1,000!',
		'emoji '#$D83D#$DE00#$D83D#$DC4D' ok', 'non'#$00A0'breaking'#$3000'space', 'multiple     spaces   here', 'CamelCaseWORDS',
		'x'#$0B'y'#$0C'z', 'literal <EOS> and <pad>', '((( ))) --- ... ???', 'a', 'URL https://example.com/a?b=c&d=e'];
	Texts := Texts + Samples;
	Utf8 := TUTF8Encoding.Create(False);
	Root := TJSONObject.Create;
	try
		Root.AddPair('format', 'dolphin-tokenizer-probe/1');
		Arr := TJSONArray.Create;
		for Text in Texts do
		begin
			Item := TJSONObject.Create;
			Item.AddPair('text', Text);
			Ids := TJSONArray.Create;
			for Id in Vocabulary.Tokenize(Text) do
				Ids.Add(Id);
			Item.AddPair('ids', Ids);
			Arr.Add(Item);
		end;
		Root.AddPair('texts', Arr);
		TFile.WriteAllText(TPath.Combine(OutDir, 'tokenizer_probe.json'), Root.ToJSON, Utf8);
		if Assigned(Log) then
			Log(Format('* Tokenizer probe: %d texts -> %s', [Length(Texts), TPath.Combine(OutDir, 'tokenizer_probe.json')]));
	finally
		Root.Free;
		Utf8.Free;
	end;
end;

end.
