program gradcheck;

{
	Phase 2: gradient check for the Dolphin training path.

	Builds a tiny model (same config loader and model class as the trainer) and checks:
	  1. CPU backward (TPascalGPTModel.BackwardBatch) against central finite differences of the masked
	     mean cross-entropy, for every trainable tensor (sampled elements, largest gradients included).
	  2. GPU backward (BackwardBatchGPU) against the CPU gradients, if CUDA is available.
	  3. The trainer's own step (TPascalGPTTrainer.TrainStep: its loss, loss gradient and scaling) against
	     the CPU gradients, with learning rate 0 and no clipping.
	The batch has sequences of different lengths, so padding and batch isolation are exercised.

	Run from the folder holding PascalGPT_MathKernels.ptx (output\):
	  gradcheck.exe [-cpu] [-layers N] [-lens a,b,c] [-components]
	-components adds 1b: each part of block 0 (LayerNorm, FFN, attention, whole block) checked alone.
	Exit code 0 = all checks pass.
}

{$APPTYPE CONSOLE}

uses
	System.SysUtils,
	System.StrUtils,
	System.Math,
	System.Classes,
	System.IOUtils,
	System.Generics.Collections,
	Matrix,
	PascalGPT.Types,
	PascalGPT.Helper.Configuration,
	PascalGPT.Vocabulary,
	PascalGPT.Storage,
	PascalGPT.Model,
	PascalGPT.TransformerBlock,
	PascalGPT.Helpers,
	PascalGPT.Training,
	PascalGPT.CUDA,
	PascalGPT.CUDA.Math,
	PascalGPT.CUDA.Kernels;

const
	FD_STEP = 1E-5;          // central difference step (FP64 forward)
	TOL_FD_REL = 1E-5;       // analytic vs finite difference, relative
	TOL_FD_ABS = 1E-9;       // ... or absolute, for gradients that are ~0
	TOL_GPU_REL = 2E-3;      // GPU (float32) vs CPU gradients, relative norm per tensor
	TOL_TRAINER_REL = 1E-9;  // trainer step vs CPU path (same math)
	SAMPLES_PER_TENSOR = 10;

	CONFIG_JSON =
		'{"General":{"Description":"gradcheck","LogLevel":"normal","TrainingObjective":"FullModel"},' +
		'"Vocabulary":{"MinFrequency":1},"Dataset":{"SequenceMode":"Truncate","ChunkLen":16,"ChunkStride":8},' +
		'"Embeddings":{"VocabSize":%d,"EmbedDim":16,"MaxSeqLength":16,"Activation":"actGELU","BroadcastAxis":"baRow",' +
		'"UseAbsolutePositionalEncoding":true},' +
		'"Transformer":{"EmbedDim":16,"MaxSeqLength":16,"NumHeads":2,"HiddenDim":32,"NumLayers":%d,"UseRoPE":false,' +
		'"UseAbsolutePositionalEncoding":true,"UsePreNorm":true,"UseBias":true},' +
		'"Training":{"UseGPUTraining":false,"BatchSize":3,"Epochs":1,"LearningRate":0.0,"WeightDecay":0.0,' +
		'"Dropout":0.0,"GradientClipNorm":0.0,"ValidationSplit":0.0}}';

type
	TGrads = TArray<TDoubleMatrix>;

var
	Model: TPascalGPTModel;
	Vocab: TPascalGPTVocabulary;
	EmbCfg: TEmbeddingConfig;
	TransCfg: TTransformerConfig;
	TrainCfg: TTrainingConfig;
	Batch, Inputs, Targets: TArray<TArray<Integer>>;
	FlatTargets: TArray<Integer>;
	UseCPUOnly, ComponentChecks: Boolean;
	NumLayers: Integer;
	Failures: Integer;
	SeqLens: TArray<Integer>;

procedure Log(const S: string);
begin
	Writeln(S);
end;

procedure SetCPUMath;
var
	Cfg: TCUDAMathConfig;
begin
	Cfg := TCUDAMath.Config;
	Cfg.ForceCUDA := False;
	Cfg.MinFLOPs := High(Int64) div 4;
	TCUDAMath.Config := Cfg;
	Model.SetUseGPU(False);
end;

procedure SetGPUMath;
var
	Cfg: TCUDAMathConfig;
begin
	Cfg := TCUDAMathConfig.Default;
	Cfg.ForceCUDA := True;
	TCUDAMath.Config := Cfg;
	Model.SetUseGPU(True);
end;

function InitCUDA: Boolean;
var
	Cfg: TCUDAMathConfig;
begin
	Result := False;
	try
		TCUDAContext.Initialize;
		if not TCUDAContext.IsCUDAAvailable then
			Exit;
		Cfg := TCUDAMathConfig.Default;
		TCUDAMath.Config := Cfg;
		TCUDAKernelManager.Init(PASCALGPT_MATH_PTX);
		if not TCUDAKernelManager.LoadKernels then
		begin
			Log('* CUDA available but the kernels did not load (' + PASCALGPT_MATH_PTX + ' in the working folder?)');
			Exit;
		end;
		TCUDAMath.Initialize;
		Result := True;
	except
		on E: Exception do
			Log('* CUDA init failed: ' + E.Message);
	end;
end;

// Masked mean cross-entropy over the padded logits layout (rows = positions, Width = vocab).
// When Grad is assigned it receives dLoss/dLogits.
function CrossEntropy(Logits: TDoubleMatrix; const T: TArray<Integer>; Grad: TDoubleMatrix): Double;
var
	r, v, Count: Integer;
	MaxL, Sum, LogZ: Double;
begin
	Result := 0;
	Count := 0;
	for r := 0 to High(T) do
		if T[r] <> IGNORE_INDEX then
			Inc(Count);
	if Assigned(Grad) then
		Grad.SetValue(0.0);
	for r := 0 to Min(High(T), Logits.Height - 1) do
	begin
		if T[r] = IGNORE_INDEX then
			Continue;
		MaxL := -MaxDouble;
		for v := 0 to Logits.Width - 1 do
			MaxL := Max(MaxL, Logits[v, r]);
		Sum := 0;
		for v := 0 to Logits.Width - 1 do
			Sum := Sum + Exp(Logits[v, r] - MaxL);
		LogZ := MaxL + Ln(Sum);
		Result := Result + (LogZ - Logits[T[r], r]);
		if Assigned(Grad) then
		begin
			for v := 0 to Logits.Width - 1 do
				Grad[v, r] := Exp(Logits[v, r] - LogZ) / Count;
			Grad[T[r], r] := Grad[T[r], r] - 1.0 / Count;
		end;
	end;
	Result := Result / Max(1, Count);
end;

function Loss: Double;
var
	Logits: TDoubleMatrix;
begin
	Logits := Model.ForwardBatchForTraining(Inputs);
	try
		Result := CrossEntropy(Logits, FlatTargets, nil);
	finally
		Logits.Free;
		Model.ClearTrainingBatch;
	end;
end;

function SnapshotGrads: TGrads;
var
	i: Integer;
begin
	SetLength(Result, Length(Model.TrainableTensors));
	for i := 0 to High(Result) do
		Result[i] := Model.TrainableTensors[i].Grad.Clone;
end;

procedure FreeGrads(var G: TGrads);
var
	M: TDoubleMatrix;
begin
	for M in G do
		M.Free;
	G := nil;
end;

// Forward + our loss gradient + model backward; returns the loss.
function AnalyticGrads(GPU: Boolean; out G: TGrads): Double;
var
	Logits, dLogits: TDoubleMatrix;
begin
	Model.ZeroGradients; // S18: works before any optimizer exists (see CheckZeroGradients)
	if GPU then
		Logits := Model.ForwardBatchForTrainingGPU(Inputs)
	else
		Logits := Model.ForwardBatchForTraining(Inputs);
	try
		dLogits := TDoubleMatrix.Create(Logits.Width, Logits.Height);
		try
			Result := CrossEntropy(Logits, FlatTargets, dLogits);
			if GPU then
				Model.BackwardBatchGPU(dLogits)
			else
				Model.BackwardBatch(dLogits);
		finally
			dLogits.Free;
		end;
	finally
		Logits.Free;
	end;
	Model.ClearTrainingBatch;
	G := SnapshotGrads;
end;

function RelDiffNorm(A, B: TDoubleMatrix): Double;
var
	x, y: Integer;
	D, N: Double;
begin
	D := 0;
	N := 0;
	for y := 0 to A.Height - 1 do
		for x := 0 to A.Width - 1 do
		begin
			D := D + Sqr(A[x, y] - B[x, y]);
			N := N + Sqr(B[x, y]);
		end;
	if N = 0 then
		Result := Sqrt(D)
	else
		Result := Sqrt(D / N);
end;

// Inputs/Targets/FlatTargets (padded layout) for the given batch
procedure SplitBatch(const B: TArray<TArray<Integer>>);
var
	i, MaxLen: Integer;
begin
	SetLength(Inputs, Length(B));
	SetLength(Targets, Length(B));
	MaxLen := 0;
	for i := 0 to High(B) do
	begin
		Inputs[i] := Copy(B[i], 0, Length(B[i]) - 1);
		Targets[i] := Copy(B[i], 1, Length(B[i]) - 1);
		MaxLen := Max(MaxLen, Length(B[i]) - 1);
	end;
	FlatTargets := BuildPaddedBatchTargets(Targets, MaxLen);
end;

procedure BuildBatch;
var
	i, j: Integer;
begin
	// default lens 7,5,9: different lengths exercise padding + isolation
	SetLength(Batch, Length(SeqLens));
	for i := 0 to High(SeqLens) do
	begin
		SetLength(Batch[i], SeqLens[i]);
		for j := 0 to SeqLens[i] - 1 do
			Batch[i][j] := Random(Vocab.Size);
	end;
	SplitBatch(Batch);
end;

procedure CreateModel;
var
	Dict: TDictionary<Integer, string>;
	i, VLoad: Integer;
	FileName: string;
	VocabMinFreq: Integer;
	FullLog: Boolean;
begin
	TPascalGPTStorage.TryCreateTokensCache; // the vocabulary constructor reads the (empty) merges table
	Dict := TDictionary<Integer, string>.Create;
	try
		for i := 0 to 19 do
			Dict.Add(i, 'tok' + IntToStr(i));
		Vocab := TPascalGPTVocabulary.Create(Dict);
	finally
		Dict.Free;
	end;
	VLoad := Vocab.Size;

	FileName := TPath.Combine(TPascalGPTStorage.CacheDir, 'gradcheck.json');
	TFile.WriteAllText(FileName, Format(CONFIG_JSON, [VLoad, NumLayers]));
	EmbCfg := TEmbeddingConfig.Default;
	TransCfg := TTransformerConfig.Default;
	TrainCfg := TTrainingConfig.Default;
	LoadConfigurations(FileName, '', EmbCfg, TransCfg, TrainCfg, VocabMinFreq, FullLog);
	EmbCfg.VocabSize := Vocab.Size;
	EmbCfg.LoadFromCache := False;

	Model := TPascalGPTModel.Create(TransCfg, EmbCfg, Vocab, nil);
	Model.SetDropoutRate(0.0);
	Model.SetBatchIsolationEnabled(True); // as TPascalGPTTrainer.Create does
end;

// Move every weight away from its init (LayerNorm gamma = 1, biases = 0) so every term is exercised.
procedure PerturbWeights;
var
	i, x, y: Integer;
	W: TDoubleMatrix;
begin
	for i := 0 to High(Model.TrainableTensors) do
	begin
		W := Model.TrainableTensors[i].Weight;
		for y := 0 to W.Height - 1 do
			for x := 0 to W.Width - 1 do
				W[x, y] := W[x, y] + 0.2 * (Random - 0.5);
	end;
	Model.SyncFP16FromMaster;
end;

// Compares analytic gradient Gr of W with central finite differences of LossFn on sampled elements
// (the 3 largest |grad| plus random ones). Logs one line; returns False (and counts a failure) on mismatch.
function CompareFD(const Name: string; W, Gr: TDoubleMatrix; const LossFn: TFunc<Double>): Boolean;
var
	k, x, y, Cand, Best: Integer;
	W0, Lp, Lm, Num, Ana, AbsErr, RelErr, WorstRel, WorstAbs, WAna, WNum: Double;
	Picks: TList<Integer>;
begin
	if (Gr.Width <> W.Width) or (Gr.Height <> W.Height) then
	begin
		Log(Format('   %-34s grad %dx%d <> weight %dx%d  FAIL', [Name, Gr.Width, Gr.Height, W.Width, W.Height]));
		Inc(Failures);
		Exit(False);
	end;
	Picks := TList<Integer>.Create;
	try
		for k := 1 to Min(3, W.Width * W.Height) do
		begin
			Best := -1;
			for Cand := 0 to W.Width * W.Height - 1 do
				if (not Picks.Contains(Cand)) and ((Best < 0) or
					(Abs(Gr[Cand mod W.Width, Cand div W.Width]) > Abs(Gr[Best mod W.Width, Best div W.Width]))) then
					Best := Cand;
			Picks.Add(Best);
		end;
		while Picks.Count < Min(SAMPLES_PER_TENSOR, W.Width * W.Height) do
		begin
			Cand := Random(W.Width * W.Height);
			if not Picks.Contains(Cand) then
				Picks.Add(Cand);
		end;

		WorstRel := 0;
		WorstAbs := 0;
		WAna := 0;
		WNum := 0;
		Result := True;
		for Cand in Picks do
		begin
			x := Cand mod W.Width;
			y := Cand div W.Width;
			W0 := W[x, y];
			W[x, y] := W0 + FD_STEP;
			Lp := LossFn();
			W[x, y] := W0 - FD_STEP;
			Lm := LossFn();
			W[x, y] := W0;
			Num := (Lp - Lm) / (2 * FD_STEP);
			Ana := Gr[x, y];
			AbsErr := Abs(Ana - Num);
			RelErr := AbsErr / Max(1E-12, Abs(Ana) + Abs(Num));
			if (RelErr > TOL_FD_REL) and (AbsErr > TOL_FD_ABS) then
				Result := False;
			WorstRel := Max(WorstRel, IfThen(AbsErr > TOL_FD_ABS, RelErr, 0));
			if AbsErr >= WorstAbs then
			begin
				WAna := Ana;
				WNum := Num;
			end;
			WorstAbs := Max(WorstAbs, AbsErr);
		end;
	finally
		Picks.Free;
	end;
	if not Result then
		Inc(Failures);
	Log(Format('   %-34s %4dx%-4d %11.2e %11.2e  %-4s (analytic %.3e, numeric %.3e)', [Name, W.Width, W.Height,
		WorstRel, WorstAbs, IfThen(Result, 'ok', 'FAIL'), WAna, WNum]));
end;

procedure LogFDHeader;
begin
	Log(Format('   %-34s %9s %11s %11s  %s', ['tensor', 'shape', 'worst rel', 'worst abs', 'result (at worst abs)']));
end;

// 1. analytic (CPU) vs central finite differences
procedure CheckFiniteDifferences(const G: TGrads);
var
	i: Integer;
begin
	Log('');
	Log('1. CPU backward vs central finite differences (step ' + FloatToStr(FD_STEP) + ')');
	LogFDHeader;
	for i := 0 to High(G) do
		CompareFD(Model.TrainableTensors[i].Name, Model.TrainableTensors[i].Weight, G[i],
			function: Double
			begin
				Result := Loss;
			end);
end;

// 1b. each component of block 0 on its own: loss = sum(R .* f(X)) with fixed random R and X,
// checking the input gradient and the component's parameter gradients.
type
	TComponentFwd = reference to function(X: TDoubleMatrix): TDoubleMatrix;
	TComponentBwd = reference to function(X, R: TDoubleMatrix): TDoubleMatrix; // returns dLoss/dX

function RandomMatrix(W, H: Integer; Scale: Double): TDoubleMatrix;
var
	x, y: Integer;
begin
	Result := TDoubleMatrix.Create(W, H);
	for y := 0 to H - 1 do
		for x := 0 to W - 1 do
			Result[x, y] := Scale * (2 * Random - 1);
end;

procedure CheckComponent(const Title: string; const Fwd: TComponentFwd; const Bwd: TComponentBwd;
	const Prefix: string; T: Integer);
var
	X, R, Y, GX: TDoubleMatrix;
	Params: TArray<TTrainableTensor>;
	Snap: TGrads;
	P: TTrainableTensor;
	i: Integer;
	ProjLoss: TFunc<Double>;
begin
	Log('');
	Log('   -- ' + Title);
	Params := nil;
	for P in Model.TransformerBlocks[0].GetTrainableTensors do
		if StartsText(Prefix, P.Name) then
			Params := Params + [P];
	X := RandomMatrix(TransCfg.EmbedDim, T, 1.0);
	R := nil;
	GX := nil;
	Snap := nil;
	try
		for P in Params do
			P.Grad.SetValue(0);
		Y := Fwd(X);
		try
			R := RandomMatrix(Y.Width, Y.Height, 1.0);
		finally
			Y.Free;
		end;
		Y := Fwd(X); // caches for X
		Y.Free;
		GX := Bwd(X, R);
		SetLength(Snap, Length(Params));
		for i := 0 to High(Params) do
			Snap[i] := Params[i].Grad.Clone;

		ProjLoss := function: Double
			var
				Out: TDoubleMatrix;
				xx, yy: Integer;
			begin
				Out := Fwd(X);
				try
					Result := 0;
					for yy := 0 to Out.Height - 1 do
						for xx := 0 to Out.Width - 1 do
							Result := Result + R[xx, yy] * Out[xx, yy];
				finally
					Out.Free;
				end;
			end;

		CompareFD('input', X, GX, ProjLoss);
		for i := 0 to High(Params) do
			CompareFD(Params[i].Name, Params[i].Weight, Snap[i], ProjLoss);
	finally
		FreeGrads(Snap);
		GX.Free;
		R.Free;
		X.Free;
	end;
end;

procedure CheckComponents(T: Integer);
var
	Block: TPascalGPTTransformerBlock;
begin
	Block := Model.TransformerBlocks[0];
	Log('');
	Log(Format('1b. Components of block 0 alone (loss = sum(R .* f(X)), %d rows)', [T]));
	LogFDHeader;
	CheckComponent('LayerNorm1',
		function(X: TDoubleMatrix): TDoubleMatrix
		begin
			Result := Block.LayerNorm1.RunForwardPass(X);
		end,
		function(X, R: TDoubleMatrix): TDoubleMatrix
		begin
			Block.LayerNorm1.Backward(R, Result);
		end, 'LayerNorm1.', T);
	CheckComponent('FeedForward',
		function(X: TDoubleMatrix): TDoubleMatrix
		begin
			Result := Block.FeedForward.RunForwardPass(X);
		end,
		function(X, R: TDoubleMatrix): TDoubleMatrix
		begin
			Block.FeedForward.Backward(X, R, Result);
		end, 'FeedForward.', T);
	CheckComponent('Attention',
		function(X: TDoubleMatrix): TDoubleMatrix
		begin
			Result := Block.Attention.RunForwardPass(X);
		end,
		function(X, R: TDoubleMatrix): TDoubleMatrix
		begin
			Block.Attention.Backward(X, R, Result);
		end, 'Attention.', T);
	CheckComponent('Whole block',
		function(X: TDoubleMatrix): TDoubleMatrix
		begin
			Result := Block.RunForwardPass(X);
		end,
		function(X, R: TDoubleMatrix): TDoubleMatrix
		begin
			Block.Backward(R, Result);
		end, '', T);
end;

// 0. batch isolation: the padded batch must give each sequence exactly the loss it has alone
function LossOf(const Ins, Tgts: TArray<TArray<Integer>>): Double;
var
	Logits: TDoubleMatrix;
	MaxLen, i: Integer;
begin
	MaxLen := 0;
	for i := 0 to High(Ins) do
		MaxLen := Max(MaxLen, Length(Ins[i]));
	Logits := Model.ForwardBatchForTraining(Ins);
	try
		Result := CrossEntropy(Logits, BuildPaddedBatchTargets(Tgts, MaxLen), nil);
	finally
		Logits.Free;
		Model.ClearTrainingBatch;
	end;
end;

procedure CheckIsolation;
var
	i, Tokens, Total: Integer;
	Batched, Sum, Reversed, SeqL: Double;
	RevIn, RevTg: TArray<TArray<Integer>>;
begin
	Log('');
	Log('0. Batch isolation: batched loss vs per-sequence losses (token weighted), and reversed order');
	Batched := LossOf(Inputs, Targets);
	Sum := 0;
	Total := 0;
	for i := 0 to High(Inputs) do
	begin
		Tokens := Length(Targets[i]);
		SeqL := LossOf([Inputs[i]], [Targets[i]]);
		Log(Format('   sequence %d (%d tokens) alone: %.12f', [i, Tokens, SeqL]));
		Sum := Sum + SeqL * Tokens;
		Inc(Total, Tokens);
	end;
	Sum := Sum / Max(1, Total);
	RevIn := nil;
	RevTg := nil;
	for i := High(Inputs) downto 0 do
	begin
		RevIn := RevIn + [Inputs[i]];
		RevTg := RevTg + [Targets[i]];
	end;
	Reversed := LossOf(RevIn, RevTg);
	Log(Format('   batched %.12f  per-sequence %.12f  diff %.2e  %s', [Batched, Sum, Abs(Batched - Sum),
		IfThen(Abs(Batched - Sum) <= 1E-10, 'ok', 'FAIL')]));
	Log(Format('   reversed order %.12f  diff %.2e  %s', [Reversed, Abs(Batched - Reversed),
		IfThen(Abs(Batched - Reversed) <= 1E-10, 'ok', 'FAIL')]));
	if Abs(Batched - Sum) > 1E-10 then
		Inc(Failures);
	if Abs(Batched - Reversed) > 1E-10 then
		Inc(Failures);
end;

// 2. GPU backward vs CPU backward
procedure CheckGPU(const CPU: TGrads; CPULoss: Double);
var
	G: TGrads;
	i: Integer;
	R, GPULoss: Double;
begin
	Log('');
	Log('2. GPU backward (BackwardBatchGPU, float32) vs CPU backward');
	SetGPUMath;
	try
		GPULoss := AnalyticGrads(True, G);
		try
			Log(Format('   loss CPU %.9f  GPU %.9f  diff %.2e', [CPULoss, GPULoss, Abs(CPULoss - GPULoss)]));
			for i := 0 to High(G) do
			begin
				R := RelDiffNorm(G[i], CPU[i]);
				if not (R <= TOL_GPU_REL) then
					Inc(Failures);
				Log(Format('   %-34s rel ||gpu-cpu||/||cpu|| %10.2e  %s', [Model.TrainableTensors[i].Name, R,
					IfThen(R <= TOL_GPU_REL, 'ok', 'FAIL')]));
			end;
		finally
			FreeGrads(G);
		end;
	finally
		SetCPUMath;
	end;
end;

// 3. trainer step (its loss + loss gradient + scaling) vs CPU path; learning rate 0, no clipping
// PerSequence: UseTrueBatch with MicroBatchSize 1, i.e. one backward per sequence, accumulated.
// The CPU reference is recomputed here: a previous trainer step (LR 0) still rounds the masters to
// float32 when the CUDA optimizer is used.
procedure CheckTrainer(PerSequence, GPU: Boolean);
var
	CPU: TGrads;
	CPULoss: Double;
	Trainer: TPascalGPTTrainer;
	TLoss, R, Worst, TolLoss, TolGrad: Double;
	i: Integer;
begin
	Log('');
	Log('3' + IfThen(PerSequence, 'b', IfThen(GPU, 'c', '')) + '. Trainer step (TPascalGPTTrainer.TrainStep, LR 0, no clipping' +
		IfThen(PerSequence, ', UseTrueBatch per-sequence backwards', '') +
		IfThen(GPU, ', UseGPUTraining: GPU loss and backward', '') + ') vs CPU path');
	TolLoss := IfThen(GPU, 1E-6, 1E-9);
	TolGrad := IfThen(GPU, TOL_GPU_REL, TOL_TRAINER_REL);
	CPU := nil;
	TrainCfg.UseTrueBatch := PerSequence;
	TrainCfg.MicroBatchSize := 1;
	TrainCfg.MicroBatchMaxTokens := 0;
	TrainCfg.UseGPUTraining := GPU;
	TrainCfg.GradientClipNorm := 0;
	TrainCfg.LearningRate := 0;
	TrainCfg.WeightDecay := 0;
	Trainer := TPascalGPTTrainer.Create(Model, TrainCfg, TransCfg.MaxSeqLength, TransCfg.EmbedDim,
		TransCfg.NumLayers, TransCfg.NumHeads, Vocab.Size);
	try
		Model.SetLearningRate(0);
		SetCPUMath;
		CPULoss := AnalyticGrads(False, CPU);
		if GPU then
			SetGPUMath;
		TLoss := Trainer.TrainStep(Batch);
		SetCPUMath;
		Log(Format('   loss trainer %.12f  ours %.12f  diff %.2e', [TLoss, CPULoss, Abs(TLoss - CPULoss)]));
		if Abs(TLoss - CPULoss) > TolLoss * Max(1, Abs(CPULoss)) then
		begin
			Log('   loss differs: FAIL');
			Inc(Failures);
		end;
		Worst := 0;
		for i := 0 to High(CPU) do
		begin
			R := RelDiffNorm(Model.TrainableTensors[i].Grad, CPU[i]);
			Worst := Max(Worst, R);
			if not (R <= TolGrad) then
			begin
				Log(Format('   %-34s rel %10.2e  FAIL', [Model.TrainableTensors[i].Name, R]));
				Inc(Failures);
			end;
		end;
		Log(Format('   gradients: worst rel ||trainer-cpu||/||cpu|| = %.2e  %s', [Worst,
			IfThen(Worst <= TolGrad, 'ok', 'FAIL')]));
	finally
		SetCPUMath;
		Trainer.Free;
		FreeGrads(CPU);
	end;
end;

// 4. optimizer: real trainer steps vs an FP64 AdamW reference computed here (moments over 2 steps,
// decoupled weight decay, global-norm clipping, gradient accumulation of two half batches).
const
	// typed: with untyped constants Power(OPT_BETA2, n) picks the Single overload (0.999f -> 6e-6 off)
	OPT_LR: Double = 1E-3;
	OPT_BETA1: Double = 0.9;
	OPT_BETA2: Double = 0.999;
	OPT_EPS: Double = 1E-8;  // PascalGPT.Types EPSILON
	TOL_OPT_REL = 1E-9;      // ||W - Wref|| / ||Wref - W0||, FP64 CPU optimizer
	TOL_OPT_REL_GPU = 1E-4;  // CUDA AdamW kernel: float32 weights and moments

function SnapshotWeights: TGrads;
var
	i: Integer;
begin
	SetLength(Result, Length(Model.TrainableTensors));
	for i := 0 to High(Result) do
		Result[i] := Model.TrainableTensors[i].Weight.Clone;
end;

procedure AddScaled(var Acc: TGrads; const G: TGrads; Scale: Double);
var
	i, x, y: Integer;
begin
	if Acc = nil then
	begin
		SetLength(Acc, Length(G));
		for i := 0 to High(G) do
			Acc[i] := TDoubleMatrix.Create(G[i].Width, G[i].Height, 0);
	end;
	for i := 0 to High(G) do
		for y := 0 to G[i].Height - 1 do
			for x := 0 to G[i].Width - 1 do
				Acc[i][x, y] := Acc[i][x, y] + Scale * G[i][x, y];
end;

// Applies one AdamW step to W (in place) with moments M, V (allocated on first use).
procedure ReferenceAdamW(var W, M, V: TGrads; G: TGrads; StepNo: Integer; WD, ClipNorm: Double);
var
	i, x, y: Integer;
	Norm, Scale, gv, mh, vh: Double;
	Decay: TArray<Double>;
begin
	// decoupled decay on weight matrices only (not biases / LayerNorm)
	SetLength(Decay, Length(G));
	for i := 0 to High(G) do
		Decay[i] := IfThen((G[i].Width > 1) and (G[i].Height > 1), WD, 0);
	Scale := 1;
	if ClipNorm > 0 then
	begin
		Norm := 0;
		for i := 0 to High(G) do
			Norm := Norm + G[i].SumOfSquares;
		Norm := Sqrt(Norm);
		if Norm > ClipNorm then
			Scale := ClipNorm / Norm;
	end;
	if M = nil then
	begin
		SetLength(M, Length(G));
		SetLength(V, Length(G));
		for i := 0 to High(G) do
		begin
			M[i] := TDoubleMatrix.Create(G[i].Width, G[i].Height, 0);
			V[i] := TDoubleMatrix.Create(G[i].Width, G[i].Height, 0);
		end;
	end;
	for i := 0 to High(G) do
		for y := 0 to G[i].Height - 1 do
			for x := 0 to G[i].Width - 1 do
			begin
				gv := G[i][x, y] * Scale;
				M[i][x, y] := OPT_BETA1 * M[i][x, y] + (1 - OPT_BETA1) * gv;
				V[i][x, y] := OPT_BETA2 * V[i][x, y] + (1 - OPT_BETA2) * gv * gv;
				mh := M[i][x, y] / (1 - Power(OPT_BETA1, StepNo));
				vh := V[i][x, y] / (1 - Power(OPT_BETA2, StepNo));
				W[i][x, y] := W[i][x, y] - OPT_LR * (mh / (Sqrt(vh) + OPT_EPS) + Decay[i] * W[i][x, y]);
			end;
end;

// CUDAKernel: same FP64 CPU gradients, but the float32 CUDA AdamW kernel (what GPU training uses)
procedure CheckOptimizer(const Title: string; WD, ClipNorm: Double; Accumulate, CUDAKernel: Boolean);
var
	Trainer: TPascalGPTTrainer;
	W0, WRef, M, V, G, G2, Acc: TGrads;
	StepNo, i, Half: Integer;
	Worst, R, Num, Den: Double;
	A, B, C: TDoubleMatrix;
	x, y: Integer;
	Ok: Boolean;
	H1, H2: TArray<TArray<Integer>>;
	Norm, Tol: Double;
begin
	Log('');
	Log('4. Optimizer: ' + Title);
	TrainCfg.UseTrueBatch := False;
	TrainCfg.UseGPUTraining := False;
	Tol := IfThen(CUDAKernel, TOL_OPT_REL_GPU, TOL_OPT_REL);
	TrainCfg.LearningRate := OPT_LR;
	TrainCfg.WeightDecay := WD;
	TrainCfg.GradientClipNorm := ClipNorm;
	TrainCfg.GradientAccumulationSteps := 1;
	M := nil;
	V := nil;
	WRef := nil;
	Ok := True;
	Half := Length(Batch) div 2;
	H1 := Copy(Batch, 0, Half);
	H2 := Copy(Batch, Half, Length(Batch) - Half);
	Trainer := TPascalGPTTrainer.Create(Model, TrainCfg, TransCfg.MaxSeqLength, TransCfg.EmbedDim,
		TransCfg.NumLayers, TransCfg.NumHeads, Vocab.Size);
	try
		SetCPUMath;
		if CUDAKernel then
			Model.InitializeOptimizer(OPT_LR, WD, True); // replaces the trainer's FP64 optimizer
		for StepNo := 1 to 2 do
		begin
			W0 := SnapshotWeights;
			G := nil;
			G2 := nil;
			Acc := nil;
			try
				// reference gradient at the current weights (same batches the trainer will use)
				if Accumulate then
				begin

					SplitBatch(H1);
					AnalyticGrads(False, G);
					SplitBatch(H2);
					AnalyticGrads(False, G2);
					SplitBatch(Batch);
					AddScaled(Acc, G, 0.5);
					AddScaled(Acc, G2, 0.5); // the trainer averages the accumulated step means
				end
				else
				begin
					AnalyticGrads(False, G);
					AddScaled(Acc, G, 1.0);
				end;
				if ClipNorm > 0 then
				begin
					Norm := 0;
					for i := 0 to High(Acc) do
						Norm := Norm + Acc[i].SumOfSquares;
					Log(Format('   step %d: gradient norm %.4f, clip %.4f', [StepNo, Sqrt(Norm), ClipNorm]));
				end;
				if WRef = nil then
				begin
					SetLength(WRef, Length(W0));
					for i := 0 to High(W0) do
						WRef[i] := W0[i].Clone;
				end;
				ReferenceAdamW(WRef, M, V, Acc, StepNo, WD, ClipNorm);

				if Accumulate then
				begin
					Trainer.TrainStepInternal(H1, True, False, 1);
					Trainer.TrainStepInternal(H2, False, True, 2);
				end
				else
					Trainer.TrainStep(Batch);

				Worst := 0;
				for i := 0 to High(W0) do
				begin
					A := Model.TrainableTensors[i].Weight;
					B := WRef[i];
					C := W0[i];
					Num := 0;
					Den := 0;
					for y := 0 to A.Height - 1 do
						for x := 0 to A.Width - 1 do
						begin
							Num := Num + Sqr(A[x, y] - B[x, y]);
							Den := Den + Sqr(B[x, y] - C[x, y]);
						end;
					R := Sqrt(Num / Max(Den, 1E-300));
					if R > Tol then
					begin
						Ok := False;
						Log(Format('   step %d %-34s rel %10.2e  FAIL', [StepNo, Model.TrainableTensors[i].Name, R]));
					end;
					Worst := Max(Worst, R);
				end;
				Log(Format('   step %d: worst rel ||W - Wref|| / ||Wref - W0|| = %.2e  %s', [StepNo, Worst,
					IfThen(Worst <= Tol, 'ok', 'FAIL')]));
				// continue the reference from the trainer's weights so step 2 tests the moments, not drift
				for i := 0 to High(WRef) do
					WRef[i].Assign(Model.TrainableTensors[i].Weight);
			finally
				FreeGrads(W0);
				FreeGrads(G);
				FreeGrads(G2);
				FreeGrads(Acc);
			end;
		end;
	finally
		Trainer.Free;
		SetCPUMath;
		FreeGrads(WRef);
		FreeGrads(M);
		FreeGrads(V);
	end;
	if not Ok then
		Inc(Failures);
end;

// 4c. clipping directly (Adam is scale-invariant, so the step checks above barely see it)
procedure CheckClipping;
var
	G: TGrads;
	i, x, y: Integer;
	Norm, Clip, After, Worst: Double;
begin
	Log('');
	Log('4c. Global-norm clipping (TPascalGPTModel.ClipGradientsL2)');
	SetCPUMath;
	AnalyticGrads(False, G);
	try
		Norm := 0;
		for i := 0 to High(G) do
			Norm := Norm + G[i].SumOfSquares;
		Norm := Sqrt(Norm);
		Clip := Norm / 4;
		Model.ClipGradientsL2(Clip);
		After := Model.GetGlobalGradL2Norm;
		Worst := 0;
		for i := 0 to High(G) do
			for y := 0 to G[i].Height - 1 do
				for x := 0 to G[i].Width - 1 do
					Worst := Max(Worst, Abs(Model.TrainableTensors[i].Grad[x, y] - G[i][x, y] * Clip / Norm));
		Log(Format('   norm %.6f -> %.6f (limit %.6f); worst element vs g*limit/norm %.2e  %s', [Norm, After, Clip,
			Worst, IfThen((Abs(After - Clip) <= 1E-12 * Norm) and (Worst <= 1E-15 * Norm + 1E-300), 'ok', 'FAIL')]));
		if not ((Abs(After - Clip) <= 1E-12 * Norm) and (Worst <= 1E-15 * Norm + 1E-300)) then
			Inc(Failures);
	finally
		FreeGrads(G);
	end;
end;

// S18: ZeroGradients must clear every gradient even before a trainer has created the optimizer
procedure CheckZeroGradients;
var
	G: TGrads;
	Worst: Double;
begin
	Log('');
	Log('4d. TPascalGPTModel.ZeroGradients (fresh model, no optimizer)');
	AnalyticGrads(False, G);
	FreeGrads(G);
	Model.ZeroGradients;
	Worst := 0;
	for var T in Model.TrainableTensors do
		for var y := 0 to T.Grad.Height - 1 do
			for var x := 0 to T.Grad.Width - 1 do
				Worst := Max(Worst, Abs(T.Grad[x, y]));
	Log(Format('   largest gradient left: %.2e  %s', [Worst, IfThen(Worst = 0, 'ok', 'FAIL')]));
	if Worst <> 0 then
		Inc(Failures);
end;

// SaveSafetensors -> LoadSafetensors into a new model must give the same network (up to float32 rounding
// of the exported weights). This is how the runner, finetuner and embedder demos load a trained model.
procedure CheckSaveLoad;
var
	FileName: string;
	Loaded: TPascalGPTModel;
	LA, LB: TDoubleMatrix;
	LossA, LossB, Worst, Scale: Double;
begin
	Log('');
	Log('4e. SaveSafetensors -> LoadSafetensors into a new model (float32 file)');
	SetCPUMath;
	FileName := TPath.Combine(TPascalGPTStorage.CacheDir, 'gradcheck_roundtrip.safetensors');
	Model.SaveSafetensors(FileName);
	Loaded := TPascalGPTModel.Create(TransCfg, EmbCfg, Vocab, nil);
	try
		Loaded.SetDropoutRate(0.0);
		Loaded.SetBatchIsolationEnabled(True);
		Loaded.LoadSafetensors(FileName);
		SetCPUMath;
		LA := Model.ForwardBatchForTraining(Inputs);
		Model.ClearTrainingBatch;
		LB := Loaded.ForwardBatchForTraining(Inputs);
		Loaded.ClearTrainingBatch;
		try
			LossA := CrossEntropy(LA, FlatTargets, nil);
			LossB := CrossEntropy(LB, FlatTargets, nil);
			Worst := 0;
			Scale := 0;
			for var y := 0 to LA.Height - 1 do
				for var x := 0 to LA.Width - 1 do
				begin
					Worst := Max(Worst, Abs(LA[x, y] - LB[x, y]));
					Scale := Max(Scale, Abs(LA[x, y]));
				end;
			// float32 weights: ~1e-7 relative per weight; FP16 anywhere on the path would show ~1e-3
			Log(Format('   loss %.9f -> %.9f; worst logit diff %.2e (largest logit %.2f)  %s',
				[LossA, LossB, Worst, Scale, IfThen(Worst <= 1E-5 * Max(1, Scale), 'ok', 'FAIL')]));
			if Worst > 1E-5 * Max(1, Scale) then
				Inc(Failures);
		finally
			LA.Free;
			LB.Free;
		end;
	finally
		Loaded.Free;
		TFile.Delete(FileName);
	end;
end;

var
	CPUGrads: TGrads;
	CPULoss: Double;
	HasCUDA: Boolean;
	i: Integer;

begin
	try
		NumLayers := 2;
		SeqLens := [7, 5, 9];
		UseCPUOnly := False;
		ComponentChecks := False;
		i := 1;
		while i <= ParamCount do
		begin
			if SameText(ParamStr(i), '-cpu') then
				UseCPUOnly := True
			else if SameText(ParamStr(i), '-components') then
				ComponentChecks := True
			else if SameText(ParamStr(i), '-lens') and (i < ParamCount) then
			begin
				SeqLens := nil;
				for var Part in ParamStr(i + 1).Split([',']) do
					SeqLens := SeqLens + [StrToInt(Part)];
				Inc(i);
			end
			else if SameText(ParamStr(i), '-layers') and (i < ParamCount) then
			begin
				NumLayers := StrToIntDef(ParamStr(i + 1), 2);
				Inc(i);
			end;
			Inc(i);
		end;

		RandSeed := 12345;
		Failures := 0;
		// keep the tiny vocabulary's DBs away from any model cache
		TPascalGPTStorage.SetCacheDir(TPath.Combine(GetCurrentDir, 'gradcheck_cache'));
		HasCUDA := InitCUDA and not UseCPUOnly; // the math dispatcher needs CUDA initialised even for -cpu

		CreateModel;
		try
			SetCPUMath;
			PerturbWeights;
			BuildBatch;
			Log(Format('Model: vocab %d, embed %d, heads %d, hidden %d, layers %d; %d sequence(s), %d logit rows',
				[Vocab.Size, TransCfg.EmbedDim, TransCfg.NumHeads, TransCfg.HiddenDim, TransCfg.NumLayers,
				Length(SeqLens), Length(FlatTargets)]));

			if Length(SeqLens) > 1 then
				CheckIsolation;
			CPULoss := AnalyticGrads(False, CPUGrads);
			try
				Log(Format('Loss (CPU, FP64): %.12f', [CPULoss]));
				CheckFiniteDifferences(CPUGrads);
				if ComponentChecks then
					CheckComponents(Length(FlatTargets) div Length(SeqLens));
				if HasCUDA then
					CheckGPU(CPUGrads, CPULoss)
				else
					Log(sLineBreak + '2. GPU check skipped (' + IfThen(UseCPUOnly, '-cpu', 'CUDA not available') + ')');
				// last: with CUDA the optimizer runs on the GPU and rounds the masters to float32
				CheckTrainer(False, False);
				if Length(SeqLens) > 1 then
					CheckTrainer(True, False);
				if HasCUDA then
					CheckTrainer(False, True);
				CheckClipping;
				CheckZeroGradients;
				CheckSaveLoad;
				// last: these change the weights
				CheckOptimizer('AdamW (CPU, FP64), weight decay 0.1, 2 steps', 0.1, 0, False, False);
				CheckOptimizer('Adam (CPU), no weight decay, clipping at 0.1, 2 steps', 0, 0.1, False, False);
				if Length(SeqLens) > 1 then
					CheckOptimizer('gradient accumulation of two half batches (CPU), weight decay 0.01', 0.01, 0, True, False);
				if HasCUDA then
					CheckOptimizer('AdamW CUDA kernel (float32, used by GPU training), weight decay 0.1, 2 steps', 0.1, 0, False, True);
			finally
				FreeGrads(CPUGrads);
			end;
		finally
			Model.Free;
			Vocab.Free;
		end;

		Log('');
		if Failures = 0 then
			Log('GRADCHECK: PASS')
		else
			Log(Format('GRADCHECK: FAIL (%d checks)', [Failures]));
		ExitCode := IfThen(Failures = 0, 0, 1);
	except
		on E: Exception do
		begin
			Writeln('GRADCHECK: ERROR ', E.ClassName, ': ', E.Message);
			ExitCode := 2;
		end;
	end;
end.
