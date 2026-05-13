{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	
	Instructor unit for PascalGPT - Specialized training loop for instruction tuning

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)
 =============================================================================== }

unit PascalGPT.Instructor;

interface

uses
	System.SysUtils,
	System.Classes,
	System.Math,
	System.Diagnostics,
	DateUtils,
	Matrix,
	PascalGPT.CUDA,
	PascalGPT.CUDA.Math,
	PascalGPT.Types,
	PascalGPT.Helpers,
	PascalGPT.Model,
	PascalGPT.Training.Logger,
	PascalGPT.Training; // Re-use TTrainingCallbacks, TTrainingMetrics, etc. 

type
	TPascalGPTInstructor = class
	private
		FModel: TPascalGPTModel;
		FConfig: TTrainingConfig;
		FFullLogLevel: Boolean;
		FCallbacks: TTrainingCallbacks;
		FCurrentLR: Double;
		FCurrentDropout: Double;
		FLastGradNorm: Double;
		FLastGradNormPreClip: Double;
		Logger: TStringList;
		FStopwatch: TStopwatch;
		FTotalStopwatch: TStopwatch;
		FTrainingLogger: TTrainingLogger;
		FStepStopwatch: TStopwatch;
		
		function ComputeLoss(Logits: TDoubleMatrix; Targets: TArray<Integer>): Double;
		function ComputeLossGradient(Logits: TDoubleMatrix; Targets: TArray<Integer>): TDoubleMatrix;
		procedure ClipGradients(MaxNorm: Double);
		procedure UpdateWeights;
		procedure SetFullLog(Value: Boolean);
	public
		constructor Create(AModel: TPascalGPTModel; AConfig: TTrainingConfig);
		destructor Destroy; override;

		procedure AddToLog(const AText: string; Display: Boolean = true);
		
		// Main instructor loop - takes explicit Inputs and Targets
		procedure Train(const Inputs, Targets: TArray<TArray<Integer>>);
		
		// Single instruction tuning step
		function TrainStep(const InputBatch, TargetBatch: TArray<TArray<Integer>>): Double;
		
		property Callbacks: TTrainingCallbacks read FCallbacks write FCallbacks;
		property FullLog: Boolean read FFullLogLevel write SetFullLog;
	end;

implementation

function GetEpochConfig(const TrainingConfig: TTrainingConfig; CurrentEpoch: Integer): TEpochSettings;
var
	i, BestEpoch: Integer;
	Setting: TEpochSettings;
begin
	Result.Epoch := 0;
	Result.LearningRate := TrainingConfig.LearningRate;
	Result.WeightDecay := TrainingConfig.WeightDecay;
	Result.DropoutRate := TrainingConfig.DropoutRate;

	BestEpoch := -1;
	for i := 0 to Length(TrainingConfig.EpochSettings) - 1 do
	begin
		Setting := TrainingConfig.EpochSettings[i];
		if (Setting.Epoch <= CurrentEpoch) and (Setting.Epoch >= BestEpoch) then
		begin
			Result := Setting;
			BestEpoch := Setting.Epoch;
		end;
	end;
end;

function LogSumExpRow(const Row: TDoubleMatrix): Double;
var
	MaxVal, Sum: Double;
	i: Integer;
	P: PDouble;
begin
	MaxVal := Row.Max;
	Sum := 0.0;
	P := Row.StartElement;
	for i := 0 to Row.Width * Row.Height - 1 do
	begin
		Sum := Sum + Exp(P^ - MaxVal);
		Inc(P);
	end;
	Result := Ln(Sum) + MaxVal;
end;

function OneHotMinusSoftmaxRow(const Row: TDoubleMatrix; TargetID: Integer): TDoubleMatrix;
var
	j: Integer;
	logZ, prob: Double;
begin
	Result := TDoubleMatrix.Create(Row.Width, 1);
	logZ := LogSumExpRow(Row);
	for j := 0 to Row.Width - 1 do
	begin
		prob := Exp(Row[j, 0] - logZ); 
		Result[j, 0] := prob - Ord(j = TargetID);
	end;
end;

constructor TPascalGPTInstructor.Create(AModel: TPascalGPTModel; AConfig: TTrainingConfig);
var
	DefaultSettings: TEpochSettings;
begin
	inherited Create;
	FModel := AModel;
	FConfig := AConfig;
	SetFullLog(False);
	Logger := FConfig.Logger;
	FStopwatch := TStopwatch.Create;

	DefaultSettings := GetEpochConfig(FConfig, 0);
	FCurrentLR := DefaultSettings.LearningRate;
	FCurrentDropout := DefaultSettings.DropoutRate;
	FLastGradNorm := 0.0;
	
	FModel.SetBatchIsolationEnabled(FConfig.IsolateBatchAttention);
	FModel.InitializeOptimizer(FCurrentLR, DefaultSettings.WeightDecay, DefaultSettings.WeightDecay > 0);

	FTrainingLogger := nil;
	FStepStopwatch := TStopwatch.Create;
	FTotalStopwatch := TStopwatch.Create;
end;

procedure TPascalGPTInstructor.SetFullLog(Value: Boolean);
begin
	FFullLogLevel := Value;
	if Assigned(FModel) then
		FModel.FullLog := Value;
end;

destructor TPascalGPTInstructor.Destroy;
begin
	if Assigned(FTrainingLogger) then
		FTrainingLogger.Free;
	inherited;
end;

function TPascalGPTInstructor.ComputeLoss(Logits: TDoubleMatrix; Targets: TArray<Integer>): Double;
var
	t, y, NumTokens, ValidTokens: Integer;
	Row: TDoubleMatrix;
	logZ: Double;
begin
	Result := 0.0;
	ValidTokens := 0;
	NumTokens := Length(Targets);
	for t := 0 to NumTokens - 1 do
	begin
		y := Targets[t];
		if y = IGNORE_INDEX then
			Continue;
			
		Inc(ValidTokens);
		Row := Logits.GetRow(t); // 1×V
		try
			logZ := LogSumExpRow(Row);
			Result := Result + (logZ - Row[y, 0]); // -log softmax_y
		finally
			Row.Free;
		end;
	end;
	Result := Result / Max(1, ValidTokens);
end;

function TPascalGPTInstructor.ComputeLossGradient(Logits: TDoubleMatrix; Targets: TArray<Integer>): TDoubleMatrix;
var
	t, NumTokens, ValidTokens: Integer;
	Row, GradRow: TDoubleMatrix;
	Scale: Double;
begin
	NumTokens := Length(Targets);
	
	ValidTokens := 0;
	for t := 0 to NumTokens - 1 do
		if Targets[t] <> IGNORE_INDEX then
			Inc(ValidTokens);
			
	Result := TDoubleMatrix.Create(Logits.Width, Logits.Height);
	Scale := 1.0 / Max(1, ValidTokens);

	for t := 0 to NumTokens - 1 do
	begin
		if Targets[t] = IGNORE_INDEX then
			Continue; 
			
		Row := Logits.GetRow(t); 
		try
			GradRow := OneHotMinusSoftmaxRow(Row, Targets[t]);
			try
				for var j := 0 to GradRow.Width - 1 do
					Result[j, t] := GradRow[j, 0] * Scale;
			finally
				GradRow.Free;
			end;
		finally
			Row.Free;
		end;
	end;
end;

procedure TPascalGPTInstructor.ClipGradients(MaxNorm: Double);
begin
	FModel.ClipGradientsL2(MaxNorm);
end;

procedure TPascalGPTInstructor.UpdateWeights;
begin
	FModel.UpdateWeights;
end;

procedure TPascalGPTInstructor.AddToLog(const AText: string; Display: Boolean);
begin
	if Assigned(Logger) then
		Logger.Add(AText);
	if Display then
		Writeln(AText);
end;

procedure TPascalGPTInstructor.Train(const Inputs, Targets: TArray<TArray<Integer>>);
var
	Epoch, BatchIdx, NumBatches, NumSamples: Integer;
	StartIdx, CurrentBatchSize: Integer;
	BatchInputs, BatchTargets: TArray<TArray<Integer>>;
	Loss, EpochLoss, EMA, EMAGlobal: Double;
	BatchesSeen: Integer;
	CurrentEpochConfig: TEpochSettings;
	EmaAlpha: Double;
	TrainingInterrupted: Boolean;
begin
	NumSamples := Length(Inputs);
	if NumSamples = 0 then
		raise Exception.Create('No training data available');

	if FConfig.UseGPUTraining and (not TCUDAContext.IsCUDAAvailable) then
	begin
		AddToLog('[GPU Training] Requested but CUDA not available. Falling back to CPU.');
		FConfig.UseGPUTraining := False;
	end;

	FModel.SetUseGPU(FConfig.UseGPUTraining and TCUDAContext.IsCUDAAvailable);
	NumBatches := (NumSamples + FConfig.BatchSize - 1) div FConfig.BatchSize;

	EmaAlpha := 2.0 / (20 + 1.0); 
	EMAGlobal := 0.0; 

	if FConfig.UseGPUTraining and FModel.CanFitWeightsInGPU(0.2) then 
	begin
		if TCUDAContext.IsCUDAAvailable then
		begin
			TCUDAMath.MemoryPool.ReleaseAllUnprotected;
			TCUDAMath.ClearGPUCache;
			for var i := 0 to High(FModel.TrainableTensors) do
			begin
				if FModel.TrainableTensors[i].IsOnGPU then
				begin
					TCUDAMath.MemoryPool.UnprotectBuffer(FModel.TrainableTensors[i].d_Weight);
					TCUDAMath.MemoryPool.ReleaseBuffer(FModel.TrainableTensors[i].d_Weight);
					FModel.TrainableTensors[i].d_Weight := 0;
					FModel.TrainableTensors[i].IsOnGPU := False;
				end;
			end;
		end;
		FModel.UploadWeightsToGPU;
	end;

	TrainingInterrupted := false;
	FTotalStopwatch.Reset;
	FTotalStopwatch.Start;

	for Epoch := 1 to FConfig.Epochs do
	begin
		CurrentEpochConfig := GetEpochConfig(FConfig, Epoch);
		AddToLog(TimeToStr(Now) + Format('> Epoch %d - Instruct Tuning LR: %.6f', [Epoch, CurrentEpochConfig.LearningRate]));

		FCurrentLR := CurrentEpochConfig.LearningRate;
		FModel.SetLearningRate(FCurrentLR);
		FModel.SetWeightDecay(CurrentEpochConfig.WeightDecay);
		FModel.SetDropoutRate(CurrentEpochConfig.DropoutRate);

		if Assigned(FCallbacks.OnEpochStart) then
			FCallbacks.OnEpochStart(Epoch);

		EpochLoss := 0.0;
		BatchesSeen := 0;
		FStopwatch.Reset;
		FStopwatch.Start;

		for BatchIdx := 0 to NumBatches - 1 do
		begin
			StartIdx := BatchIdx * FConfig.BatchSize;
			if StartIdx >= NumSamples then Break;

			CurrentBatchSize := NumSamples - StartIdx;
			if CurrentBatchSize > FConfig.BatchSize then
				CurrentBatchSize := FConfig.BatchSize;

			BatchInputs := Copy(Inputs, StartIdx, CurrentBatchSize);
			BatchTargets := Copy(Targets, StartIdx, CurrentBatchSize);

			Inc(BatchesSeen);
			FStepStopwatch.Reset;
			FStepStopwatch.Start;

			// *************** TRAIN STEP *************** //
			Loss := TrainStep(BatchInputs, BatchTargets);

			FStepStopwatch.Stop;

			if Assigned(FCallbacks.ShouldStop) and FCallbacks.ShouldStop() then
			begin
				TrainingInterrupted := true;
				Break; 
			end;

			EpochLoss := EpochLoss + Loss;

			if BatchesSeen = 1 then EMA := Loss
			else EMA := EmaAlpha * Loss + (1.0 - EmaAlpha) * EMA;

			if (Epoch = 1) and (BatchesSeen = 1) then EMAGlobal := Loss
			else EMAGlobal := EmaAlpha * Loss + (1.0 - EmaAlpha) * EMAGlobal;

			AddToLog(TimeToStr(Now) + Format('> Epoch %d: ** Step %d/%d | instructor loss=%.4f | avg=%.4f | EMA=%.4f',
				 [Epoch, BatchesSeen, NumBatches, Loss, (EpochLoss / BatchesSeen), EMA]));

			if (FConfig.CacheClearEveryNSteps > 0) and (BatchesSeen mod FConfig.CacheClearEveryNSteps = 0) then
				FModel.TempClearAllCaches;

			if TCUDAContext.IsCUDAAvailable then
				TCUDAMath.ClearMemoryPool;
		end;

		FStopwatch.Stop;
		if TrainingInterrupted then Break;

		if BatchesSeen > 0 then EpochLoss := EpochLoss / BatchesSeen;
		FModel.TempClearAllCaches;

		AddToLog(Format('Epoch %2d/%d | Tuning xent=%.4f | lr=%.3e | t=%s', 
			[Epoch, FConfig.Epochs, EpochLoss, FCurrentLR, FormatDuration(FStopwatch.Elapsed.TotalSeconds)]));

		if Assigned(FCallbacks.OnEpochEnd) then
			FCallbacks.OnEpochEnd(Epoch, EpochLoss);

		if FConfig.LRDecayRate < 1.0 then
			FCurrentLR := FCurrentLR * FConfig.LRDecayRate;
	end; 
end;

function TPascalGPTInstructor.TrainStep(const InputBatch, TargetBatch: TArray<TArray<Integer>>): Double;
var
	Output: TDoubleMatrix;
	LossGrad: TDoubleMatrix;
	i, N, TotalValidTokens: Integer;
	Inputs, Targets: TArray<Integer>;
	SeqLoss: Double;
	Scale: Double;
	UseGPUDeviceLoss: Boolean;
	LossVal: Double;
	d_Logits, d_Grad: TDeviceMatrix;
begin
	FModel.ZeroGradients;
	Result := 0.0;
	TotalValidTokens := 0;

	// Count strictly VALID tokens (where target is not IGNORE_INDEX)
	for i := 0 to High(TargetBatch) do
	begin
		for var tIdx := 0 to High(TargetBatch[i]) do
			if TargetBatch[i][tIdx] <> IGNORE_INDEX then
				Inc(TotalValidTokens);
	end;

	if TotalValidTokens = 0 then Exit;

	UseGPUDeviceLoss := FConfig.UseGPUTraining and FConfig.UseGPULoss and TCUDAContext.IsCUDAAvailable;

	// Per-sequence evaluation (Explicit pairing without N-1 shifting)
	for i := 0 to High(InputBatch) do
	begin
		Inputs := InputBatch[i];
		Targets := TargetBatch[i];
		N := Length(Inputs);
		if N = 0 then Continue;

		// Calculate valid tokens in THIS sequence
		var SeqValidTokens := 0;
		for var tIdx := 0 to High(Targets) do
			if Targets[tIdx] <> IGNORE_INDEX then
				Inc(SeqValidTokens);

		if SeqValidTokens = 0 then Continue;

		if UseGPUDeviceLoss then
		begin
			LossVal := 0;
			d_Logits := TDeviceMatrix.Empty;
			d_Grad := TDeviceMatrix.Empty;
			if FModel.ForwardBatchForTrainingGPUDevice(TArray<TArray<Integer>>.Create(Inputs), d_Logits) then
			begin
				if TCUDAMath.CrossEntropyLossGradGPU(d_Logits, Targets, d_Grad, LossVal) then
				begin
					Result := Result + (LossVal * SeqValidTokens);
					Scale := SeqValidTokens / TotalValidTokens;
					if Scale <> 1.0 then
						TCUDAMath.ScaleInplaceGPU64(d_Grad.d_Ptr, Int64(Length(Targets)) * Int64(d_Grad.Width), Single(Scale));
					
					FModel.BackwardBatchGPUDevice(d_Grad);
				end;
				if d_Grad.IsValid then TCUDAMath.FreeDeviceMatrix(d_Grad);
			end;
			if d_Logits.IsValid then
				TCUDAMath.FreeDeviceMatrix(d_Logits);
		end
		else
		begin
			if FConfig.UseGPUTraining and TCUDAContext.IsCUDAAvailable then
				Output := FModel.ForwardBatchForTrainingGPU(TArray<TArray<Integer>>.Create(Inputs))
			else
				Output := FModel.ForwardBatchForTraining(TArray<TArray<Integer>>.Create(Inputs));
			try
				SeqLoss := ComputeLoss(Output, Targets);
				Result := Result + (SeqLoss * SeqValidTokens);

				LossGrad := ComputeLossGradient(Output, Targets);
				try
					Scale := SeqValidTokens / TotalValidTokens;
					LossGrad.ScaleInPlace(Scale);
					
					if FConfig.UseGPUTraining and TCUDAContext.IsCUDAAvailable then
						FModel.BackwardBatchGPU(LossGrad)
					else
						FModel.BackwardBatch(LossGrad);
				finally
					LossGrad.Free;
				end;
			finally
				Output.Free;
			end;
		end;

		FModel.ClearTrainingBatch;
	end;

	Result := Result / TotalValidTokens;
	
	FLastGradNormPreClip := FModel.GetGlobalGradL2Norm;
	if FConfig.GradientClipNorm > 0 then
		ClipGradients(FConfig.GradientClipNorm);
	FLastGradNorm := FModel.GetGlobalGradL2Norm;
	
	UpdateWeights;
	FModel.TempClearAllCaches;
end;

end.
