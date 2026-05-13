{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	Training Logger - JSONL format with periodic flushing

	# PascalGPT.Training.Logger v1.0  API: 2025-12-30

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)
	=============================================================================== }
{$IFDEF DEBUG}
{$R+}
{$Q+}
{$C+}
{$O-}
{$ELSE}
{$R-}
{$Q-}
{$C-}
{$O+}
{$INLINE ON}
{$ENDIF}
unit PascalGPT.Training.Logger;

interface

uses
	System.SysUtils,
	System.DateUtils,
	System.IOUtils,
	PascalGPT.Types;

type
	TTrainingLogger = class
	private
		FLogFile: TextFile;
		FFileName: string;
		FFinalFileName: string;
		FFlushInterval: Integer;
		FStepsSinceFlush: Integer;
		FIsOpen: Boolean;

		procedure Flush;
	public
		constructor Create(const FileName: string; FlushInterval: Integer = 10);
		destructor Destroy; override;

		procedure LogMetadata(const Config: TTrainingConfig; VocabSize, EmbedDim, NumLayers,
			NumHeads, MaxSeqLength: Integer);
		procedure LogStepEx(Epoch, Step, TotalSteps: Integer; BatchLoss, AvgLoss, EMA, EMAGlobal, GradNorm,
			GradNormPreClip: Double; Tokens: Integer; TimeMs: Int64; DidStep: Boolean; AccumStep, AccumSteps: Integer;
			LearningRate: Double);
		procedure LogStep(Epoch, Step, TotalSteps: Integer; BatchLoss, AvgLoss, EMA, EMAGlobal, GradNorm, GradNormPreClip: Double;
			Tokens: Integer; TimeMs: Int64);
		procedure LogEpochEnd(Epoch: Integer; TrainLoss, ValLoss, TrainPpl, ValPpl: Double;
			DurationSec: Double);
		procedure LogTrainingEnd(TotalDurationSec: Double; const Reason: string);
		procedure FinalizeLog;

		property FlushInterval: Integer read FFlushInterval write FFlushInterval;
		property FileName: string read FFileName;
		property IsOpen: Boolean read FIsOpen;
	end;

implementation

{ TTrainingLogger }

constructor TTrainingLogger.Create(const FileName: string; FlushInterval: Integer);
var
	LogDir: string;
begin
	inherited Create;
	FFinalFileName := FileName;
	FFlushInterval := FlushInterval;
	FStepsSinceFlush := 0;
	FIsOpen := False;

	// Use processing.jsonl in the same directory as the final file
	LogDir := ExtractFilePath(FileName);
	FFileName := LogDir + 'processing.jsonl';

	try
		AssignFile(FLogFile, FFileName);
		Rewrite(FLogFile);
		FIsOpen := True;
		WriteLn(Format('[Logger] Training log created: %s', [FFileName]));
		WriteLn(Format('[Logger] Will rename to: %s on completion', [FFinalFileName]));
	except
		on E: Exception do
		begin
			FIsOpen := False;
			raise Exception.CreateFmt('Failed to create training log file "%s": %s', [FFileName, E.Message]);
		end;
	end;
end;

destructor TTrainingLogger.Destroy;
begin
	if FIsOpen then
	begin
		Flush;
		CloseFile(FLogFile);
		FIsOpen := False;
	end;
	inherited;
end;

procedure TTrainingLogger.Flush;
begin
	if FIsOpen then
	begin
		// Force write to disk by flushing the buffer
		System.Flush(FLogFile);
		FStepsSinceFlush := 0;
	end;
end;

procedure TTrainingLogger.LogMetadata(const Config: TTrainingConfig; VocabSize, EmbedDim,
	NumLayers, NumHeads, MaxSeqLength: Integer);
var
	Line: string;
	Timestamp: string;
	EarlyStopEnabled, RestoreBest: string;
begin
	if not FIsOpen then
		Exit;

	Timestamp := FormatDateTime('yyyy-mm-dd"T"hh:nn:ss', Now);
	
	// Convert boolean to lowercase string for JSON
	if Config.EarlyStopping.Enabled then
		EarlyStopEnabled := 'true'
	else
		EarlyStopEnabled := 'false';
		
	if Config.EarlyStopping.RestoreBestWeights then
		RestoreBest := 'true'
	else
		RestoreBest := 'false';

	Line := Format('{"type":"meta","dataset":"%s","vocab_size":%d,"embed_dim":%d,"num_layers":%d,' +
		'"num_heads":%d,"max_seq_len":%d,"lr":%.6f,"weight_decay":%.6f,"dropout":%.6f,' +
		'"batch_size":%d,"epochs":%d,"grad_clip":%.1f,' +
		'"early_stopping":{"enabled":%s,"monitor":"%s","mode":"%s","min_delta":%.4f,' +
		'"patience":%d,"min_epochs":%d,"restore_best":%s},' +
		'"timestamp":"%s"}',
		[Config.DatasetName, VocabSize, EmbedDim, NumLayers, NumHeads,
		MaxSeqLength, Config.LearningRate, Config.WeightDecay, Config.DropoutRate,
		Config.BatchSize, Config.Epochs, Config.GradientClipNorm,
		EarlyStopEnabled, Config.EarlyStopping.Monitor, Config.EarlyStopping.Mode,
		Config.EarlyStopping.MinDelta, Config.EarlyStopping.Patience, 
		Config.EarlyStopping.MinEpochs, RestoreBest, Timestamp]);

	WriteLn(FLogFile, Line);
	Flush; // Always flush metadata immediately
end;

procedure TTrainingLogger.LogStep(Epoch, Step, TotalSteps: Integer; BatchLoss, AvgLoss, EMA, EMAGlobal,
	GradNorm, GradNormPreClip: Double; Tokens: Integer; TimeMs: Int64);
begin
	// Backwards-compatible wrapper (assume every step performed an optimizer step).
	LogStepEx(Epoch, Step, TotalSteps, BatchLoss, AvgLoss, EMA, EMAGlobal, GradNorm, GradNormPreClip, Tokens, TimeMs,
		True, 1, 1, -1.0);
end;

procedure TTrainingLogger.LogStepEx(Epoch, Step, TotalSteps: Integer; BatchLoss, AvgLoss, EMA, EMAGlobal, GradNorm,
	GradNormPreClip: Double; Tokens: Integer; TimeMs: Int64; DidStep: Boolean; AccumStep, AccumSteps: Integer;
	LearningRate: Double);
var
	Line: string;
	TokensPerSec: Double;
	DidStepStr: string;
	LRJson: string;
begin
	if not FIsOpen then
		Exit;

	if TimeMs > 0 then
		TokensPerSec := Tokens / (TimeMs / 1000.0)
	else
		TokensPerSec := 0.0;

	if DidStep then
		DidStepStr := 'true'
	else
		DidStepStr := 'false';

	// JSON does not allow NaN/Infinity; encode unknown LR as null.
	if LearningRate < 0 then
		LRJson := 'null'
	else
		LRJson := Format('%.6e', [LearningRate]);

	Line := Format('{"type":"step","epoch":%d,"step":%d,"total_steps":%d,"batch_loss":%.4f,' +
		'"avg_loss":%.4f,"ema":%.4f,"ema_global":%.4f,"grad_norm":%.4f,"grad_norm_preclip":%.4f,' +
		'"did_step":%s,"accum_step":%d,"accum_steps":%d,"lr":%s,' +
		'"tokens":%d,"time_ms":%d,"tokens_per_sec":%.1f}',
		[Epoch, Step, TotalSteps, BatchLoss, AvgLoss, EMA, EMAGlobal, GradNorm, GradNormPreClip,
		DidStepStr, AccumStep, AccumSteps, LRJson,
		Tokens, TimeMs, TokensPerSec]);

	WriteLn(FLogFile, Line);
	Inc(FStepsSinceFlush);

	// Periodic flush
	if FStepsSinceFlush >= FFlushInterval then
		Flush;
end;

procedure TTrainingLogger.LogEpochEnd(Epoch: Integer; TrainLoss, ValLoss, TrainPpl, ValPpl,
	DurationSec: Double);
var
	Line: string;
begin
	if not FIsOpen then
		Exit;

	Line := Format('{"type":"epoch_end","epoch":%d,"train_loss":%.4f,"val_loss":%.4f,' +
		'"train_ppl":%.2f,"val_ppl":%.2f,"duration_sec":%.1f}',
		[Epoch, TrainLoss, ValLoss, TrainPpl, ValPpl, DurationSec]);

	WriteLn(FLogFile, Line);
	Flush; // Always flush at epoch end
end;

procedure TTrainingLogger.LogTrainingEnd(TotalDurationSec: Double; const Reason: string);
var
	Line: string;
	Timestamp: string;
begin
	if not FIsOpen then
		Exit;

	Timestamp := FormatDateTime('yyyy-mm-dd"T"hh:nn:ss', Now);

	Line := Format('{"type":"training_end","total_duration_sec":%.1f,"reason":"%s","timestamp":"%s"}',
		[TotalDurationSec, Reason, Timestamp]);

	WriteLn(FLogFile, Line);
	Flush; // Always flush at training end
end;

procedure TTrainingLogger.FinalizeLog;
begin
	if not FIsOpen then
		Exit;

	// Close the current file
	Flush;
	CloseFile(FLogFile);
	FIsOpen := False;

	// Copy processing.jsonl to final filename (keep processing.jsonl for dashboards)
	try
		TFile.Copy(FFileName, FFinalFileName, True);
		WriteLn(Format('[Logger] Log finalized (copied): %s', [FFinalFileName]));
	except
		on E: Exception do
			WriteLn(Format('[Logger] Warning: Failed to copy log file: %s', [E.Message]));
	end;
end;

end.
