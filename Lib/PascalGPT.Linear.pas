{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	Fully Connected or Dense layer / Linear computation unit for PascalGPT

	# PascalGPT.Linear                                                 4

	Author: Magno Lima  v0.11.3  API: 2026-01-06
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(rows, cols). Source:	https://github.com/mikerabat/mrmath/wiki
	=============================================================================== }
// More comments these directives can be found in PascalGPT.FP16Matrix
{$IFDEF DEBUG}
// Safety first during development
{$R+}
{$Q+}
{$C+}
{$O-} // or {$O+} if debugging optimized code
{$ELSE}
// Maximum performance in release
{$R-}           // Disable range checking
{$Q-}           // Disable integer overflow checking
{$C-}           // Disable contract/assert checks (Delphi 10.4+)
{$O+}           // Enable compiler optimizations
{$INLINE ON}    // Allow function inlining
{$ENDIF}
unit PascalGPT.Linear;

interface

uses
	System.SysUtils,
	System.Classes,
	System.Math,
	Matrix,
	PascalGPT.FP16Matrix,
	PascalGPT.Helpers,
  PascalGPT.CUDA,
	PascalGPT.CUDA.Math,
	PascalGPT.Types;

type
	TLinearLayer = class
	private
		FInputDim: Integer;
		FOutputDim: Integer;
		FWeights: TFP16Matrix;        // FP16 storage for memory efficiency
		FBias: TDoubleMatrix;
		FInput: TDoubleMatrix;        // Store input for backward pass
		FGradWeights: TDoubleMatrix;
		FGradBias: TDoubleMatrix;
		FLogger: TStringList;
		FUseBias: Boolean;
		// GPU training cache
		Fd_Input: TDeviceMatrix;
		Fd_Ones: TDeviceMatrix;
		FOnesRows: Integer;

		// Cached Double weights for Adam optimizer (same pattern as TPascalGPTAttention)
		FW64: TDoubleMatrix;
		FWeights64Dirty: Boolean;

		procedure InitializeWeights(AInitMethod: TWeightInitMethod = wimHe; Seed: Integer = -1);
		procedure AddToLog(const AMessage: string; Display: boolean = true);
		procedure EnsureDoubleWeights;
		procedure InvalidateDoubleWeights;
		function EnsureOnesGPU(Rows: Integer): Boolean;
	public
		constructor Create(AInputDim, AOutputDim: Integer; ALogger: TStringList; AUseBias: Boolean = True; AInitMethod: TWeightInitMethod = wimHe);
		destructor Destroy; override;

		function RunForwardPass(Input: TDoubleMatrix): TDoubleMatrix;
		function Backward(GradOutput: TDoubleMatrix): TDoubleMatrix;
		// GPU device-to-device forward/backward
		function ForwardGPUDevice(var d_Input: TDeviceMatrix; out d_Output: TDeviceMatrix): Boolean;
		function BackwardGPUDevice(var d_GradOutput: TDeviceMatrix; out d_GradInput: TDeviceMatrix): Boolean;
		procedure UpdateWeights(LearningRate: Double);
		procedure SyncFromDoubleWeights;
		// F1: copy the trained FP64 master weights into the FP16 storage (export/checkpoint).
		// Does NOT invalidate the FP64 cache, so training precision is kept.
		procedure SyncFP16FromMaster;
		// FP64 master weights (what training updates and the forward pass uses)
		function GetMasterWeights: TDoubleMatrix;
		procedure ClearCache;
		procedure ShowStatistics;
		function GetTrainableTensors: TArray<TTrainableTensor>;

		property InputDim: Integer read FInputDim;
		property OutputDim: Integer read FOutputDim;
		property Weights: TFP16Matrix read FWeights;
		property Bias: TDoubleMatrix read FBias write FBias;
	end;

implementation

{ TLinearLayer }

constructor TLinearLayer.Create(AInputDim, AOutputDim: Integer; ALogger: TStringList; AUseBias: Boolean; AInitMethod: TWeightInitMethod);
begin
	inherited Create;
	FInputDim := AInputDim;
	FOutputDim := AOutputDim;
	FLogger := ALogger;
	FUseBias := AUseBias;
	Fd_Input := TDeviceMatrix.Empty;
	Fd_Ones := TDeviceMatrix.Empty;
	FOnesRows := 0;

	// Weights as FP16 [InputDim x OutputDim] for Y = X·W
	FWeights := TFP16Matrix.Create(FOutputDim, FInputDim);

	// Bias as [1 x OutputDim]
	FBias := TDoubleMatrix.Create(FOutputDim, 1);

	FGradWeights := TDoubleMatrix.Create(FOutputDim, FInputDim);
	FGradBias := TDoubleMatrix.Create(FOutputDim, 1);

	// Initialize cached weight pointer
	FW64 := nil;
	FWeights64Dirty := True;

	InitializeWeights(AInitMethod);
end;

destructor TLinearLayer.Destroy;
begin
	FWeights.Free;
	FBias.Free;
	FGradWeights.Free;
	FGradBias.Free;
	if Assigned(FInput) then
		FInput.Free;
	if Assigned(FW64) then
		FW64.Free;
	if Fd_Input.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_Input);
	if Fd_Ones.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_Ones);
	inherited;
end;

procedure TLinearLayer.EnsureDoubleWeights;
begin
	// If cache exists and is valid, nothing to do
	if (not FWeights64Dirty) and Assigned(FW64) then
		Exit;

	// First time: allocate the cache matrix
	if not Assigned(FW64) then
		FW64 := FWeights.ToDoubleMatrix
	else
		// Cache exists but is dirty: sync data WITHOUT changing addresses
		// CRITICAL: This preserves memory addresses for Adam's dictionary!
		FWeights.ToDoubleMatrixInPlace(FW64);

	FWeights64Dirty := False;
end;

procedure TLinearLayer.InvalidateDoubleWeights;
begin
	FWeights64Dirty := True;
end;

function TLinearLayer.EnsureOnesGPU(Rows: Integer): Boolean;
var
	h_Ones: TArray<Single>;
	Bytes: SIZE_T;
begin
	Result := False;
	if Rows <= 0 then
		Exit;

	if Fd_Ones.IsValid and (FOnesRows = Rows) then
		Exit(True);

	if Fd_Ones.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_Ones);

	SetLength(h_Ones, Rows);
	for var i := 0 to Rows - 1 do
		h_Ones[i] := 1.0;

	Bytes := SIZE_T(Rows) * SizeOf(Single);
	Fd_Ones.Width := Rows;
	Fd_Ones.Height := 1;
	Fd_Ones.ElementSize := SizeOf(Single);
	if TCUDAMath.Config.UseMemoryPool and Assigned(TCUDAMath.MemoryPool) then
		Fd_Ones.d_Ptr := TCUDAMath.MemoryPool.GetBuffer(Bytes)
	else
		Fd_Ones.d_Ptr := TCUDAContext.AllocateDeviceMemory(Bytes);

	TCUDAContext.CopyHostToDevice(Fd_Ones.d_Ptr, @h_Ones[0], Bytes);
	TCUDAMath.RecordH2D(ttOther, Bytes);
	FOnesRows := Rows;
	Result := True;
end;

procedure TLinearLayer.SyncFromDoubleWeights;
begin
	// Sync changes from cached Double matrix back to FP16 storage
	// Called after optimizer updates FW64 in-place
	if Assigned(FW64) then
	begin
		FWeights.FromDoubleMatrix(FW64);
		InvalidateDoubleWeights;
	end;
end;

function TLinearLayer.GetMasterWeights: TDoubleMatrix;
begin
	EnsureDoubleWeights;
	Result := FW64;
end;

procedure TLinearLayer.SyncFP16FromMaster;
begin
	if Assigned(FW64) and not FWeights64Dirty then
		FWeights.FromDoubleMatrix(FW64);
end;

function TLinearLayer.GetTrainableTensors: TArray<TTrainableTensor>;
var
	Tensor: TTrainableTensor;
begin
	// CRITICAL: Ensure cached Double weights exist for Adam optimizer
	EnsureDoubleWeights;
	
	if FUseBias then
		SetLength(Result, 2)
	else
		SetLength(Result, 1);

	// Initialize ALL fields including GPU fields to prevent memory corruption
	FillChar(Tensor, SizeOf(Tensor), 0);

	Tensor.Name := 'Linear.Weights';
	Tensor.Weight := FW64;  // Return cached Double matrix for optimizer
	Tensor.Grad := FGradWeights;
	Tensor.d_Weight := 0;
	Tensor.d_Grad := 0;
	Tensor.WeightSize := 0;
	Tensor.IsOnGPU := False;
	Tensor.GradIsOnGPU := False;
	Result[0] := Tensor;
	
	if FUseBias then
	begin
		FillChar(Tensor, SizeOf(Tensor), 0);
		Tensor.Name := 'Linear.Bias';
		Tensor.Weight := FBias;
		Tensor.Grad := FGradBias;
		Tensor.d_Weight := 0;
		Tensor.d_Grad := 0;
		Tensor.WeightSize := 0;
		Tensor.IsOnGPU := False;
		Tensor.GradIsOnGPU := False;
		Result[1] := Tensor;
	end;
end;

procedure TLinearLayer.InitializeWeights(AInitMethod: TWeightInitMethod; Seed: Integer);
begin
	// Initialize weights using specified method
	FWeights.InitWeights(FInputDim, FOutputDim, AInitMethod, Seed);

	// start with zero bias and zero gradients
	FBias.SetValue(0.0);
	FGradWeights.SetValue(0.0);
	FGradBias.SetValue(0.0);

	// Mark cache as dirty after initialization
	InvalidateDoubleWeights;
end;

// Forward: Y = W * X + b
function TLinearLayer.RunForwardPass(Input: TDoubleMatrix): TDoubleMatrix;
var
	TempMult: TDoubleMatrix;
begin
	// Cache input for backward pass
	FreeAndNil(FInput);
	FInput := Input.Clone;

	// Ensure Double weights are available for computation
	EnsureDoubleWeights;

	// Use cached Double weights for MatMul
	TempMult := TCUDAMath.MatMul(Input, FW64, False);
	try
		// W: [OutDim x InDim], X: [InDim x T], b: [OutDim x 1], Y: [OutDim x T]
		if FUseBias then
			Result := TempMult.BroadcastAdd(FBias)
		else
			Result := TempMult.Clone; 
	finally
		TempMult.Free;
	end;
end;

function TLinearLayer.Backward(GradOutput: TDoubleMatrix): TDoubleMatrix;
var
	i, k: Integer;
	GradInput: TDoubleMatrix;
	dWeights: TDoubleMatrix;
	WeightsT: TDoubleMatrix;
begin
	// Ensure Double weights are available
	EnsureDoubleWeights;

	// Compute gradient with respect to weights
	// dL/dW = X^T * dL/dY
	dWeights := TCUDAMath.MatMul(FInput, GradOutput, True);
	try
		FGradWeights.AddInPlace(dWeights);
	finally
		dWeights.Free;
	end;

	// Compute gradient for bias: sum over batch dimension
	if FUseBias then
	begin
		for k := 0 to GradOutput.Height - 1 do
		begin
			for i := 0 to FOutputDim - 1 do
			begin
				FGradBias[i, 0] := FGradBias[i, 0] + GradOutput[i, k];
			end;
		end;
	end;

	// Compute gradient with respect to input: GradInput = GradOutput * W^T
	WeightsT := FW64.Transpose;
	try
		GradInput := TCUDAMath.MatMul(GradOutput, WeightsT, False);
	finally
		WeightsT.Free;
	end;

	Result := GradInput;
end;

function TLinearLayer.ForwardGPUDevice(var d_Input: TDeviceMatrix; out d_Output: TDeviceMatrix): Boolean;
var
	d_W, d_Bias: TDeviceMatrix;
begin
	Result := False;
	d_Output := TDeviceMatrix.Empty;
	d_W := TDeviceMatrix.Empty;
	d_Bias := TDeviceMatrix.Empty;

	try
	if not TCUDAContext.IsCudaAvailable then
		Exit;
	if not d_Input.IsValid then
		Exit;
	if d_Input.Width <> FInputDim then
	begin
		AddToLog(Format('[GPU Linear] Forward dim mismatch: input=%dx%d expected width=%d',
			[d_Input.Width, d_Input.Height, FInputDim]));
		Exit;
	end;

	EnsureDoubleWeights;
	if not TCUDAMath.MatrixToDeviceMatrix(FW64, d_W) then
		Exit;

	if not TCUDAMath.MatMulDeviceToDevice(d_Input, d_W, False, False, d_Output) then
		Exit;

	// Bias add
	if FUseBias and Assigned(FBias) then
	begin
		if not TCUDAMath.MatrixToDeviceMatrix(FBias, d_Bias) then
			Exit;
		if not TCUDAMath.AddBiasRowGPU(d_Output, d_Bias.d_Ptr) then
			Exit;
	end;

	// Cache input for backward (take ownership)
	if Fd_Input.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_Input);
	Fd_Input := d_Input;
	d_Input := TDeviceMatrix.Empty;

	Result := True;
finally
	if d_W.IsValid then
		TCUDAMath.FreeDeviceMatrix(d_W);
	if d_Bias.IsValid then
		TCUDAMath.FreeDeviceMatrix(d_Bias);
	if not Result then
	begin
		if d_Output.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_Output);
		d_Output := TDeviceMatrix.Empty;
	end;
	end;
end;

function TLinearLayer.BackwardGPUDevice(var d_GradOutput: TDeviceMatrix; out d_GradInput: TDeviceMatrix): Boolean;
var
	d_W, d_WGrad, d_BiasGrad: TDeviceMatrix;
	GradCPU: TDoubleMatrix;
	BiasCPU: TDoubleMatrix;
	Rows: Integer;
begin
	Result := False;
	d_GradInput := TDeviceMatrix.Empty;
	d_W := TDeviceMatrix.Empty;
	d_WGrad := TDeviceMatrix.Empty;
	d_BiasGrad := TDeviceMatrix.Empty;

	try
	if not TCUDAContext.IsCudaAvailable then
		Exit;
	if (not d_GradOutput.IsValid) or (not Fd_Input.IsValid) then
		Exit;
	if d_GradOutput.Height <> Fd_Input.Height then
	begin
		AddToLog(Format('[GPU Linear] Backward dim mismatch: input=%dx%d grad=%dx%d',
			[Fd_Input.Width, Fd_Input.Height, d_GradOutput.Width, d_GradOutput.Height]));
		Exit;
	end;
	if d_GradOutput.Width <> FOutputDim then
	begin
		AddToLog(Format('[GPU Linear] Backward width mismatch: grad width=%d expected=%d',
			[d_GradOutput.Width, FOutputDim]));
		Exit;
	end;

	Rows := d_GradOutput.Height;
	EnsureDoubleWeights;
	if not TCUDAMath.MatrixToDeviceMatrix(FW64, d_W) then
		Exit;

	// dW = X^T * dY
	if not TCUDAMath.MatMulDeviceToDevice(Fd_Input, d_GradOutput, True, False, d_WGrad) then
		Exit;
	GradCPU := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_WGrad));
	try
		FGradWeights.AddInPlace(GradCPU);
	finally
		GradCPU.Free;
	end;

	// dB = ones * dY
	if FUseBias then
	begin
		if not EnsureOnesGPU(Rows) then
			Exit;
		if not TCUDAMath.MatMulDeviceToDevice(Fd_Ones, d_GradOutput, False, False, d_BiasGrad) then
			Exit;
		BiasCPU := TCUDAMath.GPUTensorToMatrix(TGPUTensor(d_BiasGrad));
		try
			FGradBias.AddInPlace(BiasCPU);
		finally
			BiasCPU.Free;
		end;
	end;

	// dX = dY * W^T
	if not TCUDAMath.MatMulDeviceToDevice(d_GradOutput, d_W, False, True, d_GradInput) then
		Exit;

	Result := True;
	finally
		if d_WGrad.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_WGrad);
		if d_BiasGrad.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_BiasGrad);
		if d_W.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_W);
		if d_GradOutput.IsValid then
		begin
			TCUDAMath.FreeDeviceMatrix(d_GradOutput);
			d_GradOutput := TDeviceMatrix.Empty;
		end;
		if Fd_Input.IsValid then
		begin
			TCUDAMath.FreeDeviceMatrix(Fd_Input);
			Fd_Input := TDeviceMatrix.Empty;
		end;
	if not Result then
	begin
		if d_GradInput.IsValid then
			TCUDAMath.FreeDeviceMatrix(d_GradInput);
		d_GradInput := TDeviceMatrix.Empty;
	end;
	end;
end;

procedure TLinearLayer.UpdateWeights(LearningRate: Double);
begin
	// Ensure Double weights are available
	EnsureDoubleWeights;

	// Update cached Double weights: W = W - lr * dL/dW
	FW64.AddScaledInPlaceParallel(FGradWeights, -LearningRate);

	// Sync back to FP16 storage
	FWeights.FromDoubleMatrix(FW64);
	InvalidateDoubleWeights;

	// Update bias: b = b - lr * dL/db
	if FUseBias then
		FBias.AddScaledInPlace(FGradBias, -LearningRate);
end;

procedure TLinearLayer.ClearCache;
begin
	if Assigned(FInput) then
		FreeAndNil(FInput);
	if Fd_Input.IsValid then
		TCUDAMath.FreeDeviceMatrix(Fd_Input);
	Fd_Input := TDeviceMatrix.Empty;
end;

procedure TLinearLayer.ShowStatistics;
var
	BiasStats: TMatrixStats;
begin
	AddToLog(Format('Linear Layer (%d -> %d) Statistics:', [FInputDim, FOutputDim]));

	// Use FP16 matrix Mean for weights
	AddToLog(Format('  Weights (FP16): Mean=%.4f', [FWeights.Mean]));

	BiasStats := FBias.CalcStats;
	AddToLog(Format('  Bias: Mean=%.4f, StdDev=%.3e, Min=%.4f, Max=%.4f', [BiasStats.Mean, BiasStats.StdDev,
		 BiasStats.Min, BiasStats.Max]));
	AddToLog('');
end;

procedure TLinearLayer.AddToLog(const AMessage: string; Display: boolean = true);
begin
	if Display then
		WriteLn(AMessage);
	if Assigned(FLogger) then
		FLogger.Add(AMessage);
end;

end.
