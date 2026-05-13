{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	Optimizer Implementation (Adam/AdamW)

	# PascalGPT.Optimizer v0.11.2  API: 2025-11-26

	Author: Magno Lima
	Version: 1.1
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)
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
unit PascalGPT.Optimizer;

interface

uses
	System.SysUtils,
	System.Math,
	System.Generics.Collections,
	Matrix,
	PascalGPT.Types,
	PascalGPT.CUDA,
	PascalGPT.CUDA.Kernels,
	PascalGPT.CUDA.Math;

type
	// Abstract base class for all optimizers
	TBaseOptimizer = class
	public
		procedure Step(var Tensors: TArray<TTrainableTensor>); virtual; abstract;
		procedure ZeroGrad(const Tensors: TArray<TTrainableTensor>); virtual; abstract;
	end;

	TAdamOptimizer = class(TBaseOptimizer)
	private
		FLearningRate: Double;
		FBeta1: Double;
		FBeta2: Double;
		FEpsilon: Double;
		FWeightDecay: Double;
		FUseAdamW: Boolean;
		FStep: Integer;

		// Maps Weight Matrix -> Moment Matrix (M)
		FMoment1: TDictionary<TDoubleMatrix, TDoubleMatrix>;
		// Maps Weight Matrix -> Velocity Matrix (V)
		FMoment2: TDictionary<TDoubleMatrix, TDoubleMatrix>;

		procedure InitMoments(Weight: TDoubleMatrix);
	public
		constructor Create(ALearningRate: Double = 0.001; ABeta1: Double = 0.9; ABeta2: Double = 0.999;
			 AEpsilon: Double = 1E-8; AWeightDecay: Double = 0.0; AUseAdamW: Boolean = True);
		destructor Destroy; override;

		procedure Step(var Tensors: TArray<TTrainableTensor>); override;
		procedure ZeroGrad(const Tensors: TArray<TTrainableTensor>); override;

		property LearningRate: Double read FLearningRate write FLearningRate;
		property WeightDecay: Double read FWeightDecay write FWeightDecay;
	end;

	TAdamOptimizerCUDA = class(TAdamOptimizer)
	private
		// Store GPU pointers for moments.
		// Key: Instance of TDoubleMatrix (Weight)
		// Value: Device Pointer (TCUdeviceptr)
		FMoment1GPU: TDictionary<TDoubleMatrix, TCUdeviceptr>;
		FMoment2GPU: TDictionary<TDoubleMatrix, TCUdeviceptr>;

		// Track allocated sizes to help with debugging or cleanup if needed
		FMomentSizes: TDictionary<TDoubleMatrix, SIZE_T>;

		procedure InitMomentsGPU(Weight: TDoubleMatrix);
		procedure FreeMomentsGPU;
	public
		constructor Create(ALearningRate: Double = 0.001; ABeta1: Double = 0.9; ABeta2: Double = 0.999;
			 AEpsilon: Double = 1E-8; AWeightDecay: Double = 0.0; AUseAdamW: Boolean = True);
		destructor Destroy; override;

		procedure Step(var Tensors: TArray<TTrainableTensor>); override;
		procedure ZeroGrad(const Tensors: TArray<TTrainableTensor>); override;
	end;

implementation

{ TAdamOptimizer }

constructor TAdamOptimizer.Create(ALearningRate, ABeta1, ABeta2, AEpsilon, AWeightDecay: Double; AUseAdamW: Boolean);
begin
	inherited Create;
	FLearningRate := ALearningRate;
	FBeta1 := ABeta1;
	FBeta2 := ABeta2;
	FEpsilon := AEpsilon;
	FWeightDecay := AWeightDecay;
	FUseAdamW := AUseAdamW;
	FStep := 0;

	// We own the values (M and V matrices), but not the keys (Weights)
	FMoment1 := TObjectDictionary<TDoubleMatrix, TDoubleMatrix>.Create([doOwnsValues]);
	FMoment2 := TObjectDictionary<TDoubleMatrix, TDoubleMatrix>.Create([doOwnsValues]);
end;

destructor TAdamOptimizer.Destroy;
begin
	FMoment1.Free;
	FMoment2.Free;
	inherited;
end;

procedure TAdamOptimizer.InitMoments(Weight: TDoubleMatrix);
begin
	if not FMoment1.ContainsKey(Weight) then
	begin
		// Initialize M and V with zeros, same shape as Weight
		FMoment1.Add(Weight, TDoubleMatrix.Create(Weight.Width, Weight.Height)); // Zeros by default
		FMoment2.Add(Weight, TDoubleMatrix.Create(Weight.Width, Weight.Height)); // Zeros by default
	end;
end;

procedure TAdamOptimizer.ZeroGrad(const Tensors: TArray<TTrainableTensor>);
begin
	for var Tensor in Tensors do
	begin
		if Assigned(Tensor.Grad) then
		begin
			// Reset gradients to zero without reallocating
			Tensor.Grad.SetValue(0.0);
		end;
	end;
end;

procedure TAdamOptimizer.Step(var Tensors: TArray<TTrainableTensor>);
var
	Tensor: TTrainableTensor;
	M, V: TDoubleMatrix;
	Grad: TDoubleMatrix;
	M_Hat, V_Hat: TDoubleMatrix;
	UpdateTerm: TDoubleMatrix;
	SqrtV: TDoubleMatrix;
	Denom: TDoubleMatrix;
	ScaledGrad: TDoubleMatrix;
	ScaledM: TDoubleMatrix;
	ScaledV: TDoubleMatrix;
	SqrGrad: TDoubleMatrix;
	WeightDecayTerm: TDoubleMatrix;
begin
	Inc(FStep);

	for Tensor in Tensors do
	begin
		if (not Assigned(Tensor.Weight)) or (not Assigned(Tensor.Grad)) then
			Continue;

		// Ensure moments exist for this tensor
		InitMoments(Tensor.Weight);

		M := FMoment1[Tensor.Weight];
		V := FMoment2[Tensor.Weight];
		Grad := Tensor.Grad;

		// --- Adam Algorithm ---

		// 1. Update biased first moment estimate
		// m = beta1 * m + (1 - beta1) * g
		// Operation: M.ScaleInPlace(Beta1) + Grad.Scale(1-Beta1)

		// We need to be careful with creating new matrices.
		// M := M * Beta1
		M.ScaleInPlace(FBeta1);

		// Temp := Grad * (1 - Beta1)
		ScaledGrad := Grad.Scale(1.0 - FBeta1);
		try
			M.AddInPlace(ScaledGrad);
		finally
			ScaledGrad.Free;
		end;

		// 2. Update biased second raw moment estimate
		// v = beta2 * v + (1 - beta2) * (g^2)

		// V := V * Beta2
		V.ScaleInPlace(FBeta2);

		// SqrGrad := Grad * Grad (element-wise)
		SqrGrad := Grad.ElementWiseMult(Grad);
		try
			// ScaledV := SqrGrad * (1 - Beta2)
			ScaledV := SqrGrad.Scale(1.0 - FBeta2);
			try
				V.AddInPlace(ScaledV);
			finally
				ScaledV.Free;
			end;
		finally
			SqrGrad.Free;
		end;

		// 3. Compute bias-corrected first moment estimate
		// m_hat = m / (1 - beta1^t)
		M_Hat := M.Scale(1.0 / (1.0 - Power(FBeta1, FStep)));

		// 4. Compute bias-corrected second raw moment estimate
		// v_hat = v / (1 - beta2^t)
		V_Hat := V.Scale(1.0 / (1.0 - Power(FBeta2, FStep)));

		try
			// 5. Compute update term
			// update = m_hat / (sqrt(v_hat) + epsilon)

			SqrtV := V_Hat.Sqrt; // Returns new matrix
			try
				Denom := SqrtV.Add(FEpsilon); // Returns new matrix
				try
					UpdateTerm := M_Hat.ElementWiseDiv(Denom); // Returns new matrix
				finally
					Denom.Free;
				end;
			finally
				SqrtV.Free;
			end;

			try
				// 6. Apply weight decay using AdamW (decoupled from gradients/moments)
				if FUseAdamW and (FWeightDecay > 0) then
				begin
					// update = update + weight_decay * weight
					WeightDecayTerm := Tensor.Weight.Scale(FWeightDecay);
					try
						UpdateTerm.AddInPlace(WeightDecayTerm);
					finally
						WeightDecayTerm.Free;
					end;
				end;

				// 7. Update weights
				// weight = weight - learning_rate * update
				ScaledM := UpdateTerm.Scale(FLearningRate);
				try
					Tensor.Weight.SubInPlace(ScaledM);
				finally
					ScaledM.Free;
				end;

			finally
				UpdateTerm.Free;
			end;

		finally
			M_Hat.Free;
			V_Hat.Free;
		end;
	end;
end;

{ TAdamOptimizerCUDA }

{ TAdamOptimizerCUDA }

constructor TAdamOptimizerCUDA.Create(ALearningRate, ABeta1, ABeta2, AEpsilon, AWeightDecay: Double;
	 AUseAdamW: Boolean);
begin
	inherited Create(ALearningRate, ABeta1, ABeta2, AEpsilon, AWeightDecay, AUseAdamW);
	FMoment1GPU := TDictionary<TDoubleMatrix, TCUdeviceptr>.Create;
	FMoment2GPU := TDictionary<TDoubleMatrix, TCUdeviceptr>.Create;
	FMomentSizes := TDictionary<TDoubleMatrix, SIZE_T>.Create;
end;

destructor TAdamOptimizerCUDA.Destroy;
begin
	FreeMomentsGPU;
	FMoment1GPU.Free;
	FMoment2GPU.Free;
	FMomentSizes.Free;
	inherited;
end;

procedure TAdamOptimizerCUDA.FreeMomentsGPU;
var
	Ptr: TCUdeviceptr;
begin
	// Unprotect and release all Moment buffers back to the pool
	if Assigned(TCUDAMath.MemoryPool) then
	begin
		for Ptr in FMoment1GPU.Values do
		begin
			TCUDAMath.MemoryPool.UnprotectBuffer(Ptr);
			TCUDAMath.MemoryPool.ReleaseBuffer(Ptr);
		end;
		for Ptr in FMoment2GPU.Values do
		begin
			TCUDAMath.MemoryPool.UnprotectBuffer(Ptr);
			TCUDAMath.MemoryPool.ReleaseBuffer(Ptr);
		end;
	end;

	FMoment1GPU.Clear;
	FMoment2GPU.Clear;
	FMomentSizes.Clear;
end;

procedure TAdamOptimizerCUDA.InitMomentsGPU(Weight: TDoubleMatrix);
var
	SizeBytes: SIZE_T;
	PtrM, PtrV: TCUdeviceptr;
begin
	if FMoment1GPU.ContainsKey(Weight) then
		Exit;

	// Calculate size in bytes - we use FLOAT (4 bytes) on GPU for AdamW kernel
	SizeBytes := Weight.Width * Weight.Height * SizeOf(Single);

	// Allocate M and V from Pool
	PtrM := TCUDAMath.MemoryPool.GetBuffer(SizeBytes);
	PtrV := TCUDAMath.MemoryPool.GetBuffer(SizeBytes);

	// CRITICAL: Mark as protected so they survive aggressive cleanup (ReleaseAllUnprotected)
	// Optimizer moments must persist across all training steps for Adam to work correctly.
	// If these get freed, Adam produces NaN values.
	TCUDAMath.MemoryPool.ProtectBuffer(PtrM);
	TCUDAMath.MemoryPool.ProtectBuffer(PtrV);

	// Initialize to Zero
	TCUDAContext.MemSetD32(PtrM, 0, Weight.Width * Weight.Height);
	TCUDAContext.MemSetD32(PtrV, 0, Weight.Width * Weight.Height);

	FMoment1GPU.Add(Weight, PtrM);
	FMoment2GPU.Add(Weight, PtrV);
	FMomentSizes.Add(Weight, SizeBytes);
end;

procedure TAdamOptimizerCUDA.ZeroGrad(const Tensors: TArray<TTrainableTensor>);
begin
	// Standard ZeroGrad clears the CPU side 'Grad' matrix.
	// Since our backward pass accumulates into CPU Grad currently, this is correct.
	// If we had GPU grads, we'd clear them here.
	inherited ZeroGrad(Tensors);
end;

procedure TAdamOptimizerCUDA.Step(var Tensors: TArray<TTrainableTensor>);
var
	i: Integer;
	d_Weight, d_Grad: TCUdeviceptr;
	d_M, d_V: TCUdeviceptr;

	h_Weight, h_Grad: TArray<Single>; // Helper for conversion
	h_OutWeight: TArray<Single>;

	Params: array [0 .. 11] of Pointer;
	GridDim, BlockDim: Integer;
	TotalSize: Integer;

	// Local copies of params for pointer passing
	L_Size: Integer;
	L_Step: Integer;
	L_LR, L_Beta1, L_Beta2, L_Eps, L_WD: Single;
	L_BiasCorr1, L_BiasCorr2: Single; // Pre-computed bias corrections
begin
	Inc(FStep);
	L_Step := FStep;
	L_LR := FLearningRate;
	L_Beta1 := FBeta1;
	L_Beta2 := FBeta2;
	L_Eps := FEpsilon;
	L_WD := FWeightDecay;

	// Pre-compute bias corrections ONCE on CPU (much more efficient)
	L_BiasCorr1 := 1.0 / (1.0 - Power(FBeta1, FStep));
	L_BiasCorr2 := 1.0 / (1.0 - Power(FBeta2, FStep));

	BlockDim := 256;

	for i := 0 to High(Tensors) do
	begin
		if (not Assigned(Tensors[i].Weight)) or (not Assigned(Tensors[i].Grad)) then
			Continue;

		TotalSize := Tensors[i].Weight.Width * Tensors[i].Weight.Height;
		L_Size := TotalSize;

		// 1. Ensure GPU Moments exist
		InitMomentsGPU(Tensors[i].Weight);
		d_M := FMoment1GPU[Tensors[i].Weight];
		d_V := FMoment2GPU[Tensors[i].Weight];

		// 2. Handle Weights based on residency
		if Tensors[i].IsOnGPU then
		begin
			// === GPU-RESIDENT PATH ===
			// Weights already on GPU, use persistent pointer
			d_Weight := Tensors[i].d_Weight;
			
			// Still need to upload gradients (for now)
			d_Grad := TCUDAMath.MemoryPool.GetBuffer(TotalSize * SizeOf(Single));
			try
				TCUDAMath.ConvertDoubleToFloatFast(Tensors[i].Grad.SubMatrix, h_Grad);
				TCUDAContext.CopyHostToDevice(d_Grad, @h_Grad[0], TotalSize * SizeOf(Single));
				TCUDAMath.RecordH2D(ttOptimizerGrad, TotalSize * SizeOf(Single));
				
				// 3. Launch Kernel - updates d_Weight in-place on GPU
				Params[0] := @d_Weight;
				Params[1] := @d_Grad;
				Params[2] := @d_M;
				Params[3] := @d_V;
				Params[4] := @L_Size;
				Params[5] := @L_LR;
				Params[6] := @L_Beta1;
				Params[7] := @L_Beta2;
				Params[8] := @L_Eps;
				Params[9] := @L_WD;
				Params[10] := @L_BiasCorr1;
				Params[11] := @L_BiasCorr2;

				GridDim := (TotalSize + BlockDim - 1) div BlockDim;
				TCUDAContext.LaunchKernel1D(TCUDAKernelManager.AdamW_Kernel, GridDim, BlockDim, Params, 0);
				
				// GPU weights are now updated. CPU copy is stale.
				// Mark as dirty - will sync at checkpoints only.
				Tensors[i].IsCPUDirty := True;
				
				// NOTE: We NO LONGER download weights here!
				// GPU is source of truth. MatMul will use cached GPU pointers.
				// CPU sync happens only at: checkpoints, end of training, explicit request.
			finally
				TCUDAMath.MemoryPool.ReleaseBuffer(d_Grad);
			end;
		end
		else
		begin
			// === LEGACY PATH (batch-by-batch transfer) ===
			// Get temporary buffers for Weight and Grad
			d_Weight := TCUDAMath.MemoryPool.GetBuffer(TotalSize * SizeOf(Single));
			d_Grad := TCUDAMath.MemoryPool.GetBuffer(TotalSize * SizeOf(Single));

			try
				// Convert and Upload Weight
				TCUDAMath.ConvertDoubleToFloatFast(Tensors[i].Weight.SubMatrix, h_Weight);
				TCUDAContext.CopyHostToDevice(d_Weight, @h_Weight[0], TotalSize * SizeOf(Single));
				TCUDAMath.RecordH2D(ttOptimizerWeight, TotalSize * SizeOf(Single));

				// Convert and Upload Grad
				TCUDAMath.ConvertDoubleToFloatFast(Tensors[i].Grad.SubMatrix, h_Grad);
				TCUDAContext.CopyHostToDevice(d_Grad, @h_Grad[0], TotalSize * SizeOf(Single));
				TCUDAMath.RecordH2D(ttOptimizerGrad, TotalSize * SizeOf(Single));

				// 3. Launch Kernel with pre-computed bias corrections
				Params[0] := @d_Weight;
				Params[1] := @d_Grad;
				Params[2] := @d_M;
				Params[3] := @d_V;
				Params[4] := @L_Size;
				Params[5] := @L_LR;
				Params[6] := @L_Beta1;
				Params[7] := @L_Beta2;
				Params[8] := @L_Eps;
				Params[9] := @L_WD;
				Params[10] := @L_BiasCorr1; // Pass pre-computed value
				Params[11] := @L_BiasCorr2; // Pass pre-computed value

				GridDim := (TotalSize + BlockDim - 1) div BlockDim;

				TCUDAContext.LaunchKernel1D(TCUDAKernelManager.AdamW_Kernel, GridDim, BlockDim, Params, 0);

				// 4. Download Updated Weight
				SetLength(h_OutWeight, TotalSize);
				TCUDAContext.CopyDeviceToHost(@h_OutWeight[0], d_Weight, TotalSize * SizeOf(Single));
				TCUDAMath.RecordD2H(ttOptimizerWeight, TotalSize * SizeOf(Single));

				// Convert Float -> Double and update Tensors[i].Weight
				// We use AssignDyn to copy back
				// Note: We need Double array
				var
					tempDouble: TArray<Double>;
				TCUDAMath.ConvertFloatToDoubleFast(h_OutWeight, tempDouble);
				Tensors[i].Weight.AssignDyn(tempDouble, Tensors[i].Weight.Width, Tensors[i].Weight.Height);

			finally
				// 5. Cleanup Temp Buffers
				TCUDAMath.MemoryPool.ReleaseBuffer(d_Weight);
				TCUDAMath.MemoryPool.ReleaseBuffer(d_Grad);
			end;
		end;
	end;
end;

end.
