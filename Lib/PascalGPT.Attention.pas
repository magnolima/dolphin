{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	Common Attention components for PascalGPT
	
	This unit contains shared types and utility functions used by both:
	 - PascalGPT.Attention.Training.pas (for training)
	 - PascalGPT.Attention.Inference.pas (for inference)

	# PascalGPT.Attention (Base)  v0.12.26  API: 2025-12-26

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(cols, rows). Source: https://github.com/mikerabat/mrmath/wiki
	=============================================================================== }
	
{$IFDEF DEBUG}
// Safety first during development
{$R+}
{$Q+}
{$C+}
{$O-}
{$ELSE}
// Maximum performance in release
{$R-}           // Disable range checking
{$Q-}           // Disable integer overflow checking
{$C-}           // Disable contract/assert checks
{$O+}           // Enable compiler optimizations
{$INLINE ON}    // Allow function inlining
{$ENDIF}

unit PascalGPT.Attention;

interface

uses
	System.SysUtils, System.Classes, System.Math,
	Matrix, // MrMath core matrix operations
	PascalGPT.CUDA.Math; // TDeviceMatrix and GPU cache helpers

type
	{ TAttentionContext - Cache structure for forward pass results
	  Used by both Training and Inference to store intermediate values
	  needed for backward propagation }
	TAttentionContext = record
		IsValid: Boolean;
		SeqLen: Integer;
		Q, K, V: TDoubleMatrix;            // Projected inputs
		ConcatOut: TDoubleMatrix;          // Concatenated head outputs
		HeadWeights: array of TDoubleMatrix; // Softmax outputs per head
		AttentionWeights: TDoubleMatrix;   // Averaged attention weights
		
		// Helper to safely free all cached matrices
		procedure Clear;
	end;

	// GPU-resident cache for forward pass results (used by GPU backward)
	TAttentionContextGPU = record
		IsValid: Boolean;
		SeqLen: Integer;
		Q, K, V: TDeviceMatrix;               // Projected inputs (device)
		ConcatOut: TDeviceMatrix;             // Concatenated head outputs (device)
		HeadWeights: array of TDeviceMatrix;  // Softmax outputs per head (device)
		AttentionWeights: TDeviceMatrix;      // Averaged attention weights (device)

		// Helper to safely free all cached device matrices
		procedure Clear;
	end;

{ Utility functions for attention operations }

// Compute scaled dot-product attention: Softmax(Q*K^T / sqrt(d_k)) * V
function ScaledDotProductAttention(const Q, K, V: TDoubleMatrix; 
	const Mask: TDoubleMatrix = nil): TDoubleMatrix;

// Create lower-triangular causal mask for autoregressive generation
// Result[i,j] = 1 if j <= i (can attend), 0 otherwise (masked)
function CreateCausalMask(SeqLength: Integer): TDoubleMatrix;

// Compute gradient of softmax for row-wise application
// Used in backpropagation through attention weights
function SoftmaxBackwardRowWise(const S, dS: TDoubleMatrix): TDoubleMatrix;

implementation

uses
	PascalGPT.Helpers; // For ApplySoftmax function

{ ===============================================================================
	TAttentionContext Implementation
	=============================================================================== }

procedure TAttentionContext.Clear;
var
	i: Integer;
begin
	if IsValid then
	begin
		FreeAndNil(Q);
		FreeAndNil(K);
		FreeAndNil(V);
		FreeAndNil(AttentionWeights);
		
		// Free ConcatOut if assigned
		if Assigned(ConcatOut) then
			FreeAndNil(ConcatOut);
		
		// Free all head weight matrices
		for i := 0 to High(HeadWeights) do
			FreeAndNil(HeadWeights[i]);
		SetLength(HeadWeights, 0);
		
		IsValid := False;
		SeqLen := 0;
	end;
end;

procedure TAttentionContextGPU.Clear;
var
	i: Integer;
begin
	if IsValid then
	begin
		TCUDAMath.FreeDeviceMatrix(Q);
		TCUDAMath.FreeDeviceMatrix(K);
		TCUDAMath.FreeDeviceMatrix(V);
		TCUDAMath.FreeDeviceMatrix(ConcatOut);
		TCUDAMath.FreeDeviceMatrix(AttentionWeights);

		for i := 0 to High(HeadWeights) do
			TCUDAMath.FreeDeviceMatrix(HeadWeights[i]);
		SetLength(HeadWeights, 0);

		IsValid := False;
		SeqLen := 0;
	end;
end;

{ ===============================================================================
	Utility Functions
	=============================================================================== }

function ScaledDotProductAttention(const Q, K, V: TDoubleMatrix; 
	const Mask: TDoubleMatrix = nil): TDoubleMatrix;
var
	Scores: TDoubleMatrix;
	AttentionWeights: TDoubleMatrix;
	Scale: Double;
	i, j: Integer;
begin
	// Q: [SeqLen x d_k], K: [SeqLen x d_k], V: [SeqLen x d_v]
	// Compute Q * K^T => [SeqLen x SeqLen]
	Scores := Q.MultT2(K);
	
	try
		// Scale by 1/sqrt(d_k)
		Scale := 1.0 / Sqrt(Q.Width);
		Scores.ScaleInPlace(Scale);
		
		// Apply mask if provided (additive mask with large negative values)
		if Assigned(Mask) then
		begin
			for i := 0 to Scores.Height - 1 do
				for j := 0 to Scores.Width - 1 do
					if Mask[j, i] = 0 then  // Masked position
						Scores[j, i] := -1E9;
		end;
		
		// Apply softmax: AttentionWeights = Softmax(Scores)
		AttentionWeights := ApplySoftmax(Scores);
	finally
		Scores.Free;
	end;
	
	// Apply attention to values: Result = AttentionWeights * V
	Result := AttentionWeights.Mult(V);
	
	AttentionWeights.Free;
end;

function CreateCausalMask(SeqLength: Integer): TDoubleMatrix;
var
	i, j: Integer;
begin
	Result := TDoubleMatrix.Create(SeqLength, SeqLength);
	
	// Create lower triangular mask (1 = allowed, 0 = masked)
	// Note: In MrMath, [i, j] means column i, row j
	// Result[key_position, query_position] where query can attend to key if key <= query
	for i := 0 to SeqLength - 1 do  // query position (row)
		for j := 0 to SeqLength - 1 do  // key position (column)
			if j <= i then
				Result[j, i] := 1.0  // Allow attention to current and previous positions
			else
				Result[j, i] := 0.0; // Mask future positions
end;

function SoftmaxBackwardRowWise(const S, dS: TDoubleMatrix): TDoubleMatrix;
var
	dot: TDoubleMatrix;
	tmp: TDoubleMatrix;
	ElemMult: TDoubleMatrix;
begin
	// Gradient of softmax: dL/dz = S * (dL/dS - sum(dL/dS * S))
	// where S is the softmax output and dL/dS is the upstream gradient
	
	// 1. Compute element-wise product: dS * S
	ElemMult := dS.ElementWiseMult(S);
	try
		// 2. Sum across rows to get dot product for each row
		dot := ElemMult.Sum(True);
	finally
		ElemMult.Free;
	end;
	
	try
		// 3. Compute dS - dot
		tmp := dS.Clone;
		try
			tmp.SubVecInPlace(dot, False);
			
			// 4. Element-wise multiply by S: Result = S * (dS - dot)
			Result := S.ElementWiseMult(tmp);
		finally
			tmp.Free;
		end;
	finally
		dot.Free;
	end;
end;

end.
