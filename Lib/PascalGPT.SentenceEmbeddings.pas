{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	Sentence Embeddings unit for PascalGPT

	Features:
	- Pooling strategies (Mean, LastToken, CLS)
	- Normalization (L2)
	- Contrastive Loss (InfoNCE)

	# PascalGPT.SentenceEmbeddings v0.1.0

	Author: Magno Lima
	Version: 0.1
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(rows, cols). Source:	https://github.com/mikerabat/mrmath/wiki
	=============================================================================== }
unit PascalGPT.SentenceEmbeddings;

interface

uses
	System.SysUtils,
	System.Classes,
	System.Math,
	Matrix,
	PascalGPT.Types,
	PascalGPT.Helpers;

type
	TPascalGPTSentenceEmbeddings = class
	private
		FConfig: TSentenceEmbeddingConfig;
		FLogger: TStringList;
		procedure AddToLog(const AText: string);
	public
		constructor Create(AConfig: TSentenceEmbeddingConfig; ALogger: TStringList);
		destructor Destroy; override;

		// Pooling: Reduces sequence of vectors to a single sentence vector
		// Input: HiddenStates [EmbedDim x SeqLen]
		// Output: SentenceVector [EmbedDim x 1]
		function PoolSequence(const HiddenStates: TDoubleMatrix; const Tokens: TArray<Integer>): TDoubleMatrix;

		// Backward pooling: Distributes gradients from sentence vector back to token vectors
		// Input: GradientSentence [EmbedDim x 1]
		// Output: GradientHiddenStates [EmbedDim x SeqLen]
		function BackwardPooling(const GradientSentence: TDoubleMatrix; const HiddenStates: TDoubleMatrix;
			const Tokens: TArray<Integer>; OriginalSeqLen: Integer): TDoubleMatrix;

		// Loss Calculation (InfoNCE with in-batch negatives)
		// Input: BatchEmbeddings [EmbedDim x BatchSize]
		//        Assumes BatchSize is even (2*N), where 0..N-1 are anchors (A) and N..2N-1 are positives (B).
		//        i corresponds to i+N.
		// Output: Loss value
		// Out: Gradients [EmbedDim x BatchSize] - Gradients w.r.t BatchEmbeddings
		function ComputeContrastiveLoss(const BatchEmbeddings: TDoubleMatrix; out Gradients: TDoubleMatrix): Double;

		// Utility to L2 normalize a matrix column-wise (modifies InPlace)
		procedure IP_NormalizeL2(Matrix: TDoubleMatrix);
	end;

implementation

{ TPascalGPTSentenceEmbeddings }

constructor TPascalGPTSentenceEmbeddings.Create(AConfig: TSentenceEmbeddingConfig; ALogger: TStringList);
begin
	inherited Create;
	FConfig := AConfig;
	FLogger := ALogger;
	AddToLog('SentenceEmbeddings initialized.');
end;

destructor TPascalGPTSentenceEmbeddings.Destroy;
begin
	inherited;
end;

procedure TPascalGPTSentenceEmbeddings.AddToLog(const AText: string);
begin
	if Assigned(FLogger) then
		FLogger.Add(AText);
end;

procedure TPascalGPTSentenceEmbeddings.IP_NormalizeL2(Matrix: TDoubleMatrix);
var
	x, y: Integer;
	SumSq, InvNorm: Double;
begin
	// Normalize each sentence vector across embedding dimension.
	// Matrix layout is [EmbedDim x Batch], so each y is one vector.
	for y := 0 to Matrix.Height - 1 do
	begin
		SumSq := 0.0;
		for x := 0 to Matrix.Width - 1 do
			SumSq := SumSq + Sqr(Matrix[x, y]);
		
		if SumSq > 1e-12 then
		begin
			InvNorm := 1.0 / Sqrt(SumSq);
			for x := 0 to Matrix.Width - 1 do
				Matrix[x, y] := Matrix[x, y] * InvNorm;
		end;
	end;
end;

function TPascalGPTSentenceEmbeddings.PoolSequence(const HiddenStates: TDoubleMatrix; const Tokens: TArray<Integer>): TDoubleMatrix;
var
	i, j: Integer;
	Count: Integer;
begin
	// Result is [EmbedDim x 1]
	Result := TDoubleMatrix.Create(HiddenStates.Width, 1);
	
	case FConfig.Pooling of
		psMean:
		begin
			// Mean pooling: average all token hidden states
			// Use only real tokens. HiddenStates can include padded positions in batched flows.
			Count := Length(Tokens);
			if (Count <= 0) or (Count > HiddenStates.Height) then
				Count := HiddenStates.Height;
			
			for j := 0 to Count - 1 do // For each token position
			begin
				for i := 0 to HiddenStates.Width - 1 do // For each feature
				begin
					Result[i, 0] := Result[i, 0] + HiddenStates[i, j];
				end;
			end;

			// Divide by count
			if Count > 0 then
				Result.ScaleInPlace(1.0 / Count);
		end;

		psLastToken:
		begin
			Count := Length(Tokens);
			if (Count <= 0) or (Count > HiddenStates.Height) then
				Count := HiddenStates.Height;
			if Count > 0 then
			begin
				for i := 0 to HiddenStates.Width - 1 do
					Result[i, 0] := HiddenStates[i, Count - 1];
			end;
		end;

		psclsToken:
		begin
			// Take first token ([CLS]-style)
			Count := Length(Tokens);
			if (Count <= 0) or (Count > HiddenStates.Height) then
				Count := HiddenStates.Height;
			if Count > 0 then
			begin
				for i := 0 to HiddenStates.Width - 1 do
					Result[i, 0] := HiddenStates[i, 0];
			end;
		end;
	end;
	
	if FConfig.Normalize then
		IP_NormalizeL2(Result);
end;

function TPascalGPTSentenceEmbeddings.BackwardPooling(const GradientSentence: TDoubleMatrix;
	const HiddenStates: TDoubleMatrix; const Tokens: TArray<Integer>; OriginalSeqLen: Integer): TDoubleMatrix;
var
	i, j: Integer;
	Count, LastIdx: Integer;
	GradVal, NormSq, Norm, DotYG, InvNorm, Yi: Double;
	GradBeforeNorm, Pooled: TDoubleMatrix;
begin
	// GradientSentence is [EmbedDim x 1]
	// Output is [EmbedDim x SeqLen]
	Result := TDoubleMatrix.Create(GradientSentence.Width, OriginalSeqLen);
	GradBeforeNorm := nil;
	Pooled := nil;
	try
		// Start from upstream dL/dy where y is the pooled (possibly normalized) sentence vector.
		GradBeforeNorm := TDoubleMatrix.Create(GradientSentence.Width, 1);
		for i := 0 to GradientSentence.Width - 1 do
			GradBeforeNorm[i, 0] := GradientSentence[i, 0];

		// If forward used L2 normalization, apply Jacobian:
		// y = x / ||x||, dL/dx = (g - y * dot(y,g)) / ||x||
		if FConfig.Normalize then
		begin
			Pooled := TDoubleMatrix.Create(GradientSentence.Width, 1);
			Count := Length(Tokens);
			if Count <= 0 then
				Count := OriginalSeqLen;
			if (Count <= 0) or (Count > HiddenStates.Height) then
				Count := HiddenStates.Height;

			case FConfig.Pooling of
				psMean:
				begin
					if Count > 0 then
					begin
						for j := 0 to Count - 1 do
							for i := 0 to HiddenStates.Width - 1 do
								Pooled[i, 0] := Pooled[i, 0] + HiddenStates[i, j];
						Pooled.ScaleInPlace(1.0 / Count);
					end;
				end;
				psLastToken:
				begin
					if Count > 0 then
					begin
						LastIdx := Count - 1;
						for i := 0 to HiddenStates.Width - 1 do
							Pooled[i, 0] := HiddenStates[i, LastIdx];
					end;
				end;
				psclsToken:
				begin
					if Count > 0 then
						for i := 0 to HiddenStates.Width - 1 do
							Pooled[i, 0] := HiddenStates[i, 0];
				end;
			end;

			NormSq := 0.0;
			for i := 0 to Pooled.Width - 1 do
				NormSq := NormSq + Sqr(Pooled[i, 0]);

			if NormSq > 1e-12 then
			begin
				Norm := Sqrt(NormSq);
				InvNorm := 1.0 / Norm;
				DotYG := 0.0;
				for i := 0 to Pooled.Width - 1 do
					DotYG := DotYG + (Pooled[i, 0] * InvNorm) * GradientSentence[i, 0];

				for i := 0 to GradBeforeNorm.Width - 1 do
				begin
					Yi := Pooled[i, 0] * InvNorm;
					GradBeforeNorm[i, 0] := (GradientSentence[i, 0] - Yi * DotYG) * InvNorm;
				end;
			end;
		end;

		case FConfig.Pooling of
			psMean:
			begin
				// All tokens contribute equally for mean pooling
				Count := Length(Tokens);
				if Count <= 0 then
					Count := OriginalSeqLen;
				if Count > Result.Height then
					Count := Result.Height;
				if Count > 0 then
				begin
					// Distribute gradient uniformly to all tokens
					for i := 0 to Result.Width - 1 do
					begin
						GradVal := GradBeforeNorm[i, 0] / Count;
						for j := 0 to Count - 1 do
							Result[i, j] := GradVal;
					end;
				end;
			end;
			psLastToken:
			begin
				Count := Length(Tokens);
				if Count <= 0 then
					Count := OriginalSeqLen;
				if Count > Result.Height then
					Count := Result.Height;
				if Count > 0 then
				begin
					LastIdx := Count - 1;
					for i := 0 to Result.Width - 1 do
						Result[i, LastIdx] := GradBeforeNorm[i, 0];
				end;
			end;
			psclsToken:
			begin
				if Result.Height > 0 then
					for i := 0 to Result.Width - 1 do
						Result[i, 0] := GradBeforeNorm[i, 0];
			end;
		end;
	finally
		if Assigned(Pooled) then
			Pooled.Free;
		if Assigned(GradBeforeNorm) then
			GradBeforeNorm.Free;
	end;
end;

function TPascalGPTSentenceEmbeddings.ComputeContrastiveLoss(const BatchEmbeddings: TDoubleMatrix; out Gradients: TDoubleMatrix): Double;
var
	N, i, j: Integer;
	Similarities: TDoubleMatrix;
	MaxVal, ExpSum, LogSumExp: Double;
	Probs: TDoubleMatrix;
	LossA2B, LossB2A: Double;
	TempGrad: Double;
begin
	// BatchEmbeddings: [EmbedDim x 2N] where first N are anchors (A), second N are positives (B)
	// Expecting even number of embeddings
	if (BatchEmbeddings.Height mod 2 <> 0) then
		raise Exception.Create('BatchEmbeddings must have even number of sequences (2N)');
	
	N := BatchEmbeddings.Height div 2; // Number of pairs
	
	// Initialize gradients
	Gradients := TDoubleMatrix.Create(BatchEmbeddings.Width, BatchEmbeddings.Height);
	
	// Compute similarity matrix: S[i,j] = dot(A[i], B[j]) / temperature
	// Since embeddings are L2-normalized, dot product = cosine similarity
	Similarities := TDoubleMatrix.Create(N, N);
	try
		for i := 0 to N - 1 do
		begin
			for j := 0 to N - 1 do
			begin
				// Dot product between A[i] and B[j]
				Similarities[j, i] := 0.0;
				for var d := 0 to BatchEmbeddings.Width - 1 do
					Similarities[j, i] := Similarities[j, i] + 
						BatchEmbeddings[d, i] * BatchEmbeddings[d, N + j];
				
				// Scale by temperature
				Similarities[j, i] := Similarities[j, i] / FConfig.Temperature;
			end;
		end;
		
		// Compute Loss A->B: Cross-entropy where label[i] = i
		// For each anchor i, B[i] should have highest similarity
		LossA2B := 0.0;
		Probs := TDoubleMatrix.Create(N, N);
		try
			for i := 0 to N - 1 do
			begin
				// Numerically stable softmax: subtract max
				MaxVal := Similarities[0, i];
				for j := 1 to N - 1 do
					if Similarities[j, i] > MaxVal then
						MaxVal := Similarities[j, i];
				
				// Compute exp sum
				ExpSum := 0.0;
				for j := 0 to N - 1 do
				begin
					Probs[j, i] := Exp(Similarities[j, i] - MaxVal);
					ExpSum := ExpSum + Probs[j, i];
				end;
				
				// Normalize to get probabilities
				for j := 0 to N - 1 do
					Probs[j, i] := Probs[j, i] / ExpSum;
				
				// Cross-entropy: -log(P[i, i])
				LogSumExp := Ln(ExpSum) + MaxVal;
				LossA2B := LossA2B + (LogSumExp - Similarities[i, i]);
			end;
			LossA2B := LossA2B / N;
			
			// Compute gradients for A->B direction
			// dL/dA[i] = sum_j (P[j,i] - 1_{j=i}) * B[j] / T / N
			// dL/dB[j] = sum_i (P[j,i] - 1_{j=i}) * A[i] / T / N
			for i := 0 to N - 1 do
			begin
				for j := 0 to N - 1 do
				begin
					TempGrad := (Probs[j, i] - IfThen(j = i, 1.0, 0.0)) / FConfig.Temperature / N;
					
					// Gradient w.r.t A[i]
					for var d := 0 to BatchEmbeddings.Width - 1 do
						Gradients[d, i] := Gradients[d, i] + TempGrad * BatchEmbeddings[d, N + j];
					
					// Gradient w.r.t B[j]
					for var d := 0 to BatchEmbeddings.Width - 1 do
						Gradients[d, N + j] := Gradients[d, N + j] + TempGrad * BatchEmbeddings[d, i];
				end;
			end;
		finally
			Probs.Free;
		end;
		
		// If symmetric loss, also compute B->A direction
		if FConfig.SymmetricLoss then
		begin
			LossB2A := 0.0;
			Probs := TDoubleMatrix.Create(N, N);
			try
				// For B->A, we use transpose: each B[i] should match A[i]
				for j := 0 to N - 1 do
				begin
					// Numerically stable softmax over column j (which is row in transpose)
					MaxVal := Similarities[j, 0];
					for i := 1 to N - 1 do
						if Similarities[j, i] > MaxVal then
							MaxVal := Similarities[j, i];
					
					ExpSum := 0.0;
					for i := 0 to N - 1 do
					begin
						Probs[j, i] := Exp(Similarities[j, i] - MaxVal);
						ExpSum := ExpSum + Probs[j, i];
					end;
					
					for i := 0 to N - 1 do
						Probs[j, i] := Probs[j, i] / ExpSum;
					
					LogSumExp := Ln(ExpSum) + MaxVal;
					LossB2A := LossB2A + (LogSumExp - Similarities[j, j]);
				end;
				LossB2A := LossB2A / N;
				
				// Add gradients from B->A direction
				for j := 0 to N - 1 do
				begin
					for i := 0 to N - 1 do
					begin
						TempGrad := (Probs[j, i] - IfThen(j = i, 1.0, 0.0)) / FConfig.Temperature / N;
						
						// Gradient w.r.t B[j] (from B->A direction)
						for var d := 0 to BatchEmbeddings.Width - 1 do
							Gradients[d, N + j] := Gradients[d, N + j] + TempGrad * BatchEmbeddings[d, i];
						
						// Gradient w.r.t A[i] (from B->A direction)
						for var d := 0 to BatchEmbeddings.Width - 1 do
							Gradients[d, i] := Gradients[d, i] + TempGrad * BatchEmbeddings[d, N + j];
					end;
				end;
			finally
				Probs.Free;
			end;
			
			// Average the two losses
			Result := (LossA2B + LossB2A) / 2.0;
			
			// Average gradients
			Gradients.ScaleInPlace(0.5);
		end
		else
			Result := LossA2B;
		
	finally
		Similarities.Free;
	end;
end;

end.
