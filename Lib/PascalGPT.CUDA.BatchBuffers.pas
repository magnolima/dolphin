{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	PascalGPT GPU Batch Buffers
	
	Manages GPU memory buffers for entire batches, keeping data on GPU
	throughout forward and backward passes to minimize CPU↔GPU transfers.
	
	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+
	License: MIT License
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
unit PascalGPT.CUDA.BatchBuffers;

interface

uses
	System.SysUtils,
	PascalGPT.CUDA,
	PascalGPT.CUDA.Math;

type
	// Single GPU buffer with metadata
	TGPUBatchBuffer = record
		d_Data: TCUdeviceptr;
		Size: SIZE_T;
		Rows, Cols: Integer;
		IsAllocated: Boolean;
		
		procedure Allocate(ARows, ACols: Integer);
		procedure Release;
		function IsValid: Boolean;
	end;

	// Complete set of GPU buffers for batch processing
	TGPUBatchBuffers = record
		// Input/Activation buffers (one per layer)
		d_Input: TGPUBatchBuffer;                    // Batch input embeddings
		d_Activations: array of TGPUBatchBuffer;     // Per-layer activations
		
		// Gradient buffers (one per layer)
		d_Gradients: array of TGPUBatchBuffer;       // Per-layer gradients
		d_OutputGrad: TGPUBatchBuffer;               // Final output gradient
		
		// Metadata
		BatchSize: Integer;
		SeqLen: Integer;
		EmbedDim: Integer;
		NumLayers: Integer;
		IsAllocated: Boolean;
		
		// Lifecycle management
		procedure Allocate(ABatchSize, ASeqLen, AEmbedDim, ANumLayers: Integer);
		procedure Release;
		function IsValid: Boolean;
		function GetTotalVRAMUsage: SIZE_T;
	end;

implementation

{ TGPUBatchBuffer }

procedure TGPUBatchBuffer.Allocate(ARows, ACols: Integer);
begin
	if IsAllocated then
		raise Exception.Create('TGPUBatchBuffer: Already allocated');
	
	Rows := ARows;
	Cols := ACols;
	Size := Int64(Rows) * Cols * SizeOf(Single);
	
	// Allocate GPU memory
	d_Data := TCUDAMath.MemoryPool.GetBuffer(Size);
	IsAllocated := True;
end;

procedure TGPUBatchBuffer.Release;
begin
	if not IsAllocated then
		Exit;
	
	if d_Data <> 0 then
	begin
		TCUDAMath.MemoryPool.ReleaseBuffer(d_Data);
		d_Data := 0;
	end;
	
	IsAllocated := False;
	Size := 0;
	Rows := 0;
	Cols := 0;
end;

function TGPUBatchBuffer.IsValid: Boolean;
begin
	Result := IsAllocated and (d_Data <> 0) and (Size > 0);
end;

{ TGPUBatchBuffers }

procedure TGPUBatchBuffers.Allocate(ABatchSize, ASeqLen, AEmbedDim, ANumLayers: Integer);
var
	i: Integer;
begin
	if IsAllocated then
		raise Exception.Create('TGPUBatchBuffers: Already allocated');
	
	if not TCUDAContext.IsCUDAAvailable then
		raise Exception.Create('TGPUBatchBuffers: CUDA not available');
	
	BatchSize := ABatchSize;
	SeqLen := ASeqLen;
	EmbedDim := AEmbedDim;
	NumLayers := ANumLayers;
	
	try
		// Allocate input buffer: [SeqLen x EmbedDim] for batch
		d_Input.Allocate(SeqLen * BatchSize, EmbedDim);
		
		// Allocate activation buffers (one per layer)
		SetLength(d_Activations, NumLayers);
		for i := 0 to NumLayers - 1 do
			d_Activations[i].Allocate(SeqLen * BatchSize, EmbedDim);
		
		// Allocate gradient buffers (one per layer)
		SetLength(d_Gradients, NumLayers);
		for i := 0 to NumLayers - 1 do
			d_Gradients[i].Allocate(SeqLen * BatchSize, EmbedDim);
		
		// Allocate output gradient buffer
		d_OutputGrad.Allocate(SeqLen * BatchSize, EmbedDim);
		
		IsAllocated := True;
	except
		on E: Exception do
		begin
			// Cleanup any partial allocations
			Release;
			raise Exception.CreateFmt('TGPUBatchBuffers allocation failed: %s', [E.Message]);
		end;
	end;
end;

procedure TGPUBatchBuffers.Release;
var
	i: Integer;
begin
	if not IsAllocated then
		Exit;
	
	// Release all buffers
	d_Input.Release;
	d_OutputGrad.Release;
	
	for i := 0 to High(d_Activations) do
		d_Activations[i].Release;
	SetLength(d_Activations, 0);
	
	for i := 0 to High(d_Gradients) do
		d_Gradients[i].Release;
	SetLength(d_Gradients, 0);
	
	IsAllocated := False;
	BatchSize := 0;
	SeqLen := 0;
	EmbedDim := 0;
	NumLayers := 0;
end;

function TGPUBatchBuffers.IsValid: Boolean;
var
	i: Integer;
begin
	Result := False;
	
	if not IsAllocated then
		Exit;
	
	if not d_Input.IsValid then
		Exit;
	
	if not d_OutputGrad.IsValid then
		Exit;
	
	for i := 0 to High(d_Activations) do
		if not d_Activations[i].IsValid then
			Exit;
	
	for i := 0 to High(d_Gradients) do
		if not d_Gradients[i].IsValid then
			Exit;
	
	Result := True;
end;

function TGPUBatchBuffers.GetTotalVRAMUsage: SIZE_T;
var
	i: Integer;
begin
	Result := 0;
	
	if not IsAllocated then
		Exit;
	
	Result := Result + d_Input.Size + d_OutputGrad.Size;
	
	for i := 0 to High(d_Activations) do
		Result := Result + d_Activations[i].Size;
	
	for i := 0 to High(d_Gradients) do
		Result := Result + d_Gradients[i].Size;
end;

end.
