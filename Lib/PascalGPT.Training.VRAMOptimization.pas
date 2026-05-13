{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

		PascalGPT VRAM Optimization Helper

	# PascalGPT.Training.VRAMOptimization v0.02.1  API: 2026-02-05

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	The MrMath library (represented by Matrix.pas) provides core matrix operations
	such as Create(rows, cols). Source:	https://github.com/mikerabat/mrmath/wiki

	Provides easy-to-use functions for:
	- Gradient Accumulation (micro-batch processing)
	- Gradient Checkpointing (aggressive cache clearing)
	- Mixed Precision Training (gradient scaling)

	Usage: Call ProcessTrainingStep() instead of manual forward/backward
	=============================================================================== }
unit PascalGPT.Training.VRAMOptimization;

interface

uses
	System.SysUtils,
	System.Math,
	Matrix,
	PascalGPT.Types,
  PascalGPT.Helpers,
  PascalGPT.Model;

type
  TVRAMOptimizationHelper = class
  public
    // Clear all model caches for gradient checkpointing
    class procedure ClearAllModelCaches(Model: TPascalGPTModel);
    
    // Unscale gradients for mixed precision training
    class procedure UnscaleGradients(Model: TPascalGPTModel; ScaleFactor: Single);
    
    // Check if gradient update should happen (based on accumulation steps)
    class function ShouldUpdateWeights(StepIdx, AccumulationSteps: Integer): Boolean;
    
    // Calculate micro-batch size
    class function GetMicroBatchSize(TotalBatchSize, AccumulationSteps: Integer): Integer;
  end;

implementation

{ TVRAMOptimizationHelper }

class procedure TVRAMOptimizationHelper.ClearAllModelCaches(Model: TPascalGPTModel);
var
  i: Integer;
begin
  if not Assigned(Model) then Exit;
{
	// Clear transformer block caches
	for i := 0 to Model.Configuration.NumLayers - 1 do
		if Assigned(Model.TransformerBlocks[i]) then
			Model.TransformerBlocks[i].ClearCache;

	// Note: Embedding layer does not have ClearCache - skip it

	// Clear final layer caches
	if Assigned(Model.FinalLayerNorm) then
		Model.FinalLayerNorm.ClearCache;
	if Assigned(Model.FinalLinearLayer) then
		Model.FinalLinearLayer.ClearCache;

}
end;

class procedure TVRAMOptimizationHelper.UnscaleGradients(Model: TPascalGPTModel; ScaleFactor: Single);
var
  Tensors: TArray<TTrainableTensor>;
  i: Integer;
  UnscaleFactor: Single;
  Y, X: Integer;
  P: PDouble;
begin
  if ScaleFactor <= 0 then Exit;
  
  UnscaleFactor := 1.0 / ScaleFactor;
  Tensors := Model.TrainableTensors;
  
  for i := 0 to Length(Tensors) - 1 do
  begin
    if Assigned(Tensors[i].Grad) then
    begin
      for Y := 0 to Tensors[i].Grad.Height - 1 do
      begin
				P := Tensors[i].Grad.ScanRow(Y);
        for X := 0 to Tensors[i].Grad.Width - 1 do
        begin
          P^ := P^ * UnscaleFactor;
          Inc(P);
        end;
      end;
    end;
  end;
end;

class function TVRAMOptimizationHelper.ShouldUpdateWeights(StepIdx, AccumulationSteps: Integer): Boolean;
begin
  // Update weights after all accumulation steps complete
  // StepIdx is 0-based, so update when StepIdx = AccumulationSteps - 1
  Result := (StepIdx + 1) >= AccumulationSteps;
end;

class function TVRAMOptimizationHelper.GetMicroBatchSize(TotalBatchSize, AccumulationSteps: Integer): Integer;
begin
  if AccumulationSteps <= 0 then
    AccumulationSteps := 1;
	Result := Max(1, TotalBatchSize div AccumulationSteps);
end;

end.
