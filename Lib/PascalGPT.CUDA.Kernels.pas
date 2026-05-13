{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	Nvidia CUDA kernels for PascalGPT

	# PascalGPT.CUDA.Kernels v0.11.1  API: 2025-11-11

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	=============================================================================== }
unit PascalGPT.CUDA.Kernels;

interface

uses
	System.Classes,
	System.SysUtils,
	PascalGPT.Types,
	PascalGPT.CUDA;

const
	// === Follow names exactly as they are in the .cu ===
	KERNEL_MATMUL = 'MatMulKernel';
	KERNEL_MATMUL_TRANSPA = 'MatMulKernel_TransposeA';
	KERNEL_MATMUL_TRANSPB = 'MatMulKernel_TransposeB';
	KERNEL_ELEM_ADD = 'ElemAddKernel';
	KERNEL_ELEM_SUB = 'ElemSubKernel';
	KERNEL_ELEM_MUL = 'ElemMulKernel';
	KERNEL_ELEM_DIV = 'ElemDivKernel';

	KERNEL_ELEM_ADD_INPLACE = 'ElemAddInplaceKernel';
	KERNEL_ELEM_SUB_INPLACE = 'ElemSubInplaceKernel';
	KERNEL_ELEM_MUL_INPLACE = 'ElemMulInplaceKernel';
	KERNEL_ELEM_DIV_INPLACE = 'ElemDivInplaceKernel';

	KERNEL_ROPE = 'RoPEKernel';

	KERNEL_SOFTMAX_TEMP = 'SoftmaxRowKernel_Temp';
	KERNEL_SOFTMAX_BACKWARD = 'softmax_backward_row';
	KERNEL_CROSS_ENTROPY_FORWARD = 'CrossEntropyForwardKernel';
	KERNEL_CROSS_ENTROPY_BACKWARD = 'CrossEntropyBackwardKernel';

	KERNEL_ADD_BIAS_ROW = 'AddBiasRowKernel';
	KERNEL_ADD_BIAS_COL = 'AddBiasColKernel';
	KERNEL_SCALE_INPLACE = 'ScaleInplaceKernel';
	KERNEL_TRANSPOSE = 'TransposeKernel';

	KERNEL_ADAMW = 'AdamWKernel';

	// Activations
	KERNEL_RELU = 'ReLUKernel';
	KERNEL_SIGMOID = 'SigmoidKernel';
	KERNEL_TANH = 'TanhKernel';
	KERNEL_GELU = 'GELUKernel';
	KERNEL_GELU_BACKWARD = 'GELUBackwardKernel';

	// LayerNorm
	KERNEL_LAYERNORM_FORWARD = 'LayerNormForwardKernel';
	KERNEL_LAYERNORM_BACKWARD = 'LayerNormBackwardKernel';

type
	TCUDAKernelManager = class
	private
		class var FModulePath: String;
		class var FModuleLoaded: Boolean;
		// TCUfunction fields (F{Func}_Kernel)
		class var FMatMul_Kernel: TCUfunction;
		class var FMatMul_TranspA_Kernel: TCUfunction;
		class var FMatMul_TranspB_Kernel: TCUfunction;

		class var FElemAdd_Kernel: TCUfunction;
		class var FElemSub_Kernel: TCUfunction;
		class var FElemMul_Kernel: TCUfunction;
		class var FElemDiv_Kernel: TCUfunction;

		class var FElemAddInplace_Kernel: TCUfunction;
		class var FElemSubInplace_Kernel: TCUfunction;
		class var FElemMulInplace_Kernel: TCUfunction;
		class var FElemDivInplace_Kernel: TCUfunction;

		class var FReLU_Kernel: TCUfunction;
		class var FSigmoid_Kernel: TCUfunction;
		class var FTanh_Kernel: TCUfunction;
		class var FRoPE_Kernel: TCUfunction;

		class var FSoftmaxRow_Temp_Kernel: TCUfunction;
		class var FSoftmaxBackward_Kernel: TCUfunction;
		class var FCrossEntropyForward_Kernel: TCUfunction;
		class var FCrossEntropyBackward_Kernel: TCUfunction;

		class var FAddBiasRow_Kernel: TCUfunction;
		class var FAddBiasCol_Kernel: TCUfunction;

		class var FTranspose_Kernel: TCUfunction;
		class var FAdamW_Kernel: TCUfunction;
		// GELU kernels
		class var FGELU_Kernel: TCUfunction;
		class var FGELUBackward_Kernel: TCUfunction;
		// ScaleInplace kernels
		class var FScaleInplace_Kernel: TCUfunction;
		// LayerNorm kernels
		class var FLayerNormForward_Kernel: TCUfunction;
		class var FLayerNormBackward_Kernel: TCUfunction;	
	public

		class procedure UnloadKernels;
		class procedure Init(const ModuleFile: string); static;
		class function LoadKernels: Boolean; static;

		// Properties for using with delphi calls
		class property MatMul_Kernel: TCUfunction read FMatMul_Kernel;
		class property MatMul_TranspA_Kernel: TCUfunction read FMatMul_TranspA_Kernel;
		class property MatMul_TranspB_Kernel: TCUfunction read FMatMul_TranspB_Kernel;
		
		class property ElemAdd_Kernel: TCUfunction read FElemAdd_Kernel;
		class property ElemSub_Kernel: TCUfunction read FElemSub_Kernel;
		class property ElemMul_Kernel: TCUfunction read FElemMul_Kernel;
		class property ElemDiv_Kernel: TCUfunction read FElemDiv_Kernel;

		class property ElemAddInplace_Kernel: TCUfunction read FElemAddInplace_Kernel;
		class property ElemSubInplace_Kernel: TCUfunction read FElemSubInplace_Kernel;
		class property ElemMulInplace_Kernel: TCUfunction read FElemMulInplace_Kernel;
		class property ElemDivInplace_Kernel: TCUfunction read FElemDivInplace_Kernel;

		class property ReLU_Kernel: TCUfunction read FReLU_Kernel;
		class property Sigmoid_Kernel: TCUfunction read FSigmoid_Kernel;

		class property Tanh_Kernel: TCUfunction read FTanh_Kernel;
		class property RoPE_Kernel: TCUfunction read FRoPE_Kernel;

		class property SoftmaxRow_Temp_Kernel: TCUfunction read FSoftmaxRow_Temp_Kernel;
		class property SoftmaxBackward_Kernel: TCUfunction read FSoftmaxBackward_Kernel;
		class property CrossEntropyForward_Kernel: TCUfunction read FCrossEntropyForward_Kernel;
		class property CrossEntropyBackward_Kernel: TCUfunction read FCrossEntropyBackward_Kernel;

		class property AddBiasRow_Kernel: TCUfunction read FAddBiasRow_Kernel;
		class property AddBiasCol_Kernel: TCUfunction read FAddBiasCol_Kernel;

		class property Transpose_Kernel: TCUfunction read FTranspose_Kernel;
		class property AdamW_Kernel: TCUfunction read FAdamW_Kernel;
		class property GELU_Kernel: TCUfunction read FGELU_Kernel;
		class property GELUBackward_Kernel: TCUfunction read FGELUBackward_Kernel;
		class property ScaleInplace_Kernel: TCUfunction read FScaleInplace_Kernel;
		class property LayerNormForward_Kernel: TCUfunction read FLayerNormForward_Kernel;
		class property LayerNormBackward_Kernel: TCUfunction read FLayerNormBackward_Kernel; 
	end;

type
	T_cuModuleUnload = function(hmod: TCUmodule): TCUresult; stdcall;

var
	cuModuleUnload: T_cuModuleUnload = nil;

const
	PASCALGPT_MATH_PTX = 'PascalGPT_MathKernels.ptx';
	MATMUL_CUBIN = 'PascalGPT_MathKernels.cubin';

implementation

{ TCUDAKernelManager }

class procedure TCUDAKernelManager.Init(const ModuleFile: string);
begin
	FModulePath := ModuleFile;
	FModuleLoaded := False;
end;

class function TCUDAKernelManager.LoadKernels: Boolean;
begin

	if FModuleLoaded then
		Exit;

	if FModulePath = '' then
		raise Exception.Create('TCUDAKernelManager.Init(ModuleFileName) not declared.');

	Result := False;
	try
		TCUDAContext.Initialize;
		TCUDAContext.LoadPTXModule(FModulePath);

		FMatMul_Kernel := TCUDAContext.GetFunction(KERNEL_MATMUL);
		FMatMul_TranspA_Kernel := TCUDAContext.GetFunction(KERNEL_MATMUL_TRANSPA);
		FMatMul_TranspB_Kernel := TCUDAContext.GetFunction(KERNEL_MATMUL_TRANSPB);

		FElemAdd_Kernel := TCUDAContext.GetFunction(KERNEL_ELEM_ADD);
		FElemSub_Kernel := TCUDAContext.GetFunction(KERNEL_ELEM_SUB);
		FElemMul_Kernel := TCUDAContext.GetFunction(KERNEL_ELEM_MUL);
		FElemDiv_Kernel := TCUDAContext.GetFunction(KERNEL_ELEM_DIV);

		FElemAddInplace_Kernel := TCUDAContext.GetFunction(KERNEL_ELEM_ADD_INPLACE);
		FElemSubInplace_Kernel := TCUDAContext.GetFunction(KERNEL_ELEM_SUB_INPLACE);
		FElemMulInplace_Kernel := TCUDAContext.GetFunction(KERNEL_ELEM_MUL_INPLACE);
		FElemDivInplace_Kernel := TCUDAContext.GetFunction(KERNEL_ELEM_DIV_INPLACE);

		FRoPE_Kernel := TCUDAContext.GetFunction(KERNEL_ROPE);

		FSoftmaxRow_Temp_Kernel := TCUDAContext.GetFunction(KERNEL_SOFTMAX_TEMP);
		FSoftmaxBackward_Kernel := TCUDAContext.GetFunction(KERNEL_SOFTMAX_BACKWARD);
		FCrossEntropyForward_Kernel := TCUDAContext.GetFunction(KERNEL_CROSS_ENTROPY_FORWARD);
		FCrossEntropyBackward_Kernel := TCUDAContext.GetFunction(KERNEL_CROSS_ENTROPY_BACKWARD);

		FAddBiasRow_Kernel := TCUDAContext.GetFunction(KERNEL_ADD_BIAS_ROW);
		FAddBiasCol_Kernel := TCUDAContext.GetFunction(KERNEL_ADD_BIAS_COL);
		FScaleInplace_Kernel := TCUDAContext.GetFunction(KERNEL_SCALE_INPLACE);
		FTranspose_Kernel := TCUDAContext.GetFunction(KERNEL_TRANSPOSE);

		FAdamW_Kernel := TCUDAContext.GetFunction(KERNEL_ADAMW);

		// Activations
		FReLU_Kernel := TCUDAContext.GetFunction(KERNEL_RELU);
		FSigmoid_Kernel := TCUDAContext.GetFunction(KERNEL_SIGMOID);
		FTanh_Kernel := TCUDAContext.GetFunction(KERNEL_TANH);
		// GELU kernels
		FGELU_Kernel := TCUDAContext.GetFunction(KERNEL_GELU);
		FGELUBackward_Kernel := TCUDAContext.GetFunction(KERNEL_GELU_BACKWARD);

		// LayerNorm kernels
		FLayerNormForward_Kernel := TCUDAContext.GetFunction(KERNEL_LAYERNORM_FORWARD);
		FLayerNormBackward_Kernel := TCUDAContext.GetFunction(KERNEL_LAYERNORM_BACKWARD);

		FModuleLoaded := true;
	finally
		Result := FModuleLoaded;
	end;

end;

class procedure TCUDAKernelManager.UnloadKernels;
begin
	if not FModuleLoaded then
		Exit;

	FMatMul_Kernel := nil;
	FMatMul_TranspA_Kernel := nil;
	FMatMul_TranspB_Kernel := nil;

	FElemAdd_Kernel := nil;
	FElemSub_Kernel := nil;
	FElemMul_Kernel := nil;
	FElemDiv_Kernel := nil;

	FElemAddInplace_Kernel := nil;
	FElemSubInplace_Kernel := nil;
	FElemMulInplace_Kernel := nil;
	FElemDivInplace_Kernel := nil;

	FRoPE_Kernel := nil;

	FReLU_Kernel := nil;
	FSigmoid_Kernel := nil;
	FTanh_Kernel := nil;

	FSoftmaxRow_Temp_Kernel := nil;
	FSoftmaxBackward_Kernel := nil;
	FCrossEntropyForward_Kernel := nil;
	FCrossEntropyBackward_Kernel := nil;

	FAddBiasRow_Kernel := nil;
	FAddBiasCol_Kernel := nil;

	FTranspose_Kernel := nil;
	FAdamW_Kernel := nil;
	FGELU_Kernel := nil;
	FGELUBackward_Kernel := nil;
	FScaleInplace_Kernel := nil;
	FLayerNormForward_Kernel := nil;
	FLayerNormBackward_Kernel := nil;

	TCUDAContext.UnloadModule;
	FModuleLoaded := False;
end;

end.
