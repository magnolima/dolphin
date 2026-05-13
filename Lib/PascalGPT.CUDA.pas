{ ===============================================================================
	Dolphin 🐬 PascalGPT is a Delphi-native framework for building and evaluating
	GPT-style models.
	It's designed for developers who want full control over tokenization, vocabulary,
	and neural network logic — implemented natively in Object Pascal.

	Nvidia High-level mathematical operations for PascalGPT

	Nvidia CUDA management for PascalGPT

	# PascalGPT.CUDA v0.15.2  API: 2026-01-22

	Author: Magno Lima
	Version: 1.0
	Compatible: Delphi 12+

	License: MIT License (see LICENSE file)

	=============================================================================== }
unit PascalGPT.CUDA;

interface

uses
	System.SysUtils,
	System.Classes,
	Winapi.Windows,
	Matrix,
	PascalGPT.Types,
	PascalGPT.CUDA.DeviceAttribute;

const
	CUDA_DLL = 'nvcuda.dll';
	CUDA_SUCCESS = 0;

type
	TCUDAThreshold = record
		MinMatrixSize: Integer; // Tamanho mínimo vantajoso
		OverheadMs: Double; // Overhead médio CPU↔GPU
		CPUGFlopsPerSec: Double; // Performance CPU medida
		GPUGFlopsPerSec: Double; // Performance GPU medida
		LastCalibration: TDateTime; // Última vez que calibrou
	end;

// CUDA Memory Types for Memcpy2D
	CUmemorytype = (
		CU_MEMORYTYPE_HOST = 1,
		CU_MEMORYTYPE_DEVICE = 2,
		CU_MEMORYTYPE_ARRAY = 3,
		CU_MEMORYTYPE_UNIFIED = 4
	);

	CUDA_MEMCPY2D = record
		srcXInBytes: SIZE_T;
		srcY: SIZE_T;
		srcMemoryType: CUmemorytype; // CU_MEMORYTYPE_HOST, _DEVICE, etc.
		srcHost: Pointer;
		srcDevice: TCUdeviceptr;
		srcArray: Pointer; // CUarray (not used here)
		srcPitch: SIZE_T;

		dstXInBytes: SIZE_T;
		dstY: SIZE_T;
		dstMemoryType: CUmemorytype;
		dstHost: Pointer;
		dstDevice: TCUdeviceptr;
		dstArray: Pointer;
		dstPitch: SIZE_T;

		WidthInBytes: SIZE_T;
		Height: SIZE_T;
	end;
	PCUDA_MEMCPY2D = ^CUDA_MEMCPY2D;

type
	TCUDADeviceInfo = record
		DeviceName: string;
		ComputeCapabilityMajor: Integer;
		ComputeCapabilityMinor: Integer;
		DriverVersion: Integer;
		TotalMemory: SIZE_T;
		FreeMemory: SIZE_T;
		MultiProcessorCount: Integer;
		MaxThreadsPerBlock: Integer;
		MaxThreadsPerMultiProcessor: Integer;
		WarpSize: Integer;
		CUDACoresCount: Integer;
		class function Create: TCUDADeviceInfo; static;
  end;
		// CUDA API function types
	T_cuInit = function(Flags: Cardinal): TCUresult; stdcall;
	T_cuDeviceGet = function(out Device: TCUdevice; Ordinal: Integer): TCUresult; stdcall;
	T_cuDeviceGetCount = function(out count: Integer): TCUresult; stdcall;
	T_cuCtxCreate = function(out pctx: TCUcontext; Flags: Cardinal; dev: TCUdevice): TCUresult; stdcall;
	T_cuCtxSetCurrent = function(ctx: TCUcontext): TCUresult; stdcall;
	T_cuModuleLoadData = function(out module: TCUmodule; image: Pointer): TCUresult; stdcall;
	T_cuModuleGetFunction = function(out hfunc: TCUfunction; hmod: TCUmodule; name: PAnsiChar): TCUresult; stdcall;
	T_cuMemAlloc = function(out dptr: TCUdeviceptr; bytesize: SIZE_T): TCUresult; stdcall;
	T_cuMemcpyHtoD = function(dstDevice: TCUdeviceptr; srcHost: Pointer; ByteCount: SIZE_T): TCUresult; stdcall;
	T_cuMemcpyDtoH = function(dstHost: Pointer; srcDevice: TCUdeviceptr; ByteCount: SIZE_T): TCUresult; stdcall;
	T_cuMemcpyDtoD = function(dstDevice: TCUdeviceptr; srcDevice: TCUdeviceptr; ByteCount: SIZE_T): TCUresult; stdcall;
	T_cuMemcpy2D = function(const pCopy: PCUDA_MEMCPY2D): TCUresult; stdcall;
	T_cuLaunchKernel = function(f: TCUfunction; gridX, gridY, gridZ: Cardinal; blockX, blockY, blockZ: Cardinal;
		 sharedMemBytes: Cardinal; hStream: Pointer; kernelParams: Pointer; extra: Pointer): TCUresult; stdcall;
	T_cuCtxSynchronize = function: TCUresult; stdcall;
	T_cuMemFree = function(dptr: TCUdeviceptr): TCUresult; stdcall;
	T_cuMemsetD32 = function(dstDevice: TCUdeviceptr; Value: Cardinal; Count: SIZE_T): TCUresult; stdcall;
	T_cuModuleUnload = function(hmod: TCUmodule): TCUresult; stdcall;
	T_cuCtxDestroy = function(ctx: TCUcontext): TCUresult; stdcall;
	T_cuDriverGetVersion = function(out DriverVersion: Integer): TCUresult; stdcall;
	T_cuMemGetInfo = function(out Free: SIZE_T; out Total: SIZE_T): TCUresult; stdcall;
	T_cuDeviceGetName = function(name: PAnsiChar; Len: Integer; dev: TCUdevice): TCUresult; stdcall;
	T_cuDeviceComputeCapability = function(var major: Integer; var minor: Integer; dev: TCUdevice): TCUresult; stdcall;
	T_cuDeviceGetAttribute = function(var pi: Integer; attrib: Integer; dev: TCUdevice): TCUresult; stdcall;

	TCUDAContext = class
	private
		class var FInitialized: Boolean;
		class var FTargetDeviceIndex: Integer;
		class var FDevice: TCUdevice;
		class var FContext: TCUcontext;
		class var FModule: TCUmodule;
		class var FFatalCudaError: Boolean;
		class var cuInit: T_cuInit;
		class var cuDeviceGet: T_cuDeviceGet;
		class var cuDeviceGetCount: T_cuDeviceGetCount;
		class var cuCtxCreate: T_cuCtxCreate;
		class var cuCtxSetCurrent: T_cuCtxSetCurrent;
		class var cuModuleLoadData: T_cuModuleLoadData;
		class var cuModuleGetFunction: T_cuModuleGetFunction;
		class var cuMemAlloc: T_cuMemAlloc;
		class var cuMemcpyHtoD: T_cuMemcpyHtoD;
		class var cuMemcpyDtoH: T_cuMemcpyDtoH;
		class var cuMemcpyDtoD: T_cuMemcpyDtoD;
		class var cuMemcpy2D: T_cuMemcpy2D;
		class var cuLaunchKernel: T_cuLaunchKernel;
		class var cuCtxSynchronize: T_cuCtxSynchronize;
		class var cuMemFree: T_cuMemFree;
		class var cuMemsetD32: T_cuMemsetD32;
		class var cuModuleUnload: T_cuModuleUnload;
		class var cuCtxDestroy: T_cuCtxDestroy;
		class var cuDriverGetVersion: T_cuDriverGetVersion;
		class var cuMemGetInfo: T_cuMemGetInfo;
		class var cuDeviceGetName: T_cuDeviceGetName;
		class var cuDeviceComputeCapability: T_cuDeviceComputeCapability;
		class var cuDeviceGetAttribute: T_cuDeviceGetAttribute;
		class procedure LoadCudaDLL; static;
		class procedure CheckCudaResult(const Msg: string; Res: TCUresult); static;
	public
		class procedure Initialize; static;
		class procedure Finalize; static;

		class property TargetDeviceIndex: Integer read FTargetDeviceIndex write FTargetDeviceIndex;
		class function GetDeviceCount: Integer; static;
		class function GetDeviceInfo(Ordinal: Integer): TCUDADeviceInfo; overload; static;

		class function GetKernelOrRaise(const name: AnsiString): TCUfunction;
		class procedure LoadPTXModule(const FileName: string); static;
		class procedure LoadCUBINModule(const FileName: string); static;
		class function GetFunction(const KernelName: string): TCUfunction; static;
		class procedure UnloadModule;

		class function AllocateDeviceMemory(SizeBytes: SIZE_T): TCUdeviceptr; static;
		class procedure FreeDeviceMemory(DevicePtr: TCUdeviceptr); static;
		class procedure MemSetD32(DevicePtr: TCUdeviceptr; Value: Cardinal; Count: SIZE_T); static;

		class procedure CopyHostToDevice(DevicePtr: TCUdeviceptr; HostPtr: Pointer; SizeBytes: SIZE_T); static;
		class procedure CopyDeviceToHost(HostPtr: Pointer; DevicePtr: TCUdeviceptr; SizeBytes: SIZE_T); static;
		class procedure CopyDeviceToDevice(DstPtr: TCUdeviceptr; SrcPtr: TCUdeviceptr; SizeBytes: SIZE_T); static;
		class procedure Copy2D(const CopyParam: CUDA_MEMCPY2D); static;

		class procedure LaunchKernel1D(Func: TCUfunction; GridDimX, BlockDimX: Cardinal; Params: array of Pointer;
			 sharedMemBytes: Cardinal = 0); static;

		class procedure LaunchKernel2D(Func: TCUfunction; GridDimX, GridDimY, BlockDimX, BlockDimY: Cardinal;
			 Params: array of Pointer; sharedMemBytes: Cardinal = 0); overload;

		class procedure Synchronize; static;

		//class function CheckedForCUDA: Boolean; static;
		class procedure GetDeviceMemoryInfo(out FreeBytes, TotalBytes: SIZE_T);
		class function GetDeviceInfo: TCUDADeviceInfo; overload;
		// class function GetCudaDriverVersion: Integer; static;
		// class procedure GetDeviceMemoryInfo(out FreeBytes, TotalBytes: SIZE_T); static;
		// class function GetDeviceName: string;
		class property Initialized: Boolean read FInitialized;
		class var IsCUDAAvailable: Boolean;
	end;

implementation

{ TCUDAContext }

class procedure TCUDAContext.LoadCudaDLL;
	function GetProc(Lib: HMODULE; const name: PAnsiChar): Pointer;
	begin
		Result := GetProcAddress(Lib, Name);
		if not Assigned(Result) then
			raise Exception.CreateFmt('Function %s not found in %s', [string(Name), CUDA_DLL]);
	end;

var
	Lib: HMODULE;
begin
	Lib := LoadLibrary(CUDA_DLL);
	if Lib = 0 then
		raise Exception.CreateFmt('%s not found (install CUDA driver).', [CUDA_DLL]);
	@cuInit := GetProc(Lib, 'cuInit');
	@cuDeviceGet := GetProc(Lib, 'cuDeviceGet');
	@cuDeviceGetCount := GetProc(Lib, 'cuDeviceGetCount');
	@cuCtxCreate := GetProc(Lib, 'cuCtxCreate_v2');
	@cuMemAlloc := GetProc(Lib, 'cuMemAlloc_v2');
	@cuCtxDestroy := GetProc(Lib, 'cuCtxDestroy_v2');
	@cuMemcpyHtoD := GetProc(Lib, 'cuMemcpyHtoD_v2');
	@cuMemcpyDtoH := GetProc(Lib, 'cuMemcpyDtoH_v2');
	@cuMemcpyDtoD := GetProc(Lib, 'cuMemcpyDtoD_v2');
	@cuMemcpy2D := GetProc(Lib, 'cuMemcpy2D_v2');
	@cuMemFree := GetProc(Lib, 'cuMemFree_v2');
	@cuMemsetD32 := GetProc(Lib, 'cuMemsetD32_v2');
	@cuCtxSetCurrent := GetProc(Lib, 'cuCtxSetCurrent');
	@cuModuleLoadData := GetProc(Lib, 'cuModuleLoadData');
	@cuModuleGetFunction := GetProc(Lib, 'cuModuleGetFunction');
	@cuLaunchKernel := GetProc(Lib, 'cuLaunchKernel');
	@cuCtxSynchronize := GetProc(Lib, 'cuCtxSynchronize');
	@cuModuleUnload := GetProc(Lib, 'cuModuleUnload');
	@cuDriverGetVersion := GetProc(Lib, 'cuDriverGetVersion');
	@cuMemGetInfo := GetProc(Lib, 'cuMemGetInfo_v2');
	@cuDeviceGetName := GetProc(Lib, 'cuDeviceGetName');
	@cuDeviceComputeCapability := GetProc(Lib, 'cuDeviceComputeCapability');
	@cuDeviceGetAttribute := GetProc(Lib, 'cuDeviceGetAttribute');
end;

class procedure TCUDAContext.CheckCudaResult(const Msg: string; Res: TCUresult);
const
	CUDA_ERRORS: array [0 .. 10] of string = ('CUDA_SUCCESS', 'CUDA_ERROR_INVALID_VALUE', 'CUDA_ERROR_OUT_OF_MEMORY',
		 'CUDA_ERROR_NOT_INITIALIZED', 'CUDA_ERROR_DEINITIALIZED', 'CUDA_ERROR_PROFILER_DISABLED',
		 'CUDA_ERROR_PROFILER_NOT_INITIALIZED', 'CUDA_ERROR_PROFILER_ALREADY_STARTED',
		 'CUDA_ERROR_PROFILER_ALREADY_STOPPED', 'CUDA_ERROR_NO_DEVICE', 'CUDA_ERROR_INVALID_DEVICE');
begin
	if Res <> 0 then
	begin
		if Res = 700 then
		begin
			FFatalCudaError := True;
			IsCUDAAvailable := False;
			raise Exception.CreateFmt('%s failed with code %d (CUDA_ERROR_ILLEGAL_ADDRESS)', [Msg, Res]);
		end;
		if Res = 500 then
			raise Exception.CreateFmt('%s failed with CUDA_ERROR_INVALID_IMAGE (500) - Check PTX compatibility', [Msg])
		else if (Res >= 0) and (Res <= 10) then
			raise Exception.CreateFmt('%s failed with code %d (%s)', [Msg, Res, CUDA_ERRORS[Res]])
		else
			raise Exception.CreateFmt('%s failed with code %d', [Msg, Res]);
	end;
end;

class procedure TCUDAContext.Initialize;
begin
	if FInitialized then
		Exit;

	IsCUDAAvailable := False;
	FFatalCudaError := False;
	try
		LoadCudaDLL;
		CheckCudaResult('cuInit', cuInit(0));
		CheckCudaResult('cuDeviceGet', cuDeviceGet(FDevice, FTargetDeviceIndex));
		CheckCudaResult('cuCtxCreate', cuCtxCreate(FContext, 0, FDevice));
		CheckCudaResult('cuCtxSetCurrent', cuCtxSetCurrent(FContext));
  	IsCUDAAvailable := True;
		FInitialized := True;
	except
		IsCUDAAvailable := False;
	end;
end;

class function TCUDAContext.GetDeviceCount: Integer;
var
	count: Integer;
begin
	if not FInitialized then
		Initialize;
	if not IsCUDAAvailable then
		Exit(0);
	if Assigned(cuDeviceGetCount) then
	begin
		CheckCudaResult('cuDeviceGetCount', cuDeviceGetCount(count));
		Result := count;
	end
	else
		Result := 0;
end;

class function TCUDAContext.GetDeviceInfo(Ordinal: Integer): TCUDADeviceInfo;
var
	SavedDevice: TCUdevice;
begin
	if not FInitialized then
		Initialize;
		
	SavedDevice := FDevice;
	try
		if cuDeviceGet(FDevice, Ordinal) = CUDA_SUCCESS then
			Result := GetDeviceInfo
		else
			Result := TCUDADeviceInfo.Create;
	finally
		FDevice := SavedDevice;
	end;
end;

class procedure TCUDAContext.Finalize;
begin
	if not FInitialized then
		Exit;

	if FModule <> nil then
		cuModuleUnload(FModule);
	if FContext <> nil then
		cuCtxDestroy(FContext);

	FInitialized := False;
end;

// load CUBIN files
class procedure TCUDAContext.LoadCUBINModule(const FileName: string);
var
	FS: TFileStream;
	Buf: TBytes;
	IsPTX: Boolean;
begin

	if ExtractFileExt(FileName) = 'cubin' then
	begin

	Initialize;

	if not FileExists(FileName) then
		raise Exception.CreateFmt('Module file not found: %s', [FileName]);

	FS := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
	try
		SetLength(Buf, FS.Size);
		if FS.Size > 0 then
			FS.ReadBuffer(Buf[0], FS.Size);
	finally
		FS.Free;
	end;

	IsPTX := (Length(Buf) >= 8) and (PAnsiChar(@Buf[0])^ = '.') and
		 (AnsiString(Copy(AnsiString(PAnsiChar(@Buf[0])), 1, 8)) = '.version');

	if IsPTX then
	begin
		SetLength(Buf, Length(Buf) + 1);
		Buf[High(Buf)] := 0;
	end;

	CheckCudaResult('cuCtxSynchronize before cuModuleLoadData', cuCtxSynchronize);

	CheckCudaResult('cuModuleLoadData', cuModuleLoadData(FModule, @Buf[0]));
	end else
		raise Exception.Create('File type must be CUBIN CUDA device binary');
end;

class function TCUDAContext.GetKernelOrRaise(const name: AnsiString): TCUfunction;
var
	Func: TCUfunction;
	Res: TCUresult;
begin
	Res := cuModuleGetFunction(Func, FModule, PAnsiChar(Name));
	if Res <> CUDA_SUCCESS then
		raise Exception.CreateFmt('Kernel "%s" não encontrado no módulo (cuModuleGetFunction=%d). ' +
			 'Confirme o nome no .cu/.ptx/.cubin.', [string(Name), Ord(Res)]);
	Result := Func;
end;

class procedure TCUDAContext.LoadPTXModule(const FileName: string);
var
	PtxData: TBytes;
	FS: TFileStream;
begin
	Initialize;

	if not FileExists(FileName) then
		raise Exception.CreateFmt('PTX file not found: %s', [FileName]);

	FS := TFileStream.Create(FileName, fmOpenRead);
	try
		SetLength(PtxData, FS.Size + 1);
		FS.ReadBuffer(PtxData[0], FS.Size);
	finally
		FS.Free;
	end;

	CheckCudaResult('cuCtxSynchronize before cuModuleLoadData', cuCtxSynchronize);
	CheckCudaResult('cuModuleLoadData', cuModuleLoadData(FModule, @PtxData[0]));
end;

class procedure TCUDAContext.UnloadModule;
begin
	if FModule <> nil then
	begin
		CheckCudaResult('cuCtxSynchronize', cuCtxSynchronize);
		CheckCudaResult('cuModuleUnload', cuModuleUnload(FModule));
		FModule := nil;
	end;
end;

class function TCUDAContext.GetFunction(const KernelName: string): TCUfunction;
var
	Func: TCUfunction;
begin
	if FModule = nil then
		raise Exception.Create('PTX module not loaded');

	CheckCudaResult('cuModuleGetFunction', cuModuleGetFunction(Func, FModule, PAnsiChar(AnsiString(KernelName))));
	Result := Func;
end;

class function TCUDAContext.AllocateDeviceMemory(SizeBytes: SIZE_T): TCUdeviceptr;
var
	DevicePtr: TCUdeviceptr;
begin
	if FFatalCudaError then
		Exit(0);
	CheckCudaResult('cuMemAlloc', cuMemAlloc(DevicePtr, SizeBytes));
	Result := DevicePtr;
end;

class procedure TCUDAContext.FreeDeviceMemory(DevicePtr: TCUdeviceptr);
begin
	if DevicePtr = 0 then
		Exit;
	// After a fatal CUDA error (e.g. illegal address), further CUDA API calls often fail.
	// Best-effort: don't raise during cleanup paths.
	if FFatalCudaError then
		Exit;
	CheckCudaResult('cuMemFree', cuMemFree(DevicePtr));
end;

class procedure TCUDAContext.MemSetD32(DevicePtr: TCUdeviceptr; Value: Cardinal; Count: SIZE_T);
begin
	if FFatalCudaError then
		Exit;
	CheckCudaResult('cuMemsetD32', cuMemsetD32(DevicePtr, Value, Count));
end;

class procedure TCUDAContext.CopyHostToDevice(DevicePtr: TCUdeviceptr; HostPtr: Pointer; SizeBytes: SIZE_T);
begin
	if FFatalCudaError then
		Exit;
	CheckCudaResult('cuMemcpyHtoD', cuMemcpyHtoD(DevicePtr, HostPtr, SizeBytes));
end;

class procedure TCUDAContext.CopyDeviceToHost(HostPtr: Pointer; DevicePtr: TCUdeviceptr; SizeBytes: SIZE_T);
begin
	if FFatalCudaError then
		Exit;
	CheckCudaResult('cuMemcpyDtoH', cuMemcpyDtoH(HostPtr, DevicePtr, SizeBytes));
end;

class procedure TCUDAContext.CopyDeviceToDevice(DstPtr: TCUdeviceptr; SrcPtr: TCUdeviceptr; SizeBytes: SIZE_T);
begin
	if FFatalCudaError then
		Exit;
	CheckCudaResult('cuMemcpyDtoD', cuMemcpyDtoD(DstPtr, SrcPtr, SizeBytes));
end;

class procedure TCUDAContext.Copy2D(const CopyParam: CUDA_MEMCPY2D);
begin
	if FFatalCudaError then
		Exit;
	CheckCudaResult('cuMemcpy2D', cuMemcpy2D(@CopyParam));
end;

class procedure TCUDAContext.LaunchKernel1D(Func: TCUfunction; GridDimX, BlockDimX: Cardinal; Params: array of Pointer;
	 sharedMemBytes: Cardinal = 0);
begin
	if FFatalCudaError then
		Exit;
	CheckCudaResult('cuLaunchKernel', cuLaunchKernel(Func, GridDimX, 1, 1, BlockDimX, 1, 1, sharedMemBytes, nil,
		 @Params[0], nil));
	CheckCudaResult('cuCtxSynchronize', cuCtxSynchronize);
end;

class procedure TCUDAContext.LaunchKernel2D(Func: TCUfunction; GridDimX, GridDimY, BlockDimX, BlockDimY: Cardinal;
	 Params: array of Pointer; sharedMemBytes: Cardinal = 0);
begin
	if FFatalCudaError then
		Exit;
	CheckCudaResult('cuLaunchKernel', cuLaunchKernel(Func, GridDimX, GridDimY, 1, // 2D grid
		 BlockDimX, BlockDimY, 1, // 2D block
		 sharedMemBytes, nil, @Params[0], nil));
	CheckCudaResult('cuCtxSynchronize', cuCtxSynchronize);
end;

class procedure TCUDAContext.Synchronize;
begin
	if FFatalCudaError then
		Exit;
	CheckCudaResult('cuCtxSynchronize', cuCtxSynchronize);
end;

class procedure TCUDAContext.GetDeviceMemoryInfo(out FreeBytes, TotalBytes: SIZE_T);
var
	Info: TCUDADeviceInfo;
begin
	if FFatalCudaError then
	begin
		FreeBytes := 0;
		TotalBytes := 0;
		Exit;
	end;
	Info := GetDeviceInfo;
	FreeBytes := Info.FreeMemory;
	TotalBytes := Info.TotalMemory;
end;

class function TCUDAContext.GetDeviceInfo: TCUDADeviceInfo;
var
	NameBuffer: array [0 .. 255] of AnsiChar;
	FreeBytes, TotalBytes: SIZE_T;
	major, minor: Integer;
	MultiProcessorCount: Integer;
	MaxThreadsPerBlock: Integer;
	MaxThreadsPerMultiProcessor: Integer;
	WarpSize: Integer;
	CoresPerSM: Integer; // <-- NEW LOCAL VARIABLE
begin
	Initialize;

	// Get device name - CORRECTED
	FillChar(NameBuffer, SizeOf(NameBuffer), 0);
	CheckCudaResult('cuDeviceGetName', cuDeviceGetName(@NameBuffer[0], Length(NameBuffer), FDevice));
	Result.DeviceName := string(AnsiString(NameBuffer));

	if not Assigned(cuDeviceGetAttribute) then
	begin
		WriteLn('cuDeviceComputeCapability not available');
		// Use device attributes instead
	end;

	// Try compute capability with device attributes first (more reliable)
	try
		CheckCudaResult('cuDeviceGetAttribute', cuDeviceGetAttribute(major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
			 FDevice));
		CheckCudaResult('cuDeviceGetAttribute', cuDeviceGetAttribute(minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
			 FDevice));
		Result.ComputeCapabilityMajor := major;
		Result.ComputeCapabilityMinor := minor;
	except
		// Fallback to cuDeviceComputeCapability if attributes fail
		on E: Exception do
		begin
			WriteLn('Warning: Using cuDeviceComputeCapability fallback: ' + E.Message);
			if Assigned(cuDeviceComputeCapability) then
			begin
				CheckCudaResult('cuDeviceComputeCapability', cuDeviceComputeCapability(major, minor, FDevice));
				Result.ComputeCapabilityMajor := major;
				Result.ComputeCapabilityMinor := minor;
			end
			else
			begin
				Result.ComputeCapabilityMajor := 0;
				Result.ComputeCapabilityMinor := 0;
			end;
		end;
	end;

	// Get driver version
	CheckCudaResult('cuDriverGetVersion', cuDriverGetVersion(Result.DriverVersion));

	// Get memory info
	CheckCudaResult('cuMemGetInfo', cuMemGetInfo(FreeBytes, TotalBytes));
	Result.FreeMemory := FreeBytes;
	Result.TotalMemory := TotalBytes;

	// Get additional device attributes
	CheckCudaResult('cuDeviceGetAttribute', cuDeviceGetAttribute(MultiProcessorCount,
		 CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, FDevice));
	Result.MultiProcessorCount := MultiProcessorCount;

	CheckCudaResult('cuDeviceGetAttribute', cuDeviceGetAttribute(MaxThreadsPerBlock,
		 CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, FDevice));
	Result.MaxThreadsPerBlock := MaxThreadsPerBlock;

	CheckCudaResult('cuDeviceGetAttribute', cuDeviceGetAttribute(MaxThreadsPerMultiProcessor,
		 CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, FDevice));
	Result.MaxThreadsPerMultiProcessor := MaxThreadsPerMultiProcessor;

	CheckCudaResult('cuDeviceGetAttribute', cuDeviceGetAttribute(WarpSize, CU_DEVICE_ATTRIBUTE_WARP_SIZE, FDevice));
	Result.WarpSize := WarpSize;

	// =================================================================
	// "CUDA Core" is primarily a marketing term. The CUDA Driver API
	// is designed around the hardware's actual architecture, which is
	// organized into Streaming Multiprocessors (SMs). The number of
	// cores within each SM changes significantly between GPU generations
	// (e.g., Kepler, Maxwell, Pascal, Volta, Turing, Ampere).
	// =================================================================

	// Determine the number of CUDA cores per Streaming Multiprocessor (SM)
	// based on the GPU's architecture (Compute Capability).
	case Result.ComputeCapabilityMajor of
		2:
			CoresPerSM := 32; // Fermi (e.g., 2.0, 2.1)
		3:
			CoresPerSM := 192; // Kepler (e.g., 3.0, 3.5, 3.7)
		5:
			CoresPerSM := 128; // Maxwell (e.g., 5.0, 5.2, 5.3)
		6:
			CoresPerSM := 128; // Pascal (e.g., 6.0, 6.1, 6.2)
		7:
			CoresPerSM := 64; // Volta (7.0), Turing (7.5)
		8:
			CoresPerSM := 128; // Ampere (e.g., 8.6, 8.7, 8.9 for RTX 30/40 series)
		9:
			CoresPerSM := 128; // Hopper (9.0)
	else
		// Unknown or unsupported architecture
		CoresPerSM := 0;
		WriteLn(Format('Warning: Unknown compute capability %d.%d. Cannot determine CUDA core count.',
			 [Result.ComputeCapabilityMajor, Result.ComputeCapabilityMinor]));
	end;

	// Calculate the total number of cores
	Result.CUDACoresCount := Result.MultiProcessorCount * CoresPerSM;

	// =================================================================
end;

(*
class function TCUDAContext.CheckedForCUDA: Boolean;
// Checks if CUDA driver DLL can be loaded and initialized successfully
// Returns True if CUDA is installed and available; False otherwise
var
	Lib: HMODULE;
	TempContext: TCUcontext;
	TempDevice: TCUdevice;
	Local_cuInit: T_cuInit;
	Local_cuDeviceGet: T_cuDeviceGet;
	Local_cuCtxCreate: T_cuCtxCreate;
	Local_cuCtxDestroy: T_cuCtxDestroy;
begin
	Result := False;
	IsCUDAAvailable := False;
	Lib := LoadLibrary(CUDA_DLL);
	if Lib = 0 then
		Exit; // DLL not found, CUDA not installed

	try
		@Local_cuInit := GetProcAddress(Lib, 'cuInit');
		@Local_cuDeviceGet := GetProcAddress(Lib, 'cuDeviceGet');
		@Local_cuCtxCreate := GetProcAddress(Lib, 'cuCtxCreate_v2');
		@Local_cuCtxDestroy := GetProcAddress(Lib, 'cuCtxDestroy_v2');

		if not Assigned(Local_cuInit) or not Assigned(Local_cuDeviceGet) or not Assigned(Local_cuCtxCreate) or
			 not Assigned(Local_cuCtxDestroy) then
			Exit; // Required functions not found

		if Local_cuInit(0) <> 0 then
			Exit; // Initialization failed

		if Local_cuDeviceGet(TempDevice, 0) <> 0 then
			Exit; // No device found

		if Local_cuCtxCreate(TempContext, 0, TempDevice) <> 0 then
			Exit; // Context creation failed

		Local_cuCtxDestroy(TempContext);
		Result := True;
		IsCUDAAvailable := True;
	finally
		FreeLibrary(Lib);
	end;
end;
*)

{ TCUDADeviceInfo }

class function TCUDADeviceInfo.Create: TCUDADeviceInfo;
begin
	// Initialize all fields to default values
	Result.DeviceName := '';
	Result.ComputeCapabilityMajor := 0;
	Result.ComputeCapabilityMinor := 0;
	Result.DriverVersion := 0;
	Result.TotalMemory := 0;
	Result.FreeMemory := 0;
	Result.MultiProcessorCount := 0;
	Result.MaxThreadsPerBlock := 0;
	Result.MaxThreadsPerMultiProcessor := 0;
	Result.WarpSize := 0;
end;

initialization

// Optional: Call TCUDAContext.Initialize here if you want auto-init, but better to call explicitly in your app

finalization

TCUDAContext.Finalize;

end.
