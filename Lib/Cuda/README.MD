# Dolphin CUDA Implementation

## Overview

Dolphin uses NVIDIA CUDA to accelerate neural network operations on compatible GPUs. The implementation follows a **hybrid precision** strategy: **Double (FP64) on CPU, Single (FP32) on GPU**, with intelligent caching and memory management to minimize transfer overhead.

## Architecture Strategy

### Memory Management Philosophy

1. **Precision Conversion**
   - CPU operates in `Double` precision (64-bit) for maximum accuracy
   - GPU operates in `Single` precision (32-bit) for performance
   - Conversion happens at transfer boundaries (H2D and D2H)

2. **Pooled Memory Allocation**
   - GPU memory is managed through `TCUDAMemoryPool`
   - Buffers are reused instead of reallocated
   - Bucketized sizes: 256KB, 1MB, 4MB for optimal reuse
   - Automatic cleanup on epoch/batch boundaries

3. **Smart Caching Strategy**
   - **Weights are cached**: Registered via `RegisterWeight()` and kept resident on GPU
   - **Activations are NOT cached**: Transient data is pooled but not cached
   - Cache hit/miss tracking for diagnostics (`GetCacheStats()`)

### Transfer Optimization

```
┌─────────────┐
│  CPU (FP64) │
└──────┬──────┘
       │ H2D (once per weight)
       ▼
┌─────────────┐
│  GPU (FP32) │ ◄──── Weights stay resident
│   Cache     │ ◄──── Device-to-device ops
└──────┬──────┘
       │ D2H (only when CPU needs result)
       ▼
┌─────────────┐
│  CPU (FP64) │
└─────────────┘
```

**Key Optimizations:**
- Upload weights **once** at model initialization
- Use `MatMulDeviceToDevice` for GPU-to-GPU operations (no transfers)
- Download results **only when CPU consumer requires them**
- Track transfers with tags (`ttMatMulA`, `ttMatMulB`, `ttMatMulC`, etc.) for profiling
- Optional GPU-resident loss/grad (`UseGPULoss`) to keep the final head and cross-entropy on device

### Configuration

```pascal
TCUDAMathConfig = record
  MinFLOPs: Int64;          // Threshold for GPU dispatch (default: 50M FLOPs)
  UseMemoryPool: Boolean;    // Always True for buffer reuse
  MatMulBlockDim: Integer;   // Block size for matrix ops (default: 16)
  DispatchLog: Boolean;      // Log CPU/GPU routing decisions
  ProfileKernels: Boolean;   // Enable kernel timing with sync
end;
```

## API Reference

### High-Level Operations

#### Matrix Multiplication

```pascal
// Automatic CPU/GPU dispatch based on FLOPs
class function MatMul(const A, B: TDoubleMatrix; TransposeA: Boolean): TDoubleMatrix;

// Force GPU execution with H2D/D2H transfers
class function MatMulCUDA(const A, B: TDoubleMatrix; TransposeA: Boolean): TDoubleMatrix;

// GPU-direct: no transfers, result stays on GPU
class function MatMulDeviceToDevice(
  const d_A, d_B: TDeviceMatrix;
  TransposeA, TransposeB: Boolean;
  out d_C: TDeviceMatrix): Boolean;
```

**When to use:**
- `MatMul`: Default choice, auto-selects CPU or GPU
- `MatMulCUDA`: Force GPU even for small matrices
- `MatMulDeviceToDevice`: Chain GPU ops without CPU roundtrip

#### Softmax

```pascal
// Row-wise softmax with temperature
class function SoftmaxRow(const X: TDoubleMatrix; Temperature: Single = 1.0): TDoubleMatrix;

// GPU-direct softmax (no transfers)
class function SoftmaxRowGPUDirect(
  d_In, d_Out: TCUdeviceptr;
  Rows, Cols: Integer;
  Temperature: Single = 1.0): Boolean;
```

### GPU-Resident Operations

These functions keep data on GPU for zero-copy chaining:

```pascal
// Upload matrix to GPU, return device pointer
class function MatrixToDeviceMatrix(const Mat: TDoubleMatrix; out DevMat: TDeviceMatrix): Boolean;

// Apply GELU activation in-place on GPU
class function GELUInplace(var GPUTensor: TGPUTensor): Boolean;

// Scale tensor in-place on GPU
class procedure ScaleInplaceGPU(const d_X: TCUdeviceptr; const N: Integer; const Scale: Single);

// Add bias row-wise on GPU
class function AddBiasRowGPU(var GPUTensor: TGPUTensor; const d_Bias: TCUdeviceptr): Boolean;

// Download GPU tensor to CPU
class function GPUTensorToMatrix(const GPUTensor: TGPUTensor): TDoubleMatrix;

// Release GPU tensor memory
class procedure FreeGPUTensor(var GPUTensor: TGPUTensor);
class procedure FreeDeviceMatrix(var DevMat: TDeviceMatrix);
```

### Cache Management

```pascal
// Register a weight matrix for persistent caching
class procedure RegisterWeight(Mat: TDoubleMatrix; d_Ptr: TCUdeviceptr);

// Clear all cached pointers (doesn't free memory - weak reference cache)
class procedure ClearGPUCache;

// Get cache hit/miss statistics
class function GetCacheStats: string;
```

### Diagnostics

```pascal
// Get transfer statistics
class function GetTransferStats: TCUDATransferStats;

// Get detailed diagnostic report
class function GetDiagnosticReport: string;

// Get top N transfer sources by byte count
class function GetTopTransferTags(N: Integer = 5): string;

// Reset all statistics
class procedure ResetTransferStats;
class procedure ResetTaggedStats;
```

## CUDA Kernels

### Build Instructions

You should download and install NVIDIA's SDK in order to be able to compile the `.cu` file to generate the PTX file to be loaded by the framework. For this purpose you don't need to install everything like NSight, having the nvcc compiler is enough. In this folder we already have a pre-compiled PTX file ready to be used, so if you don't intend to make any change to the `.cu` file it can be used for both Windows and Linux compatible OS. 

PTX is an intermediate, text-based assembly representation that the NVIDIA driver JIT-compiles at runtime into GPU-specific machine code (SASS).

If you need to compile the cuda file, please go to: https://developer.nvidia.com/cuda-downloads

```bash
# Compile to PTX
nvcc -arch=compute_86 --ptx -O3 -lineinfo PascalGPT_MathKernels.cu -o PascalGPT_MathKernels.ptx

# Or use the batch file
.\CompileCuda2PTX.bat .\PascalGPT_MathKernels.cu
```

### Available Kernels

#### Matrix Operations

| Kernel | Purpose | Precision |
|--------|---------|-----------|
| `MatMulKernel` | C = A × B (standard) | FP32 |
| `MatMulKernel_TransposeA` | C = A<sup>T</sup> × B (for Q = Input<sup>T</sup> × Weights) | FP32 |
| `MatMulKernel_TransposeB` | C = A × B<sup>T</sup> (for Scores = Q × K<sup>T</sup>) | FP32 |
| `TransposeKernel` | Matrix transpose with shared memory tiling | FP32 |

#### Element-wise Operations

| Kernel | Purpose | Precision |
|--------|---------|-----------|
| `ElemAddKernel` | C = A + B | FP32 |
| `ElemSubKernel` | C = A - B | FP32 |
| `ElemMulKernel` | C = A * B (Hadamard) | FP32 |
| `ElemDivKernel` | C = A / B | FP32 |
| `ElemAddInplaceKernel` | A += B | FP32 |
| `ElemSubInplaceKernel` | A -= B | FP32 |
| `ElemMulInplaceKernel` | A *= B | FP32 |
| `ElemDivInplaceKernel` | A /= B | FP32 |
| `ScaleInplaceKernel` | X *= scale | FP32 |
| `add_elementwise` | C = A + B (gradient accumulation) | FP32 |

#### Activation Functions

| Kernel | Purpose | Precision |
|--------|---------|-----------|
| `ReLUKernel` | ReLU activation (in-place) | FP32 |
| `ReLUBackwardKernel` | ReLU gradient | FP32 |
| `SigmoidKernel` | Sigmoid activation (in-place) | FP32 |
| `SigmoidBackwardKernel` | Sigmoid gradient | FP32 |
| `TanhKernel` | Tanh activation (in-place) | FP32 |
| `TanhBackwardKernel` | Tanh gradient | FP32 |
| `GELUKernel` | GELU activation (tanh approx, in-place) | FP32 |
| `GELUBackwardKernel` | GELU gradient | FP32 |
| `SwishKernel` | Swish activation (in-place) | FP32 |
| `SwishBackwardKernel` | Swish gradient | FP32 |
| `LeakyReLUKernel` | Leaky ReLU activation (in-place) | FP32 |
| `LeakyReLUBackwardKernel` | Leaky ReLU gradient | FP32 |
| `ELUKernel` | ELU activation (in-place) | FP32 |
| `ELUBackwardKernel` | ELU gradient | FP32 |
| `SELUKernel` | SELU activation (in-place) | FP32 |
| `SELUBackwardKernel` | SELU gradient | FP32 |

#### Softmax & Cross-Entropy

| Kernel | Purpose | Precision |
|--------|---------|-----------|
| `SoftmaxRowKernel_Temp` | Row-wise softmax with temperature | FP32 |
| `SoftmaxBackwardKernel` | Softmax backward pass | FP32 |
| `softmax_backward_row` | Row-wise softmax gradient | FP32 |
| `CrossEntropyForwardKernel` | Cross-entropy loss computation | FP32 |
| `CrossEntropyBackwardKernel` | Cross-entropy gradient | FP32 |

When `Training.UseGPULoss=true`, PascalGPT uses the cross-entropy kernels to compute
loss and logits gradients directly on GPU. This avoids CPU roundtrips after the final
linear layer and improves training throughput.

#### Layer Normalization

| Kernel | Purpose | Precision |
|--------|---------|-----------|
| `LayerNormForwardKernel` | Layer normalization forward | FP32 |
| `LayerNormBackwardKernel` | LayerNorm gradient | FP32 |

#### Bias Operations

| Kernel | Purpose | Precision |
|--------|---------|-----------|
| `AddBiasRowKernel` | Add bias to each row | FP32 |
| `AddBiasColKernel` | Add bias to each column | FP32 |

#### Positional Encoding

| Kernel | Purpose | Precision |
|--------|---------|-----------|
| `RoPEKernel` | Rotary Position Embeddings (in-place) | FP32 |

#### Optimizer

| Kernel | Purpose | Precision |
|--------|---------|-----------|
| `AdamWKernel` | AdamW optimizer step with weight decay | FP32 |

### Kernel Launch Methods

```pascal
// 1D kernel launch (single dimension grid)
class procedure LaunchKernel1D(
  Func: TCUfunction;
  GridDimX, BlockDimX: Cardinal;
  Params: array of Pointer;
  SharedMemBytes: Cardinal = 0);

// 2D kernel launch (for matrix operations)
class procedure LaunchKernel2D(
  Func: TCUfunction;
  GridDimX, GridDimY, BlockDimX, BlockDimY: Cardinal;
  Params: array of Pointer;
  SharedMemBytes: Cardinal = 0);
```

## Usage Example: Feed-Forward Network

```pascal
// GPU-optimized FFN forward pass (minimal transfers)
procedure ForwardGPU(const X: TDoubleMatrix);
var
  d_X, d_H, d_Y: TGPUTensor;
begin
  // Upload input once
  MatrixToGPUTensor(X, d_X);
  
  // First matmul on GPU (W1 is cached)
  MatMulGPUWithCachedB(d_X, W1, False, d_H);
  
  // Apply GELU in-place (no transfer)
  GELUInplace(d_H);
  
  // Second matmul on GPU (W2 is cached)
  MatMulGPUWithCachedB(d_H, W2, False, d_Y);
  
  // Download result only when needed
  Result := GPUTensorToMatrix(d_Y);
  
  // Cleanup
  FreeGPUTensor(d_X);
  FreeGPUTensor(d_H);
  FreeGPUTensor(d_Y);
end;
```

## Performance Metrics

### Timing

All timing uses `TStopwatch` from `System.Diagnostics` for sub-millisecond precision:

```pascal
sw := TStopwatch.StartNew;
// ... GPU operation ...
sw.Stop;
TimeMs := sw.Elapsed.TotalMilliseconds;
```

### Statistics Tracked

- **Transfer counts**: H2D and D2H per operation type
- **Transfer bytes**: Total data moved to/from GPU
- **Transfer time**: Wall-clock time for copies
- **Compute time**: Kernel execution time
- **Cache hit rate**: Percentage of cached lookups
- **Transfer overhead**: Percent of time spent on transfers vs compute

### Calibration

```pascal
// Auto-detect optimal GPU dispatch threshold
TCUDAMath.CalibrateThresholds;

// Find best block size for matrix multiplication
TCUDAMath.CalibrateBlockSizes;
```

## Memory Flow Example

```
Step 1: Initialize (once per model)
  CPU:  Weight_W1 (64-bit) ──────H2D──────► GPU: d_W1 (32-bit, cached)
  CPU:  Weight_W2 (64-bit) ──────H2D──────► GPU: d_W2 (32-bit, cached)

Step 2: Forward Pass (per batch)  
  CPU:  Input_X (64-bit)   ──────H2D──────► GPU: d_X (32-bit, pooled)
                                             GPU: d_H = d_X @ d_W1
                                             GPU: d_H = GELU(d_H)
                                             GPU: d_Y = d_H @ d_W2
  CPU:  Output_Y (64-bit)  ◄─────D2H─────── GPU: d_Y (32-bit, pooled)

Step 3: Cleanup (per batch)
  Pool returns: d_X, d_H, d_Y (reused in next batch)
  Cache keeps:  d_W1, d_W2 (persistent until ClearGPUCache)
```

## FLOPs-Based Dispatch

Operations are routed to GPU based on computational intensity:

```pascal
FLOPs = M × N × K  // For matrix multiply C[M,N] = A[M,K] × B[K,N]

if FLOPs >= Config.MinFLOPs then
  UseGPU  // Benefit outweighs transfer overhead
else
  UseCPU  // Too small, CPU is faster
```

Default threshold: **50M FLOPs** (~370×370×370 matmul)

## Thread Safety

- `TCUDAMemoryPool` uses `TCriticalSection` for thread-safe buffer management
- Cache operations are protected by critical sections
- Transfer stats use atomic increment operations

## VRAM Safety

- Minimum 256MB free VRAM required before caching weights
- Pool tracks all active allocations
- `GetPoolStatus` reports memory usage

## License

Part of the PascalGPT project. See main repository for licensing.
