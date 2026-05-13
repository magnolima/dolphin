// PascalGPT_MathKernels.cu
// Build to a single PTX with all kernels.
// nvcc -arch=compute_86 --ptx -O3 -lineinfo PascalGPT_MathKernels.cu -o PascalGPT_MathKernels.ptx
// (adjust compute_xx/sm_xx to your GPU)

#include <float.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>

// Unit direction table for 3 bits (8 directions in a unit circle)
// 0: 0°, 1: 45°, 2: 90°, 3: 135°, 4: 180°, 5: 225°, 6: 270°, 7: 315°
__constant__ float POLAR_LOOKUP_X[8] = {1.0f, 0.707f, 0.0f, -0.707f, -1.0f, -0.707f, 0.0f, 0.707f};
__constant__ float POLAR_LOOKUP_Y[8] = {0.0f, 0.707f, 1.0f, 0.707f, 0.0f, -0.707f, -1.0f, -0.707f};

// We packed 10 three-bit values ​​into a uint32 (30 bits used, 2 remaining)
#define PACK_SIZE 10

extern "C" {

// =====================================================================
// KERNEL 1: COMPRESSION (Call after calculating K and V)
// =====================================================================
__global__ void kernel_compress_kv_3bit(
    const float* __restrict__ input,      
    uint32_t* __restrict__ packed_indices, 
    float* __restrict__ magnitudes,       
    int total_elements) 
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int chunk_idx = i;
    int start_offset = chunk_idx * PACK_SIZE;

    if (start_offset + PACK_SIZE > total_elements) return;

    float sum_sq = 0.0f;
    float vals[PACK_SIZE];

    #pragma unroll
    for(int j=0; j < PACK_SIZE; j++) {
        vals[j] = input[start_offset + j];
        sum_sq += vals[j] * vals[j];
    }
    float mag = sqrtf(sum_sq + 1e-9f);
    magnitudes[chunk_idx] = mag;

    uint32_t packed = 0;
    #pragma unroll
    for(int j=0; j < PACK_SIZE; j++) {
        float normalized = vals[j] / mag;
        uint32_t idx = (uint32_t)((normalized + 1.0f) * 3.5f); 
        if (idx > 7) idx = 7;
        packed |= (idx << (j * 3));
    }
    packed_indices[chunk_idx] = packed;
}

// =======================================================================
// KERNEL 2: QUANTIZED ATTENTION (Replaces MatMul in the inference of Q*K)
// =======================================================================
__global__ void kernel_quantized_attention_3bit(
    const float* __restrict__ Q,           
    const uint32_t* __restrict__ K_packed, 
    const float* __restrict__ K_mags,      
    float* __restrict__ output,            
    int dim, int seq_len) 
{
    int h = blockIdx.y; 
    int s = blockIdx.x * blockDim.x + threadIdx.x; 
    
    if (s >= seq_len) return;

    float score = 0.0f;
    int num_chunks = dim / PACK_SIZE;

    for (int c = 0; c < num_chunks; c++) {
        int q_offset = h * dim + (c * PACK_SIZE);
        int k_offset = (h * seq_len * num_chunks) + (s * num_chunks) + c;

        uint32_t packed_val = K_packed[k_offset];
        float mag = K_mags[k_offset];

        #pragma unroll
        for (int j = 0; j < PACK_SIZE; j++) {
            uint32_t angle_idx = (packed_val >> (j * 3)) & 0x7;
            float k_unpacked = mag * POLAR_LOOKUP_X[angle_idx];
            score += Q[q_offset + j] * k_unpacked;
        }
    }

    output[h * seq_len + s] = score * rsqrtf((float)dim);
}

// ===================== Standard MatMul (C = A * B) =====================
__global__ void MatMulKernel(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C,
                             int M, int N, int K)
{
    // C[M x N] = A[M x K] * B[K x N]
    constexpr int BLOCK = 16;
    __shared__ float As[BLOCK][BLOCK];
    __shared__ float Bs[BLOCK][BLOCK];

    int row = blockIdx.y * BLOCK + threadIdx.y;
    int col = blockIdx.x * BLOCK + threadIdx.x;

    float acc = 0.0f;
    for (int t = 0; t < (K + BLOCK - 1) / BLOCK; ++t) {
        int aRow = row;
        int aCol = t * BLOCK + threadIdx.x;
        int bRow = t * BLOCK + threadIdx.y;
        int bCol = col;
        
        As[threadIdx.y][threadIdx.x] = (aRow < M && aCol < K) ? A[aRow * K + aCol] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bRow < K && bCol < N) ? B[bRow * N + bCol] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int e = 0; e < BLOCK; ++e)
            acc += As[threadIdx.y][e] * Bs[e][threadIdx.x];
        __syncthreads();
    }

    if (row < M && col < N)
        C[row * N + col] = acc;
}

// ===================== Transposed A MatMul (C = A^T * B) =====================
// Critical for Attention Mechanism (Q = Input^T * Weights)
__global__ void MatMulKernel_TransposeA(const float* __restrict__ A,
                                        const float* __restrict__ B,
                                        float* __restrict__ C,
                                        int M, int N, int K)
{
    // Operation: C = A^T * B
    // Dimensions mapping:
    // Result C is [M x N]
    // Raw A is [K x M] (Since A^T is M x K)
    // Raw B is [K x N]
    
    constexpr int BLOCK = 16;
    __shared__ float As[BLOCK][BLOCK];
    __shared__ float Bs[BLOCK][BLOCK];

    // 'row' and 'col' are coordinates in the Result Matrix C
    int row = blockIdx.y * BLOCK + threadIdx.y; // Range [0..M]
    int col = blockIdx.x * BLOCK + threadIdx.x; // Range [0..N]

    float acc = 0.0f;

    // Iterate over K (the inner dimension)
    for (int t = 0; t < (K + BLOCK - 1) / BLOCK; ++t) {
        
        // 1. Load Tile from A (Transposed view)
        // We need (A^T)[row, k]. This maps to Raw A[k, row].
        // Inside the tile, we load a BLOCKxBLOCK chunk.
        // We want As[ty][tx] to correspond to A^T elements.
        
        // k_curr is the K index for the current thread in the tile loading phase
        int k_load_idx = t * BLOCK + threadIdx.x; 
        int m_load_idx = blockIdx.y * BLOCK + threadIdx.y; // explicit row of C (col of Raw A)

        // Raw A has width M. We access row 'k_load_idx' and col 'm_load_idx'
        if (k_load_idx < K && m_load_idx < M)
            As[threadIdx.y][threadIdx.x] = A[k_load_idx * M + m_load_idx];
        else
            As[threadIdx.y][threadIdx.x] = 0.0f;

        // 2. Load Tile from B (Standard view)
        // We need B[k, col].
        int bRow = t * BLOCK + threadIdx.y;
        int bCol = col;
        
        if (bRow < K && bCol < N)
            Bs[threadIdx.y][threadIdx.x] = B[bRow * N + bCol];
        else
            Bs[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        // 3. Compute dot product for this tile
        #pragma unroll
        for (int e = 0; e < BLOCK; ++e)
			acc += As[threadIdx.y][e] * Bs[e][threadIdx.x];
            
        __syncthreads();
    }

    if (row < M && col < N)
        C[row * N + col] = acc;
}

// ===================== Transposed B MatMul (C = A * B^T) =====================
// Critical for Attention Scores (Scores = Q * K^T)
__global__ void MatMulKernel_TransposeB(const float* __restrict__ A,
                                        const float* __restrict__ B,
                                        float* __restrict__ C,
                                        int M, int N, int K)
{
    // Operation: C = A * B^T
    // A is [M x K]
    // B is [N x K] (Since B^T is K x N)
    // C is [M x N]

    constexpr int BLOCK = 16;
    __shared__ float As[BLOCK][BLOCK];
    __shared__ float Bs[BLOCK][BLOCK];

    int row = blockIdx.y * BLOCK + threadIdx.y; // Range [0..M]
    int col = blockIdx.x * BLOCK + threadIdx.x; // Range [0..N]

    float acc = 0.0f;

    for (int t = 0; t < (K + BLOCK - 1) / BLOCK; ++t) {
        
        // 1. Load Tile from A (Standard)
        // A[row, k]
        int aRow = row;
        int aCol = t * BLOCK + threadIdx.x; // k
        
        if (aRow < M && aCol < K)
            As[threadIdx.y][threadIdx.x] = A[aRow * K + aCol];
        else
            As[threadIdx.y][threadIdx.x] = 0.0f;
        
        int load_k = t * BLOCK + threadIdx.y;
        int load_col = blockIdx.x * BLOCK + threadIdx.x;
        
        if (load_col < N && load_k < K)
            Bs[threadIdx.y][threadIdx.x] = B[load_col * K + load_k];
        else
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
            
        __syncthreads();

        #pragma unroll
        for (int e = 0; e < BLOCK; ++e)
            acc += As[threadIdx.y][e] * Bs[e][threadIdx.x];
        __syncthreads();
    }

    if (row < M && col < N)
        C[row * N + col] = acc;
}

// ===================== Elementwise ops =====================

__global__ void ElemAddKernel(const float* A, const float* B, float* C, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) C[i] = A[i] + B[i];
}
__global__ void ElemSubKernel(const float* A, const float* B, float* C, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) C[i] = A[i] - B[i];
}
__global__ void ElemMulKernel(const float* A, const float* B, float* C, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) C[i] = A[i] * B[i];
}
__global__ void ElemDivKernel(const float* A, const float* B, float* C, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) C[i] = A[i] / B[i];
}

// In-place variants
__global__ void ElemAddInplaceKernel(float* A, const float* B, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) A[i] += B[i];
}
__global__ void ElemSubInplaceKernel(float* A, const float* B, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) A[i] -= B[i];
}
__global__ void ElemMulInplaceKernel(float* A, const float* B, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) A[i] *= B[i];
}
__global__ void ElemDivInplaceKernel(float* A, const float* B, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) A[i] /= B[i];
}

// ===================== Activations =====================

// ---- ReLU ----
__global__ void ReLUKernel(float* A, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) A[i] = A[i] < 0.0f ? 0.0f : A[i];
}

__global__ void ReLUBackwardKernel(const float* dout, const float* x, float* dx, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) dx[i] = dout[i] * (x[i] > 0.0f ? 1.0f : 0.0f);
}

// ---- Sigmoid ----
__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__global__ void SigmoidKernel(float* A, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) A[i] = fast_sigmoid(A[i]);
}

__global__ void SigmoidBackwardKernel(const float* dout, const float* out, float* dx, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        float s = out[i]; 
        dx[i] = dout[i] * s * (1.0f - s);
    }
}

// ---- Tanh ----
__global__ void TanhKernel(float* A, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) A[i] = tanhf(A[i]);
}

__global__ void TanhBackwardKernel(const float* dout, const float* out, float* dx, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        float t = out[i]; 
        dx[i] = dout[i] * (1.0f - (t * t));
    }
}

// ---- Swish (SILU) ----
__global__ void SwishKernel(float* A, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        float val = A[i];
        A[i] = val * fast_sigmoid(val);
    }
}

__global__ void SwishBackwardKernel(const float* dout, const float* x, float* dx, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        float val = x[i];
        float s = fast_sigmoid(val);
        dx[i] = dout[i] * (s * (1.0f + val * (1.0f - s)));
    }
}

// ---- LeakyReLU ----
__global__ void LeakyReLUKernel(float* A, int size) {
    const float alpha = 0.01f;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) A[i] = A[i] > 0.0f ? A[i] : alpha * A[i];
}

__global__ void LeakyReLUBackwardKernel(const float* dout, const float* x, float* dx, int size) {
    const float alpha = 0.01f;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) dx[i] = dout[i] * (x[i] > 0.0f ? 1.0f : alpha);
}

// ---- ELU ----
__global__ void ELUKernel(float* A, int size) {
    const float alpha = 1.0f;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        float x = A[i];
        A[i] = x > 0.0f ? x : alpha * (__expf(x) - 1.0f);
    }
}

__global__ void ELUBackwardKernel(const float* dout, const float* x, float* dx, int size) {
    const float alpha = 1.0f;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        float val = x[i];
        dx[i] = dout[i] * (val > 0.0f ? 1.0f : alpha * __expf(val));
    }
}

// ---- SELU ----
__global__ void SELUKernel(float* A, int size) {
    const float alpha = 1.6732632423543772848170429916717f;
    const float lambda = 1.0507009873554804934193349852946f;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        float x = A[i];
        A[i] = lambda * (x > 0.0f ? x : alpha * (__expf(x) - 1.0f));
    }
}

__global__ void SELUBackwardKernel(const float* dout, const float* x, float* dx, int size) {
    const float alpha = 1.6732632423543772848170429916717f;
    const float lambda = 1.0507009873554804934193349852946f;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        float val = x[i];
        dx[i] = dout[i] * (lambda * (val > 0.0f ? 1.0f : alpha * __expf(val)));
    }
}

// ===================== Softmax (row-wise, in-place) =====================
extern "C" __global__ void SoftmaxRowKernel_Temp(
    const float* __restrict__ logits,
    float* __restrict__ output,
    int rows, int cols,
    float temperature)
{
    extern __shared__ float sdata[]; // size: blockDim.x
    int row = blockIdx.x;
    if (row >= rows) return;

    float invTemp = 1.0f / temperature;
    float localMax = -FLT_MAX;

    // Step 1: find max for numerical stability (per row)
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        float v = logits[row * cols + j];
        if (v > localMax) localMax = v;
    }

    // Reduce max across threads in the block
    sdata[threadIdx.x] = localMax;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset)
            sdata[threadIdx.x] = fmaxf(sdata[threadIdx.x], sdata[threadIdx.x + offset]);
        __syncthreads();
    }

    float rowMax = sdata[0];

    // Step 2: exponentiate with clamp and accumulate sum
    float localSum = 0.0f;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        float z = (logits[row * cols + j] - rowMax) * invTemp;
        z = fminf(fmaxf(z, -80.0f), 80.0f);
        float e = expf(z);

        // Store the unnormalized probability in global memory
        output[row * cols + j] = e;

        localSum += e;
    }

    // Reduce sum across threads
    sdata[threadIdx.x] = localSum;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset)
            sdata[threadIdx.x] += sdata[threadIdx.x + offset];
        __syncthreads();
    }

    float sumAll = sdata[0] + 1e-12f;

    // Step 3: normalize
    for (int j = threadIdx.x; j < cols; j += blockDim.x)
        output[row * cols + j] = output[row * cols + j] / sumAll;
}


// ===================== Bias add (in-place) =====================
__global__ void AddBiasRowKernel(float* A, const float* bias, int rows, int cols) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows && j < cols) {
        A[i * cols + j] += bias[j];
    }
}

__global__ void AddBiasColKernel(float* A, const float* bias, int rows, int cols) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows && j < cols) {
        A[i * cols + j] += bias[i];
    }
}

// ===================== Transpose =====================
__global__ void TransposeKernel(const float* __restrict__ A,
                                float* __restrict__ AT,
                                int rows, int cols)
{
    constexpr int TILE = 16;
    __shared__ float tile[TILE][TILE + 1];

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;

    if (y < rows && x < cols)
        tile[threadIdx.y][threadIdx.x] = A[y * cols + x];
    __syncthreads();

    int tx = blockIdx.y * TILE + threadIdx.x;
    int ty = blockIdx.x * TILE + threadIdx.y;

    if (ty < cols && tx < rows)
        AT[ty * rows + tx] = tile[threadIdx.x][threadIdx.y];
}

// ===================== LayerNorm =====================
__global__ void LayerNormForwardKernel(
    const float* input, const float* gamma, const float* beta, float* output,
    float* mean_cache, float* rstd_cache, int batch_seq, int embed_dim, float epsilon) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_seq) return;
    
    const float* x = input + idx * embed_dim;
    float* y = output + idx * embed_dim;
    
    float sum = 0.0f;
    for (int i = 0; i < embed_dim; i++) sum += x[i];
    float mean = sum / embed_dim;
    mean_cache[idx] = mean;

    float var_sum = 0.0f;
    for (int i = 0; i < embed_dim; i++) {
        float diff = x[i] - mean;
        var_sum += diff * diff;
    }
    float variance = var_sum / embed_dim;
    float rstd = rsqrtf(variance + epsilon);
    rstd_cache[idx] = rstd;
    
    for (int i = 0; i < embed_dim; i++) {
        y[i] = (x[i] - mean) * rstd * gamma[i] + beta[i];
    }
}

__global__ void LayerNormBackwardKernel(const float* dout, const float* input, const float* gamma,
    const float* mean_cache, const float* rstd_cache, float* dinput, float* dgamma, float* dbeta,
    int batch_seq, int embed_dim) {
    // ... [Copy content from original file] ...
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_seq) return;
    const float* x = input + idx * embed_dim;
    const float* dy = dout + idx * embed_dim;
    float* dx = dinput + idx * embed_dim;
    
    float mean = mean_cache[idx];
    float rstd = rstd_cache[idx];
    for (int i = 0; i < embed_dim; i++) {
        float xhat = (x[i] - mean) * rstd;
        atomicAdd(&dgamma[i], dy[i] * xhat);
        atomicAdd(&dbeta[i], dy[i]);
    }
    float sum1 = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < embed_dim; i++) {
        float xhat = (x[i] - mean) * rstd;
        sum1 += dy[i] * gamma[i];
        sum2 += dy[i] * gamma[i] * xhat;
    }
    for (int i = 0; i < embed_dim; i++) {
        float xhat = (x[i] - mean) * rstd;
        dx[i] = (dy[i] * gamma[i] - sum1 / embed_dim - xhat * sum2 / embed_dim) * rstd;
    }
}

__global__ void SoftmaxBackwardKernel(const float* dout, const float* softmax_out, float* dinput,
    int batch_size, int vocab_size) {
    // ... [Copy content from original file] ...
    int row = blockIdx.x;
    int col = threadIdx.x + blockIdx.y * blockDim.x;
    if (row >= batch_size || col >= vocab_size) return;
    int idx = row * vocab_size + col;
    float s = softmax_out[idx];
    float dy = dout[idx];
    __shared__ float sum_cache[256];
    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        local_sum += dout[row * vocab_size + i] * softmax_out[row * vocab_size + i];
    }
    sum_cache[threadIdx.x] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sum_cache[threadIdx.x] += sum_cache[threadIdx.x + stride];
        __syncthreads();
    }
    float dot_product = sum_cache[0];
    dinput[idx] = s * (dy - dot_product);
}

__global__ void CrossEntropyForwardKernel(const float* logits, const int* targets, float* losses,
    int batch_size, int vocab_size) {
    // ... [Copy content from original file] ...
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;
    int target = targets[idx];
    
    if (target == -100) {
        losses[idx] = 0.0f;
        return;
    }
    
    const float* logit_row = logits + idx * vocab_size;
    float max_logit = logit_row[0];
    for (int i = 1; i < vocab_size; i++) max_logit = fmaxf(max_logit, logit_row[i]);
    float sum_exp = 0.0f;
    for (int i = 0; i < vocab_size; i++) sum_exp += expf(logit_row[i] - max_logit);
    float log_sum_exp = logf(sum_exp) + max_logit;
    losses[idx] = log_sum_exp - logit_row[target];
}

__global__ void CrossEntropyBackwardKernel(const float* logits, const int* targets, float* dlogits,
    int batch_size, int vocab_size) {
    // ... [Copy content from original file] ...
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int batch_idx = idx / vocab_size;
    int token_idx = idx % vocab_size;
    if (batch_idx >= batch_size) return;
    int target = targets[batch_idx];
    
    if (target == -100) {
        dlogits[idx] = 0.0f;
        return;
    }
    
    const float* logit_row = logits + batch_idx * vocab_size;
    float max_logit = logit_row[0];
    for (int i = 1; i < vocab_size; i++) max_logit = fmaxf(max_logit, logit_row[i]);
    float sum_exp = 0.0f;
    for (int i = 0; i < vocab_size; i++) sum_exp += expf(logit_row[i] - max_logit);
    float softmax = expf(logit_row[token_idx] - max_logit) / sum_exp;
    dlogits[idx] = softmax - (token_idx == target ? 1.0f : 0.0f);
}


// ===================== Optimizer Kernels =====================
__global__ void AdamWKernel(
    float* __restrict__ weight,
    const float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    int size,
    float learning_rate,
    float beta1,
    float beta2,
    float epsilon,
    float weight_decay,
    float bias_corr1,  // Pre-computed: 1.0 / (1.0 - beta1^step)
    float bias_corr2   // Pre-computed: 1.0 / (1.0 - beta2^step)
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float g = grad[idx];

    // 1. Update biased first moment estimate
    // m = beta1 * m + (1 - beta1) * g
    float m_t = beta1 * m[idx] + (1.0f - beta1) * g;
    m[idx] = m_t;

    // 2. Update biased second raw moment estimate
    // v = beta2 * v + (1 - beta2) * g^2
    float v_t = beta2 * v[idx] + (1.0f - beta2) * (g * g);
    v[idx] = v_t;

    // 3. Apply bias correction (using pre-computed values)
    float m_hat = m_t * bias_corr1;
    float v_hat = v_t * bias_corr2;

    // 4. Compute update term
    float update = m_hat / (sqrtf(v_hat) + epsilon);

    // 5. Apply Weight Decay (AdamW)
    // Branchless version to avoid divergence
    update += weight_decay * weight[idx];

    // 6. Update weights
    weight[idx] -= learning_rate * update;
}

// ---- GELU (tanh approximation, like many Transformer impls) ----
// gelu(x) = 0.5*x*(1 + tanh( sqrt(2/pi) * (x + 0.044715*x^3) ))
__device__ __forceinline__ float gelu_tanh(float x) {
    const float k0 = 0.7978845608028654f;   // sqrt(2/pi)
    const float k1 = 0.044715f;
    float x3 = x * x * x;
    float u  = k0 * (x + k1 * x3);
    float t  = tanhf(u);
    return 0.5f * x * (1.0f + t);
}

__global__ void GELUKernel(float* A, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) A[i] = gelu_tanh(A[i]);
}

// ---- Optional: GELU backward (if you want full GPU training path) ----
// d/dx gelu(x) using tanh approximation:
// gelu'(x) = 0.5*(1+t) + 0.5*x*(1-t^2)*du/dx
// u = k0*(x + k1*x^3)  => du/dx = k0*(1 + 3*k1*x^2)
__device__ __forceinline__ float gelu_tanh_grad(float x) {
    const float k0 = 0.7978845608028654f;   // sqrt(2/pi)
    const float k1 = 0.044715f;

    float x2 = x * x;
    float x3 = x2 * x;

    float u  = k0 * (x + k1 * x3);
    float t  = tanhf(u);
    float sech2 = 1.0f - t * t;             // 1 - tanh(u)^2
    float du_dx = k0 * (1.0f + 3.0f * k1 * x2);

    return 0.5f * (1.0f + t) + 0.5f * x * sech2 * du_dx;
}

// dout, x -> dx  (x must be the *pre-GELU* activation you cached)
__global__ void GELUBackwardKernel(const float* dout, const float* x, float* dx, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) dx[i] = dout[i] * gelu_tanh_grad(x[i]);
}

// ===================== RoPE Kernel =====================
extern "C" __global__
void RoPEKernel(float* M, const float* inv_freq, int head_dim, int seq_len, int position_offset) 
{
    // Grid matches (pairs x seq_len)
    // blockIdx.x handles pairs (0 .. head_dim/2 - 1)
    // blockIdx.y handles sequence position (0 .. seq_len - 1)
    
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y * blockDim.y + threadIdx.y;

    if (pair_idx >= (head_dim / 2) || t >= seq_len) return;

    // Calculate indices for the pair
    // M is [Row=SeqLen, Col=HeadDim] in row-major
    int col0 = 2 * pair_idx;
    int col1 = col0 + 1;
    
    int idx0 = t * head_dim + col0;
    int idx1 = t * head_dim + col1;

    float freq = inv_freq[pair_idx];
    float pos = (float)(position_offset + t);
    float theta = pos * freq;
    
    float sin_theta, cos_theta;
    __sincosf(theta, &sin_theta, &cos_theta);

    float x0 = M[idx0];
    float x1 = M[idx1];

    // Rotation:
    // x0' = x0*cos - x1*sin
    // x1' = x0*sin + x1*cos
    M[idx0] = x0 * cos_theta - x1 * sin_theta;
    M[idx1] = x0 * sin_theta + x1 * cos_theta;
}

// scale_inplace.cu
extern "C" __global__
void ScaleInplaceKernel(float* x, int n, float scale)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        x[i] *= scale;
    }
}

// ===================== Element-wise Addition =====================
// Used for accumulating gradients in tensor slice operations
extern "C" __global__
void add_elementwise(const float* __restrict__ A, const float* __restrict__ B, float* C, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        C[i] = A[i] + B[i];
    }
}

// ===================== Softmax Backward (Row-wise) =====================
// Backward pass for row-wise softmax: dL/dX = dL/dY * (Y - sum(dL/dY * Y))
// where Y is the softmax output, dL/dY is the upstream gradient
extern "C" __global__
void softmax_backward_row(
    const float* __restrict__ softmax_out,  // [rows * cols] - softmax output from forward pass
    const float* __restrict__ grad_output,  // [rows * cols] - upstream gradient
    float* __restrict__ grad_input,         // [rows * cols] - output gradient w.r.t. input
    int rows, int cols)
{
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    if (row >= rows) return;

    // Each thread computes its element's contribution to the dot product
    float local_dot = 0.0f;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        int idx = row * cols + j;
        local_dot += grad_output[idx] * softmax_out[idx];
    }

    // Reduce dot product across threads
    sdata[threadIdx.x] = local_dot;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset)
            sdata[threadIdx.x] += sdata[threadIdx.x + offset];
        __syncthreads();
    }

    float dot_product = sdata[0];

    // Compute gradient: grad_input = softmax * (grad_output - dot_product)
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        int idx = row * cols + j;
        grad_input[idx] = softmax_out[idx] * (grad_output[idx] - dot_product);
    }
}

} // extern "C"