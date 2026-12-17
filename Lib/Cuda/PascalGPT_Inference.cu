// Dolphin inference. All kernels use 128 threads per block and F32 storage.
// Matrices are row-major. Absolute positions index the resident KV cache.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <float.h>

constexpr int threads = 128;

// Normalize SafeTensors storage once when binding weights. Conv1D matrices
// arrive as [inputs, outputs]. GPU projections read [outputs, inputs].
extern "C" __global__ void import_weight(const void *src, float *dst, int rows,
                                         int cols, int type, int transpose) {
    size_t i = size_t(blockIdx.x) * threads + threadIdx.x;
    if (i >= size_t(rows) * cols) return;
    size_t j = transpose ? (i % cols) * rows + i / cols : i;
    if (type == 1)
        dst[j] = __half2float(static_cast<const __half *>(src)[i]);
    else if (type == 2)
        dst[j] = __uint_as_float(unsigned(static_cast<const unsigned short *>(src)[i]) << 16);
    else if (type == 3) {
        // GGML Q8_0: one FP16 scale followed by 32 signed bytes.
        const auto *block = static_cast<const signed char *>(src) + (i / 32) * 34;
        dst[j] = __half2float(*reinterpret_cast<const __half *>(block)) * block[2 + i % 32];
    }
    else
        dst[j] = static_cast<const float *>(src)[i];
}

extern "C" __global__ void learned_embed(const int *ids, const float *table, float *x,
                                         int width, int start, const float *positions) {
    size_t row = blockIdx.x;
    for (int col = threadIdx.x; col < width; col += threads)
        x[row * width + col] = table[size_t(ids[row]) * width + col]
                             + positions[(start + row) * width + col];
}

template<bool maximum = false>
__device__ float reduce(float x) {
    __shared__ float values[threads];
    int lane = threadIdx.x;
    values[lane] = x;
    __syncthreads();
    for (int step = threads / 2; step; step /= 2) {
        if (lane < step) {
            float other = values[lane + step];
            values[lane] = maximum ? fmaxf(values[lane], other) : values[lane] + other;
        }
        __syncthreads();
    }
    float result = values[0];
    __syncthreads();
    return result;
}

extern "C" __global__ void embed(const int *ids, const float *table, float *x,
                                 int width, int start, int absolutePE) {
    size_t row = blockIdx.x;
    for (int col = threadIdx.x; col < width; col += threads) {
        float value = table[size_t(ids[row]) * width + col];
        if (absolutePE) {
            // Dolphin fixes sinusoidal APE at 10000. Only RoPE uses rope_theta.
            float angle = (start + row) * powf(10000.f, -float(col & ~1) / width);
            value += (col & 1) ? cosf(angle) : sinf(angle);
        }
        x[row * width + col] = value;
    }
}

extern "C" __global__ void layer_norm(const float *x, float *out, const float *gain,
                                      const float *bias, int width, float epsilon) {
    size_t base = size_t(blockIdx.x) * width;
    float sum = 0;
    for (int i = threadIdx.x; i < width; i += threads)
        sum += x[base + i];
    float mean = reduce(sum) / width;
    float squares = 0;
    for (int i = threadIdx.x; i < width; i += threads) {
        float delta = x[base + i] - mean;
        squares += delta * delta;
    }
    float scale = rsqrtf(reduce(squares) / width + epsilon);
    for (int i = threadIdx.x; i < width; i += threads)
        out[base + i] = (x[base + i] - mean) * scale * gain[i] + bias[i];
}

// Activation IDs match TActivation in PascalGPT.Inference.Model.
__device__ float activate(float x, int kind) {
    switch (kind) {
        case 1: return 0.5f * x * (1.f + tanhf(0.7978845608f * (x + 0.044715f * x*x*x)));
        case 2: return fmaxf(0.f, x);
        case 3: return x / (1.f + expf(-x));
        case 4: return x > 0 ? x : 0.01f * x;
        case 5: return x > 0 ? x : expm1f(x);
        case 6: return 1.050700987f * (x > 0 ? x : 1.673263242f * expm1f(x));
        default: return x;
    }
}

extern "C" __global__ void linear(const float *x, const float *weight, const float *bias,
                                  float *out, int inputs, int outputs, int kind, int residual) {
    // One warp per output. K/V can be written directly to the cache.
    int lane = threadIdx.x % 32;
    size_t col = size_t(blockIdx.x) * (threads / 32) + threadIdx.x / 32;
    if (col >= outputs) return;
    size_t row = blockIdx.y;
    float dot = 0;
    for (int i = lane; i < inputs; i += 32)
        dot += x[row * inputs + i] * weight[col * inputs + i];
    for (int step = 16; step; step /= 2)
        dot += __shfl_down_sync(0xffffffff, dot, step);
    if (lane == 0) {
        size_t index = row * outputs + col;
        float value = activate(dot + (bias ? bias[col] : 0.f), kind);
        out[index] = residual ? out[index] + value : value;
    }
}

__device__ void rotate_pair(float *pair, float sine, float cosine) {
    float a = pair[0], b = pair[1];
    pair[0] = a * cosine - b * sine;
    pair[1] = b * cosine + a * sine;
}

extern "C" __global__ void rope(float *q, float *newKeys, int width, int headDim,
                                int start, float theta) {
    size_t row = blockIdx.x;
    for (int i = threadIdx.x * 2; i < width; i += 2 * threads) {
        float angle = (start + row) * powf(theta, -float(i % headDim) / headDim);
        float sine, cosine;
        sincosf(angle, &sine, &cosine);
        size_t index = row * width + i;
        rotate_pair(q + index, sine, cosine);
        rotate_pair(newKeys + index, sine, cosine);
    }
}

extern "C" __global__ void attention(const float *q, const float *keys, const float *values,
                                     float *out, int width, int headDim, int start, int causal) {
    // One block per query/head/output tile. Normalize incrementally across
    // key tiles so scratch space is independent of the context length.
    __shared__ float scores[threads];
    int lane = threadIdx.x;
    int channel = blockIdx.z * threads + lane;
    size_t head = size_t(blockIdx.x) * headDim;
    size_t query = size_t(blockIdx.y) * width + head;
    int end = start + (causal ? blockIdx.y + 1 : gridDim.y);
    float peak = -FLT_MAX, denom = 0, weighted = 0;
    for (int base = 0; base < end; base += threads) {
        int count = min(threads, end - base);
        float score = -FLT_MAX;
        if (lane < count) {
            size_t key = size_t(base + lane) * width + head;
            float dot = 0;
            for (int i = 0; i < headDim; ++i)
                dot += q[query + i] * keys[key + i];
            score = dot * rsqrtf(float(headDim));
        }
        float nextPeak = fmaxf(peak, reduce<true>(score));
        float rescale = expf(peak - nextPeak);
        float p = lane < count ? expf(score - nextPeak) : 0.f;
        scores[lane] = p;
        denom = denom * rescale + reduce(p);
        if (channel < headDim) {
            weighted *= rescale;
            for (int i = 0; i < count; ++i)
                weighted += scores[i] * values[size_t(base + i) * width + head + channel];
        }
        __syncthreads();
        peak = nextPeak;
    }
    if (channel < headDim)
        out[query + channel] = weighted / denom;
}

#include "PascalGPT_Qwen2.cuh"
