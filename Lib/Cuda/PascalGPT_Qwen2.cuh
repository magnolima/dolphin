// Qwen2 inference kernels: RMSNorm, NeoX-style RoPE, grouped-query attention
// and the SwiGLU product. Include after the shared definitions in
// PascalGPT_Inference.cu (threads, reduce, linear, embed); same conventions:
// 128 threads per block, F32 activations, row-major [rows, features], and the
// KV cache indexed by absolute position.
#pragma once

// One warp reads one Q8_0 block per iteration. Keep each lane's FP32
// accumulation and the reduction order identical to the expanded linear path.
__device__ __forceinline__ float native_value(const void *w, size_t i, int type) {
    if (type == 3) {
        const signed char *b = static_cast<const signed char *>(w) + (i >> 5) * 34;
        return __half2float(*reinterpret_cast<const __half *>(b)) * b[2 + (i & 31)];
    }
    if (type == 2)
        return __uint_as_float(unsigned(static_cast<const unsigned short *>(w)[i]) << 16);
    if (type == 1) return __half2float(static_cast<const __half *>(w)[i]);
    return static_cast<const float *>(w)[i];
}

extern "C" __global__ void native_embed(const int *ids, const void *w, float *out,
                                       int width, int type) {
    size_t row = blockIdx.x;
    for (int i = threadIdx.x; i < width; i += threads)
        out[row * width + i] = native_value(w, size_t(ids[row]) * width + i, type);
}

__device__ __forceinline__ float native_dot(const float *x, const void *w, int inputs,
                                            size_t row, size_t col, int type) {
    int lane = threadIdx.x % 32;
    float dot = 0;
    for (int i = lane; i < inputs; i += 32)
        dot += x[row * inputs + i] * native_value(w, col * inputs + i, type);
    for (int step = 16; step; step /= 2)
        dot += __shfl_down_sync(0xffffffff, dot, step);
    return dot;
}

// The widths are also the strides of the separate row-major destinations.
// K and V already point to the first new cache position. Only gate uses SiLU.
extern "C" __global__ void native_group(const float *x, const void *w, const float *bias,
                                       float *a, float *b, float *c, int inputs,
                                       int first, int other, int outputs, int kind, int type) {
    size_t col = size_t(blockIdx.x) * (threads / 32) + threadIdx.x / 32;
    if (col >= outputs) return;
    size_t row = blockIdx.y;
    float dot = native_dot(x, w, inputs, row, col, type);
    if (threadIdx.x % 32 == 0) {
        float value = dot + (bias ? bias[col] : 0.f);
        if (col < first)
            a[row * first + col] = activate(value, kind);
        else if (col < first + other)
            b[row * other + (col - first)] = value;
        else
            c[row * other + (col - first - other)] = value;
    }
}

extern "C" __global__ void native_linear(const float *x, const void *w, const float *bias,
                                        float *out, int inputs, int outputs, int kind,
                                        int residual, int type) {
    size_t col = size_t(blockIdx.x) * (threads / 32) + threadIdx.x / 32;
    if (col >= outputs) return;
    size_t row = blockIdx.y;
    float dot = native_dot(x, w, inputs, row, col, type);
    if (threadIdx.x % 32 == 0) {
        size_t index = row * outputs + col;
        float value = activate(dot + (bias ? bias[col] : 0.f), kind);
        out[index] = residual ? out[index] + value : value;
    }
}


// Prefill: share a 32-token x 32-channel input tile across four warps.
// Each warp decodes its weights once for all 32 tokens. Keep the lane sums
// and shuffle order of native_dot so even single-token cache checks are exact.
extern "C" __global__ void native_prefill(const float *x, const void *w, const float *bias,
                                         float *a, float *b, float *c, int inputs,
                                         int first, int other, int outputs, int kind, int type,
                                         int rows, int residual) {
    __shared__ float tile[32][32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    size_t col = size_t(blockIdx.x) * (threads / 32) + warp;
    int start = blockIdx.y * 32;
    float sums[32] = {};
    for (int k = 0; k < inputs; k += 32) {
        int i = k + lane;
        for (int r = warp; r < 32; r += threads / 32)
            tile[r][lane] = start + r < rows && i < inputs
                ? x[size_t(start + r) * inputs + i] : 0.f;
        float weight = col < outputs && i < inputs ? native_value(w, col * inputs + i, type) : 0.f;
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 32; ++r)
            sums[r] += tile[r][lane] * weight;
        __syncthreads();
    }
    if (col >= outputs) return;
    float *dest = col < first ? a : (col < first + other ? b : c);
    int stride = col < first ? first : other;
    size_t offset = col < first ? col : (col < first + other ? col - first : col - first - other);
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        float dot = sums[r];
        for (int step = 16; step; step /= 2)
            dot += __shfl_down_sync(0xffffffff, dot, step);
        if (lane == 0 && start + r < rows) {
            size_t idx = size_t(start + r) * stride + offset;
            float value = activate(dot + (bias ? bias[col] : 0.f), col < first ? kind : 0);
            dest[idx] = residual ? dest[idx] + value : value;
        }
    }
}

extern "C" __global__ void qwen_rms_norm(const float *x, float *out, const float *gain,
                                         int width, float epsilon) {
    size_t base = size_t(blockIdx.x) * width;
    float squares = 0;
    for (int i = threadIdx.x; i < width; i += threads) {
        float value = x[base + i];
        squares += value * value;
    }
    float scale = rsqrtf(reduce(squares) / width + epsilon);
    for (int i = threadIdx.x; i < width; i += threads)
        out[base + i] = x[base + i] * scale * gain[i];
}

// HF rotate_half: channel i pairs with i + headDim/2 inside each head.
// Angles use double precision; positions reach 32768 and theta 1e6.
extern "C" __global__ void qwen_rope(float *q, float *newKeys, int heads, int kvHeads,
                                     int headDim, int start, float theta) {
    size_t row = blockIdx.x;
    int half = headDim / 2;
    float *queryRow = q + row * heads * headDim;
    float *keyRow = newKeys + row * kvHeads * headDim;
    for (int p = threadIdx.x; p < (heads + kvHeads) * half; p += threads) {
        int head = p / half, i = p % half;
        float *x = head < heads ? queryRow + size_t(head) * headDim
                                : keyRow + size_t(head - heads) * headDim;
        double angle = double(start + row) * pow(double(theta), -2.0 * i / headDim);
        double sine, cosine;
        sincos(angle, &sine, &cosine);
        float a = x[i], b = x[i + half];
        x[i] = float(a * cosine - b * sine);
        x[i + half] = float(b * cosine + a * sine);
    }
}

// Causal attention with heads / kvHeads query heads sharing one KV head.
// Grid: x = query head, y = new row, z = 128-channel output tile.
extern "C" __global__ void qwen_attention(const float *q, const float *keys, const float *values,
                                          float *out, int heads, int kvHeads, int headDim,
                                          int start) {
    __shared__ float scores[threads];
    int lane = threadIdx.x;
    int channel = blockIdx.z * threads + lane;
    size_t kvWidth = size_t(kvHeads) * headDim;
    size_t query = (size_t(blockIdx.y) * heads + blockIdx.x) * headDim;
    size_t kvHead = size_t(blockIdx.x / (heads / kvHeads)) * headDim;
    int end = start + blockIdx.y + 1;
    float scale = rsqrtf(float(headDim));
    float peak = -FLT_MAX, denom = 0, weighted = 0;
    for (int base = 0; base < end; base += threads) {
        int count = min(threads, end - base);
        float score = -FLT_MAX;
        if (lane < count) {
            const float *key = keys + size_t(base + lane) * kvWidth + kvHead;
            float dot = 0;
            for (int i = 0; i < headDim; ++i)
                dot += q[query + i] * key[i];
            score = dot * scale;
        }
        float nextPeak = fmaxf(peak, reduce<true>(score));
        float rescale = expf(peak - nextPeak);
        float p = lane < count ? expf(score - nextPeak) : 0.f;
        scores[lane] = p;
        denom = denom * rescale + reduce(p);
        if (channel < headDim) {
            weighted *= rescale;
            for (int i = 0; i < count; ++i)
                weighted += scores[i] * values[size_t(base + i) * kvWidth + kvHead + channel];
        }
        __syncthreads();
        peak = nextPeak;
    }
    if (channel < headDim)
        out[query + channel] = weighted / denom;
}

// SwiGLU: gate already holds silu(x Wg^T); multiply by the up projection in place.
extern "C" __global__ void qwen_multiply(float *gate, const float *up, size_t count) {
    size_t i = size_t(blockIdx.x) * threads + threadIdx.x;
    if (i < count) gate[i] *= up[i];
}
