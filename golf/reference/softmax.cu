// Reference: row-wise softmax of a rows x cols matrix. One block per row.
// Numerically stable: subtract the row max before exponentiating.
__device__ float block_reduce(float v, float* scratch, bool is_max) {
    unsigned lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xffffffff, v, off);
        v = is_max ? fmaxf(v, o) : v + o;
    }
    if (lane == 0) scratch[wid] = v;
    __syncthreads();
    if (wid == 0) {
        unsigned nw = (blockDim.x + 31) / 32;
        v = lane < nw ? scratch[lane] : (is_max ? -INFINITY : 0.0f);
        for (int off = 16; off > 0; off >>= 1) {
            float o = __shfl_down_sync(0xffffffff, v, off);
            v = is_max ? fmaxf(v, o) : v + o;
        }
        if (lane == 0) scratch[0] = v;
    }
    __syncthreads();
    float r = scratch[0];
    __syncthreads();
    return r;
}

__global__ void softmax(const float* in, float* out, int rows, int cols) {
    __shared__ float scratch[32];
    const float* x = in + (size_t)blockIdx.x * cols;
    float* y = out + (size_t)blockIdx.x * cols;

    float m = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, x[c]);
    m = block_reduce(m, scratch, true);

    float s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += __expf(x[c] - m);
    s = block_reduce(s, scratch, false);

    float inv = 1.0f / s;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) y[c] = __expf(x[c] - m) * inv;
}
