// Reference: sum of n floats into out[0] (out is zeroed by the harness).
// Grid-stride accumulate, warp shuffle, one atomicAdd per block.
__global__ void reduce(const float* in, float* out, int n) {
    __shared__ float partial[32];
    float v = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        v += in[i];

    unsigned lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffff, v, off);
    if (lane == 0) partial[wid] = v;
    __syncthreads();

    if (wid == 0) {
        v = (lane < (blockDim.x + 31) / 32) ? partial[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) atomicAdd(out, v);
    }
}
