// Warp-shuffle reduction: each warp reduces in registers, then one
// warp reduces the 8 partial sums. One barrier, almost no masked lanes.
__global__ void reduce_warp_shuffle(const float* in, float* out, int n) {
    __shared__ float s[32];
    unsigned tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    unsigned i = blockIdx.x * blockDim.x + tid;

    float v = (i < n) ? in[i] : 0.0f;
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffff, v, off);

    if (lane == 0) s[wid] = v;
    __syncthreads();

    if (wid == 0) {
        v = (lane < blockDim.x / 32) ? s[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) out[blockIdx.x] = v;
    }
}
