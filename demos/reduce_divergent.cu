// Classic interleaved reduction. `tid % (2 * stride)` splits every warp,
// so most lanes sit masked off while a few do the work.
__global__ void reduce_divergent(const float* in, float* out, int n) {
    __shared__ float s[256];
    unsigned tid = threadIdx.x;
    unsigned i = blockIdx.x * blockDim.x + tid;

    s[tid] = (i < n) ? in[i] : 0.0f;
    __syncthreads();

    for (unsigned stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid % (2 * stride) == 0)
            s[tid] += s[tid + stride];
        __syncthreads();
    }

    if (tid == 0) out[blockIdx.x] = s[0];
}
