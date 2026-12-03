// Neighbouring lanes read neighbouring floats: one warp, one 128-byte segment.
__global__ void coalesced_load(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = in[i] * 2.0f;
}
