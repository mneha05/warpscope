// Each lane reads 32 floats past its neighbour: every lane hits its own
// 128-byte segment and 7/8 of every sector fetched is thrown away.
__global__ void strided_load(const float* in, float* out, int n, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = in[(i * stride) % n] * 2.0f;
}
