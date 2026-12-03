// Reference: 256-bin histogram of the low byte of n ints (hist zeroed by the harness).
// Per-block privatized histogram in shared memory, merged with one atomic per bin.
#define BINS 256

__global__ void histogram(const int* in, unsigned* hist, int n) {
    __shared__ unsigned local[BINS];
    for (int b = threadIdx.x; b < BINS; b += blockDim.x) local[b] = 0;
    __syncthreads();

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        atomicAdd(&local[in[i] & (BINS - 1)], 1u);
    __syncthreads();

    for (int b = threadIdx.x; b < BINS; b += blockDim.x)
        if (local[b]) atomicAdd(&hist[b], local[b]);
}
