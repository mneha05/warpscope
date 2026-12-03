// Device-side callbacks inserted before instrumented SASS instructions.
// Each callback builds one warp-wide WsRecord and pushes it through the
// NVBit channel. Only the first active lane of the warp pushes.
#include <stdint.h>

#include "utils/channel.hpp"
#include "utils/utils.h"

#include "common.h"

__device__ __forceinline__ uint32_t ws_linear_cta() {
    return blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.x * gridDim.y;
}

__device__ __forceinline__ uint32_t ws_linear_warp() {
    uint32_t tid = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
    uint32_t threads = blockDim.x * blockDim.y * blockDim.z;
    uint32_t warps_per_block = (threads + 31) / 32;
    return ws_linear_cta() * warps_per_block + tid / 32;
}

// Block filter and sampling run on the device so dropped events never touch
// the channel. `sample` keeps every Nth event (approximate, per launch).
__device__ __forceinline__ bool ws_keep(uint32_t cta, uint32_t block_lo, uint32_t block_hi,
                                        uint32_t sample, uint32_t* counter) {
    if (cta < block_lo || cta > block_hi) return false;
    if (sample <= 1) return true;
    return (atomicAdd(counter, 1u) % sample) == 0;
}

// Global and shared loads/stores. `addr` is this lane's effective address
// (generic for global, shared-window offset for shared).
extern "C" __device__ __noinline__ void ws_mem(int pred, uint32_t instr, uint32_t type, uint64_t addr,
                                               uint32_t block_lo, uint32_t block_hi, uint32_t sample,
                                               uint64_t counter_ptr, uint64_t channel_ptr) {
    uint32_t active = __activemask();
    uint32_t mask = __ballot_sync(active, pred);
    if (mask == 0) return;
    int lane = get_laneid();
    int leader = __ffs(mask) - 1;
    uint32_t cta = ws_linear_cta();

    int keep = 0;
    if (lane == leader) keep = ws_keep(cta, block_lo, block_hi, sample, (uint32_t*)counter_ptr);
    keep = __shfl_sync(active, keep, leader);
    if (!keep) return;

    // base = min address over predicated-on lanes (others contribute UINT64_MAX)
    uint64_t base = pred ? addr : ~0ull;
    for (int off = 16; off > 0; off >>= 1) {
        uint64_t other = __shfl_xor_sync(active, base, off);
        int partner = lane ^ off;
        if ((active >> partner) & 1) base = other < base ? other : base;
    }
    base = __shfl_sync(active, base, leader);

    // gather every lane's address on the leader
    int32_t my_off = pred ? (int32_t)(addr - base) : 0;
    WsRecord rec = {};
    for (int l = 0; l < 32; l++) {
        int src = ((active >> l) & 1) ? l : leader;
        int32_t v = __shfl_sync(active, my_off, src);
        rec.offsets[l] = ((mask >> l) & 1) ? v : 0;
    }
    if (lane != leader) return;

    rec.sm = (uint16_t)get_smid();
    rec.warp = (uint16_t)ws_linear_warp();
    rec.instr = instr;
    rec.type = (uint8_t)type;
    rec.mask = mask;
    rec.cta = cta;
    rec.base = base;
    ((ChannelDev*)channel_ptr)->push(&rec, sizeof(WsRecord));
}

// Branches, barriers and exits. For a BRA, `pred` is its guard predicate:
// lanes with pred=1 take the branch, which gives the taken mask.
extern "C" __device__ __noinline__ void ws_ctrl(int pred, uint32_t instr, uint32_t type,
                                                uint32_t block_lo, uint32_t block_hi, uint32_t sample,
                                                uint64_t counter_ptr, uint64_t channel_ptr) {
    uint32_t active = __activemask();
    uint32_t taken = __ballot_sync(active, pred);
    int lane = get_laneid();
    int leader = __ffs(active) - 1;
    if (lane != leader) return;
    uint32_t cta = ws_linear_cta();
    // never sample away barriers or exits: the timeline needs every one
    uint32_t s = (type == WS_BRANCH) ? sample : 1;
    if (!ws_keep(cta, block_lo, block_hi, s, (uint32_t*)counter_ptr)) return;

    WsRecord rec = {};
    rec.sm = (uint16_t)get_smid();
    rec.warp = (uint16_t)ws_linear_warp();
    rec.instr = instr;
    rec.type = (uint8_t)type;
    rec.mask = active;
    rec.cta = cta;
    rec.base = (type == WS_BRANCH) ? (uint64_t)taken : 0;
    ((ChannelDev*)channel_ptr)->push(&rec, sizeof(WsRecord));
}

// Inserted *after* BAR.SYNC so every warp records its release.
extern "C" __device__ __noinline__ void ws_release(int pred, uint32_t instr, uint32_t block_lo,
                                                   uint32_t block_hi, uint64_t counter_ptr,
                                                   uint64_t channel_ptr) {
    ws_ctrl(pred, instr, WS_BARRIER_RELEASE, block_lo, block_hi, 1, counter_ptr, channel_ptr);
}
