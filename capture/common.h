// Shared between host (tool.cu) and device (inject.cu).
// Layout must match packer/warpscope/format.py EVENT_DTYPE byte for byte.
#pragma once
#include <stddef.h>
#include <stdint.h>

enum WsEventType : uint8_t {
    WS_GLOBAL_LOAD = 0,
    WS_GLOBAL_STORE = 1,
    WS_SHARED_LOAD = 2,
    WS_SHARED_STORE = 3,
    WS_BRANCH = 4,
    WS_BARRIER_ARRIVE = 5,
    WS_BARRIER_RELEASE = 6,
    WS_EXIT = 7,
};

#pragma pack(push, 1)
struct WsRecord {
    uint32_t seq;       // assigned on the host in arrival order
    uint16_t sm;
    uint16_t warp;      // linear warp id within the launch
    uint32_t instr;     // index into the kernel's instruction table
    uint8_t  type;      // WsEventType
    uint8_t  degree;    // derived by the packer
    uint8_t  sectors;   // derived by the packer
    uint8_t  segments;  // derived by the packer
    uint32_t mask;      // active-lane mask
    uint32_t cta;       // linear block id
    uint64_t base;      // min active address (memory) or taken-lane mask (branch)
    int32_t  offsets[32];
};
#pragma pack(pop)

static_assert(sizeof(WsRecord) == 160, "WsRecord must be 160 bytes to match the .wscope format");
static_assert(offsetof(WsRecord, mask) == 16, "mask must sit at byte 16");
static_assert(offsetof(WsRecord, base) == 24, "base must sit at byte 24");
static_assert(offsetof(WsRecord, offsets) == 32, "offsets must sit at byte 32");
