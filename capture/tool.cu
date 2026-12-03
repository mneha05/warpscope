// Warpscope NVBit tool: records per-warp memory, branch and barrier events
// from a real kernel run into .wsraw + .json files for the packer.
//
//   LD_PRELOAD=./warpscope_nvbit.so ./my_app
//
// Environment:
//   WSCOPE_KERNEL  substring of the kernel name to trace (default: every kernel)
//   WSCOPE_BLOCKS  "lo-hi" linear block range to keep (default: all)
//   WSCOPE_SAMPLE  keep every Nth memory/branch event (default: 1 = all)
//   WSCOPE_OUT     output directory (default: .)
//   WSCOPE_MAX     max launches to trace (default: 1)
//
// Built against NVBit 1.7. Written for Linux + NVIDIA GPU; see README.md.
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "nvbit.h"
#include "nvbit_tool.h"
#include "utils/channel.hpp"

#include "common.h"

#define CHANNEL_SIZE (1l << 22)
#define WS_SENTINEL_TYPE 0xFF

// ---------------------------------------------------------------------------
// configuration

static std::string cfg_kernel;
static uint32_t cfg_block_lo = 0, cfg_block_hi = 0xFFFFFFFFu;
static uint32_t cfg_sample = 1;
static std::string cfg_out = ".";
static int cfg_max_launches = 1;

// ---------------------------------------------------------------------------
// state

struct InstrInfo {
    uint32_t id;
    std::string sass;
    std::string kind;
    int line;  // -1 when no line info
};

struct KernelInfo {
    std::vector<InstrInfo> instrs;
    std::string file;  // source path from line info, if any
};

static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
static std::unordered_set<CUfunction> already_instrumented;
static std::map<CUfunction, KernelInfo> kernels;
static int launches_traced = 0;

static ChannelDev* channel_dev;
static ChannelHost channel_host;
static uint32_t* sample_counter;  // device global for WSCOPE_SAMPLE

static volatile bool recv_running = false;
static volatile bool launch_done = false;
static FILE* raw_out = nullptr;
static uint64_t seq_counter = 0;
static pthread_t recv_thread;

// ---------------------------------------------------------------------------

static void read_config() {
    if (const char* k = getenv("WSCOPE_KERNEL")) cfg_kernel = k;
    if (const char* b = getenv("WSCOPE_BLOCKS")) {
        unsigned lo, hi;
        if (sscanf(b, "%u-%u", &lo, &hi) == 2) { cfg_block_lo = lo; cfg_block_hi = hi; }
        else if (sscanf(b, "%u", &lo) == 1) { cfg_block_lo = cfg_block_hi = lo; }
    }
    if (const char* s = getenv("WSCOPE_SAMPLE")) cfg_sample = (uint32_t)atoi(s) > 0 ? atoi(s) : 1;
    if (const char* o = getenv("WSCOPE_OUT")) cfg_out = o;
    if (const char* m = getenv("WSCOPE_MAX")) cfg_max_launches = atoi(m);
    fprintf(stderr, "[warpscope] kernel=%s blocks=%u-%u sample=%u out=%s\n",
            cfg_kernel.empty() ? "*" : cfg_kernel.c_str(), cfg_block_lo, cfg_block_hi, cfg_sample,
            cfg_out.c_str());
}

void nvbit_at_init() {
    setenv("CUDA_MANAGED_FORCE_DEVICE_ALLOC", "1", 1);
    read_config();
}

static bool wants(const char* name) {
    return cfg_kernel.empty() || strstr(name, cfg_kernel.c_str()) != nullptr;
}

static std::string json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\t': o += "\\t"; break;
            case '\r': break;
            default:
                if ((unsigned char)c < 0x20) { char b[8]; snprintf(b, 8, "\\u%04x", c); o += b; }
                else o += c;
        }
    }
    return o;
}

// ---------------------------------------------------------------------------
// instrumentation

static void add_filter_args(Instr* instr) {
    nvbit_add_call_arg_const_val32(instr, cfg_block_lo);
    nvbit_add_call_arg_const_val32(instr, cfg_block_hi);
}

static void instrument_function(CUcontext ctx, CUfunction func) {
    std::vector<CUfunction> related = nvbit_get_related_functions(ctx, func);
    related.push_back(func);
    KernelInfo& info = kernels[func];

    for (CUfunction f : related) {
        if (!already_instrumented.insert(f).second) continue;
        const std::vector<Instr*>& instrs = nvbit_get_instrs(ctx, f);
        for (Instr* instr : instrs) {
            std::string op = instr->getOpcodeShort();
            auto space = instr->getMemorySpace();
            int type = -1;
            std::string kind;

            if (space == InstrType::MemorySpace::GLOBAL || space == InstrType::MemorySpace::GENERIC) {
                if (instr->isLoad()) { type = WS_GLOBAL_LOAD; kind = "global_load"; }
                else if (instr->isStore()) { type = WS_GLOBAL_STORE; kind = "global_store"; }
            } else if (space == InstrType::MemorySpace::SHARED) {
                if (instr->isLoad()) { type = WS_SHARED_LOAD; kind = "shared_load"; }
                else if (instr->isStore()) { type = WS_SHARED_STORE; kind = "shared_store"; }
            } else if (op == "BRA") {
                type = WS_BRANCH; kind = "branch";
            } else if (op == "BAR") {
                type = WS_BARRIER_ARRIVE; kind = "barrier";
            } else if (op == "EXIT") {
                type = WS_EXIT; kind = "exit";
            }
            if (type < 0) continue;

            InstrInfo ii;
            ii.id = (uint32_t)info.instrs.size();
            ii.sass = instr->getSass();
            ii.kind = kind;
            ii.line = -1;
            char* file = nullptr;
            char* dir = nullptr;
            uint32_t line = 0;
            if (nvbit_get_line_info(ctx, f, instr->getOffset(), &file, &dir, &line)) {
                ii.line = (int)line;
                if (info.file.empty() && file) {
                    info.file = (dir && dir[0]) ? std::string(dir) + "/" + file : std::string(file);
                }
            }
            info.instrs.push_back(ii);

            if (type <= WS_SHARED_STORE) {
                // find the memory reference operand
                int mref = -1;
                for (int i = 0; i < instr->getNumOperands(); i++) {
                    if (instr->getOperand(i)->type == InstrType::OperandType::MREF) { mref = i; break; }
                }
                if (mref < 0) continue;
                nvbit_insert_call(instr, "ws_mem", IPOINT_BEFORE);
                nvbit_add_call_arg_guard_pred_val(instr);
                nvbit_add_call_arg_const_val32(instr, ii.id);
                nvbit_add_call_arg_const_val32(instr, (uint32_t)type);
                nvbit_add_call_arg_mref_addr64(instr, 0);
                add_filter_args(instr);
                nvbit_add_call_arg_const_val32(instr, cfg_sample);
                nvbit_add_call_arg_const_val64(instr, (uint64_t)sample_counter);
                nvbit_add_call_arg_const_val64(instr, (uint64_t)channel_dev);
            } else {
                nvbit_insert_call(instr, "ws_ctrl", IPOINT_BEFORE);
                nvbit_add_call_arg_guard_pred_val(instr);
                nvbit_add_call_arg_const_val32(instr, ii.id);
                nvbit_add_call_arg_const_val32(instr, (uint32_t)type);
                add_filter_args(instr);
                nvbit_add_call_arg_const_val32(instr, cfg_sample);
                nvbit_add_call_arg_const_val64(instr, (uint64_t)sample_counter);
                nvbit_add_call_arg_const_val64(instr, (uint64_t)channel_dev);
                if (type == WS_BARRIER_ARRIVE) {
                    nvbit_insert_call(instr, "ws_release", IPOINT_AFTER);
                    nvbit_add_call_arg_guard_pred_val(instr);
                    nvbit_add_call_arg_const_val32(instr, ii.id);
                    add_filter_args(instr);
                    nvbit_add_call_arg_const_val64(instr, (uint64_t)sample_counter);
                    nvbit_add_call_arg_const_val64(instr, (uint64_t)channel_dev);
                }
            }
        }
    }
    // the EXIT record uses the id one past the table, like the simulator
    InstrInfo ex;
    ex.id = (uint32_t)info.instrs.size();
    ex.sass = "EXIT";
    ex.kind = "exit";
    ex.line = -1;
    info.instrs.push_back(ex);
}

// ---------------------------------------------------------------------------
// channel drain

__global__ void ws_flush_channel(ChannelDev* ch) {
    WsRecord rec = {};
    rec.type = WS_SENTINEL_TYPE;
    ch->push(&rec, sizeof(WsRecord));
    ch->flush();
}

static void* recv_thread_fun(void*) {
    char* buf = (char*)malloc(CHANNEL_SIZE);
    while (recv_running) {
        uint32_t n = channel_host.recv(buf, CHANNEL_SIZE);
        uint32_t off = 0;
        while (off + sizeof(WsRecord) <= n) {
            WsRecord* r = (WsRecord*)(buf + off);
            off += sizeof(WsRecord);
            if (r->type == WS_SENTINEL_TYPE) { launch_done = true; continue; }
            r->seq = (uint32_t)seq_counter++;
            if (raw_out) fwrite(r, sizeof(WsRecord), 1, raw_out);
        }
    }
    free(buf);
    return nullptr;
}

// ---------------------------------------------------------------------------
// metadata

static int cores_per_sm(int major, int minor) {
    switch (major) {
        case 6: return minor == 0 ? 64 : 128;
        case 7: return 64;
        case 8: return minor == 0 ? 64 : 128;
        case 9: return 128;
        case 10: case 12: return 128;
        default: return 128;
    }
}

static std::string read_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) return "";
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static void write_meta(const std::string& path, const char* name, const KernelInfo& info,
                       const cuLaunchKernel_params* p) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);
    int mem_khz = 0, bus_bits = 0, sm_khz = 0;
    cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev);
    cudaDeviceGetAttribute(&sm_khz, cudaDevAttrClockRate, dev);
    double peak_gbps = 2.0 * mem_khz * 1e3 * (bus_bits / 8.0) / 1e9;
    double peak_gflops = 2.0 * prop.multiProcessorCount * cores_per_sm(prop.major, prop.minor) * sm_khz / 1e6;

    FILE* f = fopen(path.c_str(), "w");
    if (!f) { fprintf(stderr, "[warpscope] cannot write %s\n", path.c_str()); return; }
    fprintf(f, "{\n  \"source\": \"nvbit\",\n");
    fprintf(f, "  \"gpu\": {\"name\": \"%s\", \"cc\": \"%d.%d\", \"sm_count\": %d, \"warps_per_sm\": %d, "
               "\"clock_ghz\": %.3f, \"peak_gbps\": %.1f, \"peak_gflops\": %.1f},\n",
            json_escape(prop.name).c_str(), prop.major, prop.minor, prop.multiProcessorCount,
            prop.maxThreadsPerMultiProcessor / 32, sm_khz / 1e6, peak_gbps, peak_gflops);
    std::string src = info.file.empty() ? "" : read_file(info.file);
    std::string base = info.file.substr(info.file.find_last_of('/') + 1);
    fprintf(f, "  \"kernel\": {\"name\": \"%s\", \"file\": \"%s\", \"source\": \"%s\", "
               "\"grid\": [%u, %u, %u], \"block\": [%u, %u, %u], \"smem_bytes\": %u, "
               "\"params\": {\"blocks\": \"%u-%u\", \"sample\": %u}},\n",
            json_escape(name).c_str(), json_escape(base).c_str(), json_escape(src).c_str(),
            p->gridDimX, p->gridDimY, p->gridDimZ, p->blockDimX, p->blockDimY, p->blockDimZ,
            p->sharedMemBytes, cfg_block_lo, cfg_block_hi, cfg_sample);
    fprintf(f, "  \"instrs\": [\n");
    for (size_t i = 0; i < info.instrs.size(); i++) {
        const InstrInfo& ii = info.instrs[i];
        fprintf(f, "    {\"id\": %u, \"sass\": \"%s\", \"line\": ", ii.id, json_escape(ii.sass).c_str());
        if (ii.line >= 0) fprintf(f, "%d", ii.line); else fprintf(f, "null");
        fprintf(f, ", \"kind\": \"%s\"}%s\n", ii.kind.c_str(), i + 1 < info.instrs.size() ? "," : "");
    }
    fprintf(f, "  ],\n  \"measurements\": {}\n}\n");
    fclose(f);
}

// ---------------------------------------------------------------------------
// launch interception

static bool is_launch(nvbit_api_cuda_t cbid) {
    return cbid == API_CUDA_cuLaunchKernel_ptsz || cbid == API_CUDA_cuLaunchKernel;
}

void nvbit_at_cuda_event(CUcontext ctx, int is_exit, nvbit_api_cuda_t cbid, const char* name,
                         void* params, CUresult* pStatus) {
    if (!is_launch(cbid)) return;
    cuLaunchKernel_params* p = (cuLaunchKernel_params*)params;
    const char* kname = nvbit_get_func_name(ctx, p->f);
    bool trace = wants(kname) && launches_traced < cfg_max_launches;

    if (!is_exit) {
        pthread_mutex_lock(&mutex);
        if (trace) {
            instrument_function(ctx, p->f);
            cudaMemset(sample_counter, 0, sizeof(uint32_t));
            std::string stem = cfg_out + "/" + std::string(kname).substr(0, 80) + "_" +
                               std::to_string(launches_traced);
            for (auto& c : stem) if (c == '(' || c == ')' || c == ',' || c == ' ' || c == '*') c = '_';
            raw_out = fopen((stem + ".wsraw").c_str(), "wb");
            seq_counter = 0;
            launch_done = false;
            write_meta(stem + ".json", kname, kernels[p->f], p);
            fprintf(stderr, "[warpscope] tracing %s -> %s.wsraw\n", kname, stem.c_str());
        }
        nvbit_enable_instrumented(ctx, p->f, trace);
        pthread_mutex_unlock(&mutex);
    } else if (trace) {
        cudaDeviceSynchronize();
        ws_flush_channel<<<1, 1>>>(channel_dev);
        cudaDeviceSynchronize();
        while (!launch_done) { /* wait for sentinel */ }
        pthread_mutex_lock(&mutex);
        fclose(raw_out);
        raw_out = nullptr;
        fprintf(stderr, "[warpscope] %llu events recorded\n", (unsigned long long)seq_counter);
        launches_traced++;
        pthread_mutex_unlock(&mutex);
    }
}

void nvbit_at_ctx_init(CUcontext ctx) {
    recv_running = true;
    cudaMallocManaged(&channel_dev, sizeof(ChannelDev));
    cudaMalloc(&sample_counter, sizeof(uint32_t));
    channel_host.init(0, CHANNEL_SIZE, channel_dev, recv_thread_fun, nullptr);
    nvbit_set_tool_pthread(channel_host.get_thread());
}

void nvbit_at_ctx_term(CUcontext ctx) {
    if (recv_running) {
        recv_running = false;
        channel_host.destroy(false);
        cudaFree(channel_dev);
        cudaFree(sample_counter);
    }
}
