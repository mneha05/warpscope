# capture/: the NVBit tool

Records what a real kernel did on a real NVIDIA GPU: every warp's memory
addresses, active lanes, shared memory accesses, branches and barrier waits.

> **Status:** written against the NVBit 1.7 API and the `.wscope` v1 record
> layout, but **not yet run on hardware in CI**. CI has no GPU, and the bundled
> demo traces come from the simulator in `packer/warpscope/sim.py`. If you run
> it and something breaks, please open an issue with your GPU, driver and CUDA version.

## Build

Linux, NVIDIA GPU (Pascal or newer), CUDA 12.x, and an NVBit release:

```bash
wget https://github.com/NVlabs/NVBit/releases/download/v1.7/nvbit-Linux-x86_64-1.7.tar.bz2
tar xf nvbit-Linux-x86_64-1.7.tar.bz2
make NVBIT_PATH=$PWD/nvbit_release/core
```

## Capture

Build your program with `-lineinfo` so the source view can map SASS to lines:

```bash
nvcc -lineinfo -O3 my_app.cu -o my_app

WSCOPE_KERNEL=transpose WSCOPE_BLOCKS=0-3 WSCOPE_OUT=traces \
  LD_PRELOAD=./warpscope_nvbit.so ./my_app
# -> traces/transpose_naive_0.wsraw + traces/transpose_naive_0.json
```

| variable        | meaning                                              | default |
|-----------------|------------------------------------------------------|---------|
| `WSCOPE_KERNEL` | substring of the kernel name to trace                | all     |
| `WSCOPE_BLOCKS` | linear block range `lo-hi` (often enough to see the pattern) | all |
| `WSCOPE_SAMPLE` | keep every Nth memory/branch event (barriers are always kept) | 1 |
| `WSCOPE_OUT`    | output directory                                     | `.`     |
| `WSCOPE_MAX`    | number of launches to trace                          | 1       |

## Timing: the second run

Instrumentation slows the kernel down a lot, so **trace order is real but trace
timing is not**. Take the time from a clean, uninstrumented run:

```bash
python time_kernel.py --kernel transpose_naive -o timing.json -- ./my_app
```

This runs Nsight Compute (no NVBit) 20 times and writes median time, DRAM bytes
and FLOPs. Then pack everything:

```bash
warpscope pack traces/transpose_naive_0.wsraw traces/transpose_naive_0.json \
  --timing timing.json -o transpose_naive.wscope
```

## How it works

1. `nvbit_at_cuda_event` intercepts `cuLaunchKernel`. The first time it sees a
   kernel you asked for, it walks the SASS of the kernel and its related functions.
2. Before every `LDG/STG/LDS/STS/LD/ST` it inserts `ws_mem`, and before every
   `BRA/BAR/EXIT` it inserts `ws_ctrl` (plus `ws_release` *after* `BAR`).
3. On the device, the warp builds one 160-byte record: SM, warp, active mask,
   the minimum lane address as `base`, and 32 signed lane offsets. For branches
   the guard predicate is `__ballot_sync`'d into a taken mask stored in `base`.
4. The first active lane pushes the record into NVBit's channel. A host thread
   drains the channel to the `.wsraw` file and stamps `seq` in arrival order.
5. `nvbit_get_line_info` maps each instrumented instruction to a source line.
