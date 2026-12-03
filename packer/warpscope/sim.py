"""A small warp-level GPU simulator that emits .wscope traces.

It exists so the player has real-format traces to show on machines without an
NVIDIA GPU. Kernels are written as Python generators that mirror the CUDA
source line by line and yield one op per warp-wide instruction. A cycle-level
scheduler interleaves warps across SMs with:

- one issue per SM per cycle, shared accesses occupying the pipe for `degree` cycles
- a per-SM DRAM pipe whose throughput is peak bandwidth / SM count
- fixed memory latency, so warps visibly wait on loads
- block-wide barriers

Traces produced here are tagged ``"source": "sim"`` and their timing is
*modeled*, not measured. Real captures come from the NVBit tool in capture/.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from .format import (
    BARRIER_ARRIVE, BARRIER_RELEASE, BRANCH, EXIT, GLOBAL_LOAD, GLOBAL_STORE,
    SHARED_LOAD, SHARED_STORE, empty_events,
)

FULL = 0xFFFFFFFF
LANES = np.arange(32)

SIM_GPU = {
    "name": "Simulated GPU (24 SMs)",
    "cc": "sim",
    "sm_count": 24,
    "warps_per_sm": 48,
    "clock_ghz": 1.5,
    "peak_gbps": 360.0,
    "peak_gflops": 13000.0,
}

MEM_LATENCY = 300  # cycles


def mask_of(pred: np.ndarray) -> int:
    return int(np.sum(np.where(pred, 1 << LANES, 0).astype(np.uint64)))


@dataclass
class Op:
    type: int
    instr: int
    mask: int = FULL
    addrs: np.ndarray | None = None
    taken: int = 0


@dataclass
class WarpCtx:
    warp: int  # warp index within block
    tid: np.ndarray  # linear thread id per lane
    tx: np.ndarray
    ty: np.ndarray
    bx: int
    by: int
    bdim: tuple
    gdim: tuple


@dataclass
class Kernel:
    name: str
    file: str
    grid: tuple
    block: tuple
    smem_bytes: int
    instrs: list
    program: Callable[[WarpCtx], Iterator[Op]]
    flops: int = 0
    params: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# helpers for writing kernels


class InstrTable:
    def __init__(self, source: str):
        self.lines = source.splitlines()
        self.table: list[dict] = []

    def line(self, needle: str, nth: int = 0) -> int:
        hits = [i + 1 for i, l in enumerate(self.lines) if needle in l]
        if len(hits) <= nth:
            raise KeyError(f"source line containing {needle!r} not found")
        return hits[nth]

    def add(self, sass: str, needle: str, kind: str, nth: int = 0) -> int:
        self.table.append({"id": len(self.table), "sass": sass, "line": self.line(needle, nth), "kind": kind})
        return len(self.table) - 1


IN_BASE = 0x7F0000000000
OUT_BASE = 0x7F0010000000


def _transpose(source: str, name: str, file: str, pad: int, n: int = 256) -> Kernel:
    T, R = 32, 8
    it = InstrTable(source)
    LDG = it.add("LDG.E R4, [R2.64]", "in[(y + j) * n + x]", "global_load")
    STS = it.add("STS [R5], R4", "tile[threadIdx.y + j][threadIdx.x] =", "shared_store")
    BAR = it.add("BAR.SYNC 0x0", "__syncthreads()", "barrier")
    LDS = it.add("LDS R6, [R7]", "= tile[threadIdx.x][threadIdx.y + j]", "shared_load")
    STG = it.add("STG.E [R8.64], R6", "out[(y + j) * n + x]", "global_store")
    W = T + pad

    def program(w: WarpCtx):
        x = w.bx * T + w.tx
        y = w.by * T + w.ty
        for j in range(0, T, R):
            yield Op(GLOBAL_LOAD, LDG, addrs=IN_BASE + ((y + j) * n + x) * 4)
            yield Op(SHARED_STORE, STS, addrs=((w.ty + j) * W + w.tx) * 4)
        yield Op(BARRIER_ARRIVE, BAR)
        x = w.by * T + w.tx
        y = w.bx * T + w.ty
        for j in range(0, T, R):
            yield Op(SHARED_LOAD, LDS, addrs=(w.tx * W + w.ty + j) * 4)
            yield Op(GLOBAL_STORE, STG, addrs=OUT_BASE + ((y + j) * n + x) * 4)

    return Kernel(name, file, (n // T, n // T, 1), (T, R, 1), T * W * 4, it.table, program,
                  flops=0, params={"n": n})


def transpose_naive(src: str) -> Kernel:
    return _transpose(src, "transpose_naive", "transpose_naive.cu", pad=0)


def transpose_padded(src: str) -> Kernel:
    return _transpose(src, "transpose_padded", "transpose_padded.cu", pad=1)


def reduce_divergent(src: str, n: int = 8192) -> Kernel:
    B = 256
    it = InstrTable(src)
    LDG = it.add("LDG.E R2, [R2.64]", "in[i] : 0.0f", "global_load")
    STS0 = it.add("STS [R4], R2", "s[tid] = (i < n)", "shared_store")
    BAR0 = it.add("BAR.SYNC 0x0", "__syncthreads();", "barrier", 0)
    BRA = it.add("ISETP.NE.AND P0 / @P0 BRA", "if (tid % (2 * stride) == 0)", "branch")
    LDS_A = it.add("LDS R5, [R4]", "s[tid] += s[tid + stride]", "shared_load")
    LDS_B = it.add("LDS R6, [R4+R7]", "s[tid] += s[tid + stride]", "shared_load")
    STS1 = it.add("STS [R4], R5", "s[tid] += s[tid + stride]", "shared_store")
    BAR1 = it.add("BAR.SYNC 0x0", "__syncthreads();", "barrier", 1)
    BRA0 = it.add("ISETP.NE.AND P1 / @P1 BRA", "if (tid == 0)", "branch")
    STG = it.add("STG.E [R8.64], R5", "if (tid == 0)", "global_store")

    def program(w: WarpCtx):
        tid = w.tid
        i = w.bx * B + tid
        yield Op(GLOBAL_LOAD, LDG, mask=mask_of(i < n), addrs=IN_BASE + i * 4)
        yield Op(SHARED_STORE, STS0, addrs=tid * 4)
        yield Op(BARRIER_ARRIVE, BAR0)
        stride = 1
        while stride < B:
            act = tid % (2 * stride) == 0
            m = mask_of(act)
            yield Op(BRANCH, BRA, taken=m)
            if m:
                yield Op(SHARED_LOAD, LDS_A, mask=m, addrs=tid * 4)
                yield Op(SHARED_LOAD, LDS_B, mask=m, addrs=(tid + stride) * 4)
                yield Op(SHARED_STORE, STS1, mask=m, addrs=tid * 4)
            yield Op(BARRIER_ARRIVE, BAR1)
            stride *= 2
        m = mask_of(tid == 0)
        yield Op(BRANCH, BRA0, taken=m)
        if m:
            yield Op(GLOBAL_STORE, STG, mask=m, addrs=OUT_BASE + np.full(32, w.bx * 4))

    return Kernel("reduce_divergent", "reduce_divergent.cu", (n // B, 1, 1), (B, 1, 1), B * 4,
                  it.table, program, flops=n, params={"n": n})


def reduce_warp_shuffle(src: str, n: int = 8192) -> Kernel:
    B = 256
    it = InstrTable(src)
    LDG = it.add("LDG.E R2, [R2.64]", "in[i] : 0.0f", "global_load")
    BRA_L = it.add("ISETP.NE.AND P0 / @P0 BRA", "if (lane == 0) s[wid]", "branch")
    STS = it.add("STS [R4], R2", "if (lane == 0) s[wid]", "shared_store")
    BAR = it.add("BAR.SYNC 0x0", "__syncthreads();", "barrier")
    BRA_W = it.add("ISETP.NE.AND P1 / @P1 BRA", "if (wid == 0)", "branch")
    LDS = it.add("LDS R5, [R6]", "s[lane] : 0.0f", "shared_load")
    STG = it.add("STG.E [R8.64], R5", "out[blockIdx.x] = v", "global_store")

    def program(w: WarpCtx):
        tid = w.tid
        lane = tid & 31
        wid = w.warp
        i = w.bx * B + tid
        yield Op(GLOBAL_LOAD, LDG, mask=mask_of(i < n), addrs=IN_BASE + i * 4)
        m0 = mask_of(lane == 0)
        yield Op(BRANCH, BRA_L, taken=m0)
        yield Op(SHARED_STORE, STS, mask=m0, addrs=np.full(32, wid * 4))
        yield Op(BARRIER_ARRIVE, BAR)
        yield Op(BRANCH, BRA_W, taken=FULL if wid == 0 else 0)
        if wid == 0:
            ml = mask_of(lane < B // 32)
            yield Op(SHARED_LOAD, LDS, mask=ml, addrs=lane * 4)
            yield Op(GLOBAL_STORE, STG, mask=m0, addrs=OUT_BASE + np.full(32, w.bx * 4))

    return Kernel("reduce_warp_shuffle", "reduce_warp_shuffle.cu", (n // B, 1, 1), (B, 1, 1), 128,
                  it.table, program, flops=n, params={"n": n})


def _elementwise(src: str, name: str, file: str, stride: int, n: int = 16384) -> Kernel:
    B = 256
    it = InstrTable(src)
    LDG = it.add("LDG.E R2, [R2.64]", "out[i] = in[", "global_load")
    STG = it.add("STG.E [R4.64], R3", "out[i] = in[", "global_store")

    def program(w: WarpCtx):
        i = w.bx * B + w.tid
        m = mask_of(i < n)
        yield Op(GLOBAL_LOAD, LDG, mask=m, addrs=IN_BASE + ((i * stride) % n) * 4)
        yield Op(GLOBAL_STORE, STG, mask=m, addrs=OUT_BASE + i * 4)

    return Kernel(name, file, (n // B, 1, 1), (B, 1, 1), 0, it.table, program, flops=n,
                  params={"n": n, "stride": stride})


def strided_load(src: str) -> Kernel:
    return _elementwise(src, "strided_load", "strided_load.cu", stride=32)


def coalesced_load(src: str) -> Kernel:
    return _elementwise(src, "coalesced_load", "coalesced_load.cu", stride=1)


DEMOS: dict[str, Callable[[str], Kernel]] = {
    "transpose_naive": transpose_naive,
    "transpose_padded": transpose_padded,
    "reduce_divergent": reduce_divergent,
    "reduce_warp_shuffle": reduce_warp_shuffle,
    "strided_load": strided_load,
    "coalesced_load": coalesced_load,
}


# ---------------------------------------------------------------------------
# scheduler


@dataclass
class _Warp:
    gid: int
    cta: int
    gen: Iterator[Op]
    ready_at: int = 0
    at_barrier: bool = False
    done: bool = False


def simulate(kernel: Kernel, gpu: dict = SIM_GPU) -> tuple[np.ndarray, dict]:
    """Run a kernel; returns (events, measurements)."""
    bx_, by_, bz_ = kernel.block
    threads = bx_ * by_ * bz_
    wpb = (threads + 31) // 32
    gx, gy, _ = kernel.grid
    n_blocks = gx * gy
    max_blocks_per_sm = max(1, gpu["warps_per_sm"] // wpb)
    sms = gpu["sm_count"]
    bytes_per_cycle = gpu["peak_gbps"] / gpu["clock_ghz"] / sms

    rows: list[tuple] = []
    pending_blocks = list(range(n_blocks))
    resident: list[list[int]] = [[] for _ in range(sms)]  # block ids per SM
    warps: dict[int, list[_Warp]] = {}
    sm_of_block: dict[int, int] = {}
    rr = [0] * sms
    issue_free = [0] * sms
    mem_free = [0.0] * sms
    dram_bytes = 0
    cycle = 0

    def launch(b: int, sm: int):
        bxi, byi = b % gx, b // gx
        ws = []
        for wi in range(wpb):
            tid = wi * 32 + LANES
            ctx = WarpCtx(wi, tid, tid % bx_, (tid // bx_) % by_, bxi, byi, kernel.block, kernel.grid)
            ws.append(_Warp(b * wpb + wi, b, kernel.program(ctx), ready_at=cycle))
        warps[b] = ws
        resident[sm].append(b)
        sm_of_block[b] = sm

    def emit(sm, w: _Warp, op: Op):
        offs = np.zeros(32, dtype=np.int64)
        base = 0
        if op.addrs is not None:
            a = np.asarray(op.addrs, dtype=np.int64)
            act = a[[l for l in range(32) if (op.mask >> l) & 1]] if op.mask else a
            base = int(act.min()) if len(act) else int(a.min())
            offs = a - base
        if op.type == BRANCH:
            base = op.taken
        rows.append((len(rows), sm, w.gid, op.instr, op.type, op.mask, w.cta, base, offs))

    # initial fill, round-robin over SMs
    while pending_blocks and any(len(r) < max_blocks_per_sm for r in resident):
        for sm in range(sms):
            if pending_blocks and len(resident[sm]) < max_blocks_per_sm:
                launch(pending_blocks.pop(0), sm)

    while any(resident):
        issued_any = False
        next_times = []
        for sm in range(sms):
            if not resident[sm]:
                continue
            pool = [w for b in resident[sm] for w in warps[b] if not w.done]
            if issue_free[sm] > cycle:
                next_times.append(issue_free[sm])
                continue
            ready = [w for w in pool if not w.at_barrier and w.ready_at <= cycle]
            if not ready:
                t = [w.ready_at for w in pool if not w.at_barrier]
                if t:
                    next_times.append(min(t))
                continue
            w = ready[rr[sm] % len(ready)]
            rr[sm] += 1
            issued_any = True
            op = next(w.gen, None)
            if op is None:
                w.done = True
                emit(sm, w, Op(EXIT, kernel.instrs[-1]["id"], mask=FULL))
                rows[-1] = rows[-1][:3] + (len(kernel.instrs),) + rows[-1][4:]
                issue_free[sm] = cycle + 1
            else:
                emit(sm, w, op)
                cost = 1
                if op.type in (GLOBAL_LOAD, GLOBAL_STORE):
                    a = np.asarray(op.addrs)[[l for l in range(32) if (op.mask >> l) & 1]]
                    nbytes = len(np.unique(a // 32)) * 32 if len(a) else 0
                    dram_bytes += nbytes
                    start = max(float(cycle), mem_free[sm])
                    mem_free[sm] = start + nbytes / bytes_per_cycle
                    w.ready_at = int(mem_free[sm]) + (MEM_LATENCY if op.type == GLOBAL_LOAD else 1)
                elif op.type in (SHARED_LOAD, SHARED_STORE):
                    a = np.asarray(op.addrs)[[l for l in range(32) if (op.mask >> l) & 1]]
                    words = np.unique(a // 4)
                    cost = int(np.bincount(words % 32, minlength=32).max()) if len(words) else 1
                    w.ready_at = cycle + cost + 20
                else:
                    w.ready_at = cycle + 4
                issue_free[sm] = cycle + cost
                if op.type == BARRIER_ARRIVE:
                    w.at_barrier = True
            # barrier release / block retirement for this SM
            for b in list(resident[sm]):
                live = [x for x in warps[b] if not x.done]
                if live and all(x.at_barrier for x in live):
                    instr = rows_last_barrier(rows, live[0].gid)
                    for x in live:
                        x.at_barrier = False
                        x.ready_at = cycle + 1
                        rows.append((len(rows), sm, x.gid, instr, BARRIER_RELEASE, FULL, b, 0,
                                     np.zeros(32, dtype=np.int64)))
                if not live:
                    resident[sm].remove(b)
                    if pending_blocks:
                        launch(pending_blocks.pop(0), sm)
        if not issued_any:
            cycle = max(cycle + 1, min(next_times)) if next_times else cycle + 1
        else:
            cycle += 1

    total_cycles = max(cycle, int(max(mem_free)))
    ev = empty_events(len(rows))
    for k, (seq, sm, gid, instr, typ, mask, cta, base, offs) in enumerate(rows):
        ev[k]["seq"], ev[k]["sm"], ev[k]["warp"], ev[k]["instr"] = seq, sm, gid, instr
        ev[k]["type"], ev[k]["mask"], ev[k]["cta"], ev[k]["base"] = typ, mask, cta, base
        ev[k]["offsets"] = offs.astype(np.int32)
    meas = {
        "time_ms": total_cycles / (gpu["clock_ghz"] * 1e6),
        "bytes": float(dram_bytes),
        "flops": float(kernel.flops),
        "cycles": total_cycles,
        "modeled": True,
    }
    return ev, meas


def rows_last_barrier(rows: list, gid: int) -> int:
    for r in reversed(rows):
        if r[2] == gid and r[4] == BARRIER_ARRIVE:
            return r[3]
    return 0


def build_header(kernel: Kernel, source: str, meas: dict, gpu: dict = SIM_GPU) -> dict:
    instrs = kernel.instrs + [{"id": len(kernel.instrs), "sass": "EXIT", "line": None, "kind": "exit"}]
    return {
        "source": "sim",
        "gpu": gpu,
        "kernel": {
            "name": kernel.name, "file": kernel.file, "source": source,
            "grid": list(kernel.grid), "block": list(kernel.block),
            "smem_bytes": kernel.smem_bytes, "params": kernel.params,
        },
        "instrs": instrs,
        "measurements": meas,
    }


def run_demo(name: str, demos_dir: str | Path) -> tuple[dict, np.ndarray]:
    path = Path(demos_dir) / f"{name}.cu"
    src = path.read_text()
    k = DEMOS[name](src)
    ev, meas = simulate(k)
    return build_header(k, src, meas), ev
