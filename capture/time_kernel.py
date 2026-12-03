"""Uninstrumented timing run for a captured kernel.

Instrumentation changes timing, so Warpscope takes the replay *order* from
the NVBit trace and the *time* from a separate clean run. This helper runs
your program under Nsight Compute (no NVBit) and writes the measurements
JSON that `warpscope pack --timing` merges into the trace header.

    python time_kernel.py --kernel transpose_naive -o timing.json -- ./my_app

Requires `ncu` on PATH. Falls back to nsys-free CUDA-event timing if your
program prints `WSCOPE_TIME_MS=<float>` itself.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shutil
import statistics
import subprocess
import sys

METRICS = {
    "gpu__time_duration.sum": "time_ns",
    "dram__bytes.sum": "bytes",
    "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum": "fadd",
    "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum": "fmul",
    "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum": "ffma",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum": "smem_bank_conflicts",
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct": "global_ld_efficiency_pct",
}


def run_ncu(kernel: str, cmd: list[str], runs: int) -> dict:
    ncu = shutil.which("ncu")
    if not ncu:
        sys.exit("ncu not found on PATH; install Nsight Compute or print WSCOPE_TIME_MS from your app")
    args = [ncu, "--csv", "--kernel-name", f"regex:{kernel}", "--launch-count", str(runs),
            "--metrics", ",".join(METRICS), *cmd]
    out = subprocess.run(args, capture_output=True, text=True, check=True).stdout
    rows = [r for r in csv.DictReader(io.StringIO(out[out.find('"ID"'):]))]
    vals: dict[str, list[float]] = {}
    for r in rows:
        name = METRICS.get(r.get("Metric Name", ""))
        if name:
            vals.setdefault(name, []).append(float(r["Metric Value"].replace(",", "")))
    if "time_ns" not in vals:
        sys.exit("ncu produced no timing rows; check --kernel matches")
    t = [v / 1e6 for v in vals["time_ns"]]
    med = lambda k: statistics.median(vals[k]) if k in vals else 0.0  # noqa: E731
    flops = med("fadd") + med("fmul") + 2 * med("ffma")
    return {
        "time_ms": statistics.median(t),
        "time_ms_spread": [min(t), max(t)],
        "runs": len(t),
        "bytes": med("bytes"),
        "flops": flops,
        "ncu": {k: med(k) for k in ("smem_bank_conflicts", "global_ld_efficiency_pct")},
        "modeled": False,
    }


def run_self_timed(cmd: list[str], runs: int) -> dict:
    t = []
    for _ in range(runs):
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        m = re.search(r"WSCOPE_TIME_MS=([0-9.eE+-]+)", out)
        if not m:
            sys.exit("program did not print WSCOPE_TIME_MS=<ms>")
        t.append(float(m.group(1)))
    return {"time_ms": statistics.median(t), "time_ms_spread": [min(t), max(t)], "runs": runs,
            "bytes": 0.0, "flops": 0.0, "modeled": False}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--self-timed", action="store_true", help="parse WSCOPE_TIME_MS from program output")
    ap.add_argument("-o", "--out", default="timing.json")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    m = run_self_timed(cmd, a.runs) if a.self_timed else run_ncu(a.kernel, cmd, a.runs)
    with open(a.out, "w") as f:
        json.dump(m, f, indent=2)
    print(f"{a.kernel}: {m['time_ms'] * 1e3:.1f} us median over {m['runs']} runs -> {a.out}")


if __name__ == "__main__":
    main()
