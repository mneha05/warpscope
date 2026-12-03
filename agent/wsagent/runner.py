"""Build, verify, time and trace kernels. Every number the UI shows comes from here.

`Runner` is the interface the loop depends on; `SandboxRunner` is the real
implementation (nvcc + GPU inside the Docker sandbox). Tests swap in a fake.
"""

from __future__ import annotations

import glob
import json
import re
import shutil
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from . import harness, sandbox


@dataclass
class Build:
    ok: bool
    log: str = ""


@dataclass
class Check:
    ok: bool
    max_abs_err: float = 0.0
    detail: str = ""


@dataclass
class Timing:
    median_ms: float
    spread_ms: tuple[float, float]
    samples: list[float] = field(default_factory=list)


@dataclass
class TraceResult:
    path: str | None
    findings: list[dict]


class Runner(Protocol):
    def build(self, tag: str, source: str) -> Build: ...
    def check(self, ref_tag: str, tag: str) -> Check: ...
    def time(self, tag: str, runs: int = 20) -> Timing: ...
    def trace(self, tag: str, timing: Timing) -> TraceResult: ...


_TIME = re.compile(r"WSCOPE_TIME_MS=([0-9.eE+-]+)")
DTYPES = {"float*": np.float32, "double*": np.float64, "int*": np.int32, "unsigned*": np.uint32}


def compare_outputs(ref: dict[str, np.ndarray], new: dict[str, np.ndarray], rtol: float, atol: float) -> Check:
    """Exact for integers, tolerance for floats."""
    worst = 0.0
    for name, a in ref.items():
        b = new.get(name)
        if b is None or b.shape != a.shape:
            return Check(False, float("inf"), f"output {name} missing or wrong size")
        if np.issubdtype(a.dtype, np.integer):
            if not np.array_equal(a, b):
                bad = int(np.argmax(a != b))
                return Check(False, float("inf"), f"{name}[{bad}] = {b[bad]}, expected {a[bad]}")
            continue
        if not np.all(np.isfinite(b)):
            return Check(False, float("inf"), f"output {name} contains NaN or Inf")
        err = np.abs(a.astype(np.float64) - b.astype(np.float64))
        worst = max(worst, float(err.max(initial=0.0)))
        tol = atol + rtol * np.abs(a.astype(np.float64))
        if np.any(err > tol):
            bad = int(np.argmax(err - tol))
            return Check(False, worst, f"{name}[{bad}] = {b[bad]}, expected {a[bad]} (|err| {err[bad]:.3g})")
    return Check(True, worst, "outputs match")


def parse_times(stdout: str) -> Timing:
    t = [float(x) for x in _TIME.findall(stdout)]
    if not t:
        raise RuntimeError("timing run printed no WSCOPE_TIME_MS lines")
    return Timing(statistics.median(t), (min(t), max(t)), t)


class SandboxRunner:
    def __init__(self, root: Path, kernel_file: str, kernel_name: str, spec: dict,
                 rtol: float = 1e-4, atol: float = 1e-5, seeds: tuple[int, ...] = (1, 2, 3),
                 nvbit_tool: str = "/opt/warpscope/warpscope_nvbit.so"):
        self.root = Path(root)
        self.kernel_file, self.kernel_name, self.spec = kernel_file, kernel_name, spec
        self.rtol, self.atol, self.seeds = rtol, atol, seeds
        self.nvbit_tool = nvbit_tool
        self.bench = harness.generate(kernel_file, kernel_name, spec)

    def _dirs(self, tag: str) -> tuple[Path, Path]:
        job, out = self.root / tag / "job", self.root / tag / "out"
        job.mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        return job, out

    def build(self, tag: str, source: str) -> Build:
        job, out = self._dirs(tag)
        (job / self.kernel_file).write_text(source)
        (job / "bench.cu").write_text(self.bench)
        r = sandbox.run(job, out, ["nvcc", "-O3", "-lineinfo", "-arch=native", "bench.cu", "-o", "/out/bench"],
                        timeout=180)
        return Build(r.ok, (r.stdout + r.stderr)[-8000:])

    def _outputs(self, tag: str, seed: int) -> dict[str, np.ndarray]:
        job, out = self._dirs(tag)
        d = out / f"check{seed}"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir()
        r = sandbox.run(job, out, ["/out/bench", "check", str(seed), f"/out/check{seed}"], timeout=60)
        if not r.ok:
            raise RuntimeError(f"run failed: {r.stderr[-2000:]}")
        res = {}
        for i, a in enumerate(self.spec["args"]):
            if a.get("role") == "out":
                res[a["name"]] = np.fromfile(d / f"out{i}.bin", dtype=DTYPES[a["type"]])
        return res

    def check(self, ref_tag: str, tag: str) -> Check:
        for s in self.seeds:
            try:
                c = compare_outputs(self._outputs(ref_tag, s), self._outputs(tag, s), self.rtol, self.atol)
            except RuntimeError as e:
                return Check(False, float("inf"), str(e))
            if not c.ok:
                return Check(False, c.max_abs_err, f"seed {s}: {c.detail}")
        return c

    def time(self, tag: str, runs: int = 20) -> Timing:
        job, out = self._dirs(tag)
        r = sandbox.run(job, out, ["/out/bench", "time", str(runs)], timeout=120)
        if not r.ok:
            raise RuntimeError(r.stderr[-2000:])
        return parse_times(r.stdout)

    def trace(self, tag: str, timing: Timing) -> TraceResult:
        from warpscope import format as fmt
        from warpscope.pack import finalize

        job, out = self._dirs(tag)
        env = {"LD_PRELOAD": self.nvbit_tool, "WSCOPE_KERNEL": self.kernel_name,
               "WSCOPE_BLOCKS": "0-3", "WSCOPE_OUT": "/out"}
        r = sandbox.run(job, out, ["/out/bench", "check", "1", "/tmp"], timeout=600, env=env)
        raws = sorted(glob.glob(str(out / "*.wsraw")))
        if not r.ok or not raws:
            return TraceResult(None, [])
        raw = Path(raws[-1])
        header = json.loads(raw.with_suffix(".json").read_text())
        header["measurements"] = {"time_ms": timing.median_ms, "time_ms_spread": list(timing.spread_ms),
                                  "runs": len(timing.samples), "modeled": False}
        path = out / f"{tag}.wscope"
        finalize(header, np.fromfile(raw, dtype=fmt.EVENT_DTYPE), path)
        return TraceResult(str(path), fmt.read_header(path)[0]["derived"]["findings"])
