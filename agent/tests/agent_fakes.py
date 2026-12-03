"""Fakes and fixtures data for the agent tests (no GPU, no LLM)."""

from pathlib import Path

from wsagent.runner import Build, Check, Timing, TraceResult

ROOT = Path(__file__).resolve().parents[2]

NAIVE = (ROOT / "demos" / "transpose_naive.cu").read_text()
PADDED = (ROOT / "demos" / "transpose_padded.cu").read_text().replace("transpose_padded", "transpose_naive")

LAUNCH = {
    "grid": [8, 8, 1], "block": [32, 8, 1],
    "args": [
        {"name": "out", "type": "float*", "count": 65536, "role": "out"},
        {"name": "in", "type": "float*", "count": 65536, "role": "in"},
        {"name": "n", "type": "int", "value": 256},
    ],
}

CONFLICT = {"rule": "bank_conflict", "severity": 100, "line": 19, "title": "32-way shared memory bank conflict"}


def reply(source: str, reason: str = "Pad the tile row to 33 floats to remove the 32-way bank conflict.",
          file: str = "kernel.cu") -> str:
    return f"REASON: {reason}\n```cuda {file}\n{source}\n```\n"


class FakeProposer:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def propose(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0)


class FakeRunner:
    """Pretends to be a GPU. Times are keyed off the source so tests stay deterministic."""

    def __init__(self, times=None, compile_fail=0, incorrect=False):
        self.sources = {}
        self.times = times or {}
        self.compile_fail = compile_fail
        self.incorrect = incorrect
        self.calls = []

    def build(self, tag, source):
        self.calls.append(("build", tag))
        if tag != "orig" and self.compile_fail > 0:
            self.compile_fail -= 1
            return Build(False, "kernel.cu(12): error: identifier \"tilee\" is undefined")
        self.sources[tag] = source
        return Build(True, "")

    def check(self, ref, tag):
        self.calls.append(("check", ref, tag))
        return Check(not self.incorrect, 0.0 if not self.incorrect else 3.5,
                     "outputs match" if not self.incorrect else "out[7] = 1.0, expected 4.5")

    def time(self, tag, runs=20):
        self.calls.append(("time", tag, runs))
        src = self.sources[tag]
        ms = self.times.get("padded" if "TILE + 1" in src else "naive", 1.0)
        return Timing(ms, (ms * 0.98, ms * 1.03), [ms] * runs)

    def trace(self, tag, timing):
        self.calls.append(("trace", tag))
        src = self.sources[tag]
        return TraceResult(f"/out/{tag}.wscope", [] if "TILE + 1" in src else [CONFLICT])


def make_job():
    return {"id": "t", "source": NAIVE, "kernel_name": "transpose_naive", "kernel_file": "kernel.cu",
            "launch": LAUNCH, "findings": [CONFLICT], "trace_summary": None}
