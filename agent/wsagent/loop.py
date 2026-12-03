"""The auto-tune loop.

    1. input     source, launch, findings, trace summary, GPU specs
    2. propose   model returns REASON + full kernel file
    3. build     nvcc; compile errors go back to the model, up to 3 tries
    4. check     original vs patched on the same random inputs
    5. measure   20 uninstrumented runs each, median and spread
    6. trace     capture a new .wscope of the patched kernel
    7. repeat    until N steps or no finding is above threshold
    8. output    step history: diff, reasoning, speedup, before/after traces

Failed attempts stay in the history. Only correct, faster patches become the
new baseline. Every number comes from the runner, never from the model.
"""

from __future__ import annotations

from typing import Callable

from .llm import Proposer, build_prompt
from .patch import PatchRejected, parse_reply, unified_diff
from .runner import Runner

MAX_COMPILE_TRIES = 3
TIMED_RUNS = 20


def blocking(findings: list[dict], min_severity: int) -> list[dict]:
    return [f for f in findings if f.get("severity", 0) >= min_severity]


def run_job(job: dict, proposer: Proposer, runner: Runner, *, max_steps: int = 5,
            min_severity: int = 30, on_step: Callable[[dict], None] | None = None) -> dict:
    kf, kn = job["kernel_file"], job["kernel_name"]
    original = job["source"]
    history: list[dict] = []

    def record(step: dict) -> dict:
        history.append(step)
        if on_step:
            on_step(step)
        return step

    # baseline: measured, never assumed
    b = runner.build("orig", original)
    if not b.ok:
        return {"status": "baseline_build_failed", "log": b.log, "steps": history}
    base_t = runner.time("orig", TIMED_RUNS)
    best = {"tag": "orig", "source": original, "time": base_t}
    findings = job.get("findings", [])
    if job.get("retrace_baseline"):
        findings = runner.trace("orig", base_t).findings
    baseline = {"time_ms": base_t.median_ms, "spread_ms": list(base_t.spread_ms), "findings": findings}

    for step in range(1, max_steps + 1):
        if not blocking(findings, min_severity):
            break
        tag = f"step{step}"
        ctx = dict(job, findings=findings)
        compile_error, patch, built = None, None, None
        entry: dict = {"step": step, "tag": tag, "compile_attempts": 0}

        for _ in range(MAX_COMPILE_TRIES):
            entry["compile_attempts"] += 1
            reply = proposer.propose(build_prompt(ctx, best["source"], history, compile_error))
            try:
                patch = parse_reply(reply, kf, kn)
            except PatchRejected as e:
                patch, built = None, None
                entry.update(status="rejected", detail=str(e))
                break
            built = runner.build(tag, patch.source)
            if built.ok:
                break
            compile_error = built.log

        if patch is None:
            record(entry)
            continue
        entry["reasoning"] = patch.reasoning
        entry["diff"] = unified_diff(best["source"], patch.source, kf)
        if not built.ok:
            entry.update(status="compile_failed", detail=(built.log or "")[-1500:])
            record(entry)
            continue

        chk = runner.check("orig", tag)  # always against the *original* kernel's outputs
        entry["max_abs_err"] = chk.max_abs_err
        if not chk.ok:
            entry.update(status="incorrect", detail=chk.detail)
            record(entry)
            continue

        t = runner.time(tag, TIMED_RUNS)
        tr = runner.trace(tag, t)
        entry.update(
            status="ok",
            time_ms=t.median_ms,
            spread_ms=list(t.spread_ms),
            speedup=base_t.median_ms / t.median_ms,
            step_speedup=best["time"].median_ms / t.median_ms,
            trace=tr.path,
            findings=tr.findings,
        )
        if t.median_ms < best["time"].median_ms:
            entry["accepted"] = True
            best = {"tag": tag, "source": patch.source, "time": t}
            findings = tr.findings
        else:
            entry.update(accepted=False, detail="correct but not faster than the current best")
        record(entry)

    return {
        "status": "done",
        "baseline": baseline,
        "best": {"tag": best["tag"], "time_ms": best["time"].median_ms,
                 "speedup": base_t.median_ms / best["time"].median_ms,
                 "source": best["source"], "diff": unified_diff(original, best["source"], kf)},
        "remaining_findings": blocking(findings, min_severity),
        "steps": history,
    }
