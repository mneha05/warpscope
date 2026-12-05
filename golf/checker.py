"""Check and time a Kernel Golf submission against the reference kernel.

    python golf/checker.py transpose my_transpose.cu [--name neha]

Pipeline (all inside the agent's Docker sandbox, so it needs a GPU host):
    1. validate the submission (signature, guardrails, optional @launch override)
    2. build reference and submission with the generated harness
    3. compare outputs on three seeds with the challenge tolerance
    4. time 20 uninstrumented runs, report median and spread
    5. record the result on the leaderboard
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
import tomllib
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agent"))

from wsagent.patch import Patch, PatchRejected, check_source  # noqa: E402

_LAUNCH = re.compile(
    r"//\s*@launch\s+grid=\((\d+),(\d+),(\d+)\)\s+block=\((\d+),(\d+),(\d+)\)(?:\s+smem=(\d+))?"
)
MAX_THREADS = 1024


@dataclass
class Result:
    challenge: str
    ok: bool
    detail: str
    time_ms: float | None = None
    spread_ms: tuple[float, float] | None = None
    speedup_vs_ref: float | None = None
    trace: str | None = None


def load_challenges(path: Path = HERE / "challenges.toml") -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def launch_for(challenge: dict, source: str) -> dict:
    """The challenge launch, with grid/block/smem optionally overridden by the submission."""
    launch = deepcopy(challenge["launch"])
    m = _LAUNCH.search(source)
    if m:
        g = [int(x) for x in m.group(1, 2, 3)]
        b = [int(x) for x in m.group(4, 5, 6)]
        if min(g + b) < 1 or b[0] * b[1] * b[2] > MAX_THREADS:
            raise PatchRejected(f"@launch block {b} is not a legal block shape")
        launch.update(grid=g, block=b, smem=int(m.group(7) or 0))
    return launch


def validate(challenge: dict, source: str) -> dict:
    sig = re.sub(r"\s+", " ", challenge["signature"])
    if sig not in re.sub(r"\s+", " ", source):
        raise PatchRejected(f"submission must define exactly: {challenge['signature']}")
    check_source(Patch("golf submission", source, "kernel.cu"), challenge["kernel"])
    return launch_for(challenge, source)


def sandbox_runner(work: Path, ch: dict, launch: dict):
    from wsagent.runner import SandboxRunner

    return SandboxRunner(work, "kernel.cu", ch["kernel"], launch, rtol=ch["rtol"], atol=ch["atol"])


def check(name: str, source: str, work: Path | None = None, runner=sandbox_runner,
          with_trace: bool = True) -> Result:
    ch = load_challenges()[name]
    try:
        launch = validate(ch, source)
    except PatchRejected as e:
        return Result(name, False, f"rejected: {e}")
    work = work or Path(tempfile.mkdtemp(prefix=f"golf-{name}-"))
    ref_src = (HERE / "reference" / f"{name}.cu").read_text()

    ref = runner(work, ch, ch["launch"])
    sub = runner(work, ch, launch)
    if not ref.build("ref", ref_src).ok:
        return Result(name, False, "reference failed to build on this host")
    b = sub.build("sub", source)
    if not b.ok:
        return Result(name, False, "compile error:\n" + b.log[-2000:])
    c = sub.check("ref", "sub")
    if not c.ok:
        return Result(name, False, f"wrong answer: {c.detail}")
    t_ref, t_sub = ref.time("ref"), sub.time("sub")
    # the replay is the proof attached to the leaderboard entry; a failed capture
    # does not void a verified, timed run
    trace = sub.trace("sub", t_sub).path if with_trace else None
    return Result(name, True, "accepted", t_sub.median_ms, t_sub.spread_ms,
                  t_ref.median_ms / t_sub.median_ms, trace)


def main() -> None:
    ap = argparse.ArgumentParser(description="Check a Kernel Golf submission")
    ap.add_argument("challenge", choices=sorted(load_challenges()))
    ap.add_argument("file", type=Path)
    ap.add_argument("--name", default="anonymous", help="leaderboard name")
    ap.add_argument("--db", type=Path, default=HERE / "leaderboard.sqlite")
    a = ap.parse_args()
    src = a.file.read_text()
    r = check(a.challenge, src)
    if not r.ok:
        sys.exit(f"{a.challenge}: {r.detail}")
    from leaderboard import Leaderboard  # noqa: E402

    lb = Leaderboard(a.db)
    rank = lb.submit(a.challenge, a.name, src, r.time_ms, r.spread_ms, r.speedup_vs_ref, r.trace)
    print(f"{a.challenge}: {r.time_ms * 1e3:.1f} us ({r.speedup_vs_ref:.2f}x reference), rank #{rank}")


if __name__ == "__main__":
    main()
