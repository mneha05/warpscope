"""Deterministic diagnosis rules. Each returns zero or more findings.

A finding is a dict:
    rule, severity (0-100), title, line, evidence, explanation, fix, worst_seq
"""

from __future__ import annotations

import tomllib
from importlib import resources


def load_config(path: str | None = None) -> dict:
    if path:
        with open(path, "rb") as f:
            return tomllib.load(f)
    return tomllib.loads(resources.files("warpscope").joinpath("rules.toml").read_text())


def _src_line(header: dict, line: int) -> str:
    src = header["kernel"].get("source", "").splitlines()
    return src[line - 1].strip() if 0 < line <= len(src) else ""


def bank_conflict(header, derived, cfg):
    out = []
    for ln, s in derived["lines"].items():
        avg = s.get("avg_conflict")
        if avg and avg > cfg["bank_conflict"]["min_avg_degree"]:
            worst = s["worst_conflict"]
            out.append({
                "rule": "bank_conflict",
                "severity": min(100, int(20 * avg)),
                "line": int(ln),
                "title": f"{worst}-way shared memory bank conflict",
                "evidence": f"Average conflict degree {avg:.1f} over {s['executions']} executions "
                            f"of `{_src_line(header, int(ln))}`",
                "explanation": "Several lanes of one warp hit different words in the same shared-memory bank, "
                               "so the hardware serializes the access into that many passes. A column walk over "
                               "a row-major array with a 32-float stride lands every lane in the same bank.",
                "fix": "Pad the shared array row by one element (e.g. [32][33]) or swizzle the index.",
                "worst_seq": s.get("worst_seq"),
            })
    return out


def uncoalesced(header, derived, cfg):
    out = []
    for ln, s in derived["lines"].items():
        eff = s.get("coalescing")
        total = derived["totals"]["bytes_moved"] or 1
        share = s["bytes_moved"] / total
        if eff is not None and eff < cfg["uncoalesced"]["max_efficiency"]                 and share >= cfg["uncoalesced"]["min_traffic_share"]:
            out.append({
                "rule": "uncoalesced",
                "severity": min(100, int(100 * (1 - eff))),
                "line": int(ln),
                "title": f"Uncoalesced global access ({eff:.0%} efficient)",
                "evidence": f"{s['executions']} executions move {s['bytes_moved']:,} bytes; only {eff:.0%} "
                            f"of them were requested by `{_src_line(header, int(ln))}`",
                "explanation": "Adjacent lanes touch addresses far apart, so one warp-wide access pulls many "
                               "32-byte sectors from DRAM and most of each sector is thrown away.",
                "fix": "Map consecutive threads to consecutive addresses, stage through shared memory, "
                       "or switch to a structure-of-arrays layout.",
                "worst_seq": s.get("worst_seq"),
            })
    return out


def divergence(header, derived, cfg):
    out = []
    total = max(1, derived["totals"]["events"])
    for ln, s in derived["lines"].items():
        d = s.get("divergence")
        share = s.get("divergent_body", 0) / total
        if d is not None and d > cfg["divergence"]["min_divergent_fraction"]                 and share >= cfg["divergence"]["min_body_share"]:
            out.append({
                "rule": "divergence",
                "severity": min(100, int(100 * d * min(1.0, 2 * share))),
                "line": int(ln),
                "title": f"Branch divergence on {d:.0%} of executions",
                "evidence": f"`{_src_line(header, int(ln))}` splits the warp in {d:.0%} of {s['executions']} "
                            f"executions; {share:.0%} of all traced work runs with lanes masked off",
                "explanation": "Lanes of one warp take different sides of the branch, so the warp runs both "
                               "paths with part of its lanes masked off.",
                "fix": "Restructure the condition so whole warps take one path (e.g. index by warp, "
                       "use sequential addressing in reductions).",
                "worst_seq": s.get("worst_seq"),
            })
    return out


def barrier_imbalance(header, derived, cfg):
    w = derived["warps"]
    out = []
    for instr, info in w.get("barrier_imbalance_by_instr", {}).items():
        share = info["mean_imbalance"]
        if share > cfg["barrier_imbalance"]["min_imbalance"]:
            line = header["instrs"][int(instr)].get("line")
            out.append({
                "rule": "barrier_imbalance",
                "severity": min(100, int(100 * share)),
                "line": line,
                "title": "Warps idle at __syncthreads()",
                "evidence": f"Before this barrier the busiest warp does on average {share:.0%} more "
                            f"memory work than the mean warp (worst block {info['worst']:.0%})",
                "explanation": "Some warps of the block do much more work before the barrier than others, "
                               "so the fast ones sit idle until the slowest arrives.",
                "fix": "Balance work per warp, or split the loop so less work sits between barriers.",
                "worst_seq": info.get("worst_seq"),
            })
    return out


def occupancy(header, derived, cfg):
    limit = header["gpu"]["warps_per_sm"]
    resident = derived["warps"]["max_resident_per_sm"]
    frac = resident / limit
    if frac < cfg["occupancy"]["min_resident_fraction"]:
        return [{
            "rule": "occupancy",
            "severity": int(60 * (1 - frac)),
            "line": None,
            "title": f"Low occupancy ({resident} of {limit} warps per SM)",
            "evidence": f"At most {resident} warps were ever resident on one SM",
            "explanation": "With few warps per SM there is little other work to switch to while a warp waits "
                           "on memory, so latency is exposed.",
            "fix": "Use more, smaller blocks; reduce registers or shared memory per block.",
            "worst_seq": None,
        }]
    return []


def memory_bound(header, derived, cfg):
    m = header.get("measurements", {})
    t, b, fl = m.get("time_ms"), m.get("bytes"), m.get("flops", 0)
    if not t or not b:
        return []
    gpu = header["gpu"]
    ai = fl / b
    ridge = gpu["peak_gflops"] / gpu["peak_gbps"]
    achieved = b / (t * 1e-3) / 1e9
    frac = achieved / gpu["peak_gbps"]
    if ai < ridge and frac < cfg["memory_bound"]["max_bandwidth_fraction"]:
        return [{
            "rule": "memory_bound",
            "severity": int(70 * (1 - frac)),
            "line": None,
            "title": f"Memory bound at {frac:.0%} of peak bandwidth",
            "evidence": f"{achieved:.0f} GB/s achieved vs {gpu['peak_gbps']} GB/s peak, "
                        f"arithmetic intensity {ai:.2f} FLOP/B",
            "explanation": "The kernel does little math per byte, so DRAM bandwidth is the ceiling, and it is "
                           "not getting close to it.",
            "fix": "Fix coalescing first, then use vectorized loads (float4) and fewer passes over memory.",
            "worst_seq": None,
        }]
    return []


RULES = [bank_conflict, uncoalesced, divergence, barrier_imbalance, occupancy, memory_bound]


def diagnose(header: dict, derived: dict, cfg: dict | None = None) -> list[dict]:
    cfg = cfg or load_config()
    findings = [f for rule in RULES for f in rule(header, derived, cfg)]
    return sorted(findings, key=lambda f: -f["severity"])

