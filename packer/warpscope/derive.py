"""Derived statistics computed once by the packer so the browser never has to.

- shared accesses: per-lane bank and conflict degree (broadcast-aware)
- global accesses: 32 B sectors, 128 B segments and efficiency
- branches: lanes taken vs not taken
- per warp and per source line summaries
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .format import (
    BARRIER_ARRIVE, BARRIER_RELEASE, BRANCH, EXIT, GLOBAL_LOAD, GLOBAL_STORE,
    SHARED_LOAD, SHARED_STORE, Trace,
)

WORD = 4
BANKS = 32
SECTOR = 32
SEGMENT = 128


def active_lanes(mask: int) -> np.ndarray:
    return np.nonzero((np.uint32(mask) >> np.arange(32, dtype=np.uint32)) & 1)[0]


def bank_conflict_degree(addrs: np.ndarray, lanes: np.ndarray) -> int:
    """Max number of *distinct words* any one bank must serve.

    Lanes reading the same 32-bit word are a broadcast and cost nothing extra.
    """
    if len(lanes) == 0:
        return 0
    words = np.unique(addrs[lanes] // WORD)
    counts = np.bincount((words % BANKS).astype(np.int64), minlength=BANKS)
    return int(counts.max())


def global_footprint(addrs: np.ndarray, lanes: np.ndarray, width: int = WORD) -> tuple[int, int, float]:
    """Return (sectors, segments, efficiency) for one warp-wide global access."""
    if len(lanes) == 0:
        return 0, 0, 1.0
    a = addrs[lanes]
    sectors = len(np.unique(a // SECTOR))
    segments = len(np.unique(a // SEGMENT))
    requested = len(np.unique(a)) * width
    return sectors, segments, min(1.0, requested / (sectors * SECTOR))


def annotate(trace: Trace) -> None:
    """Fill degree / sectors / segments on every event in place."""
    ev = trace.events
    lane_bits = np.arange(32, dtype=np.uint32)
    for i in range(len(ev)):
        t = ev["type"][i]
        mask = ev["mask"][i]
        if t in (SHARED_LOAD, SHARED_STORE, GLOBAL_LOAD, GLOBAL_STORE):
            lanes = np.nonzero((mask >> lane_bits) & 1)[0]
            addrs = np.int64(ev["base"][i]) + ev["offsets"][i].astype(np.int64)
            if t in (SHARED_LOAD, SHARED_STORE):
                ev["degree"][i] = bank_conflict_degree(addrs, lanes)
            else:
                s, g, _ = global_footprint(addrs, lanes)
                ev["sectors"][i] = min(s, 255)
                ev["segments"][i] = min(g, 255)
        elif t == BRANCH:
            taken = int(ev["base"][i]) & int(mask)
            ev["degree"][i] = bin(taken).count("1")


def line_stats(trace: Trace) -> dict[int, dict]:
    ev, instrs = trace.events, trace.instrs
    acc: dict[int, dict] = defaultdict(lambda: {
        "executions": 0, "shared": 0, "conflict_sum": 0, "worst_conflict": 0, "worst_seq": None,
        "global": 0, "bytes_req": 0, "bytes_moved": 0, "branches": 0, "divergent": 0,
        "worst_eff": 1.0, "worst_eff_seq": None,
    })
    for i in range(len(ev)):
        line = instrs[int(ev["instr"][i])].get("line")
        if line is None:
            continue
        t = int(ev["type"][i])
        s = acc[line]
        s["executions"] += 1
        n_active = bin(int(ev["mask"][i])).count("1")
        if t in (SHARED_LOAD, SHARED_STORE):
            d = int(ev["degree"][i])
            s["shared"] += 1
            s["conflict_sum"] += d
            if d > s["worst_conflict"]:
                s["worst_conflict"], s["worst_seq"] = d, int(ev["seq"][i])
        elif t in (GLOBAL_LOAD, GLOBAL_STORE):
            req = n_active * WORD
            moved = int(ev["sectors"][i]) * SECTOR
            s["global"] += 1
            s["bytes_req"] += req
            s["bytes_moved"] += moved
            eff = req / moved if moved else 1.0
            if eff < s["worst_eff"]:
                s["worst_eff"], s["worst_eff_seq"] = eff, int(ev["seq"][i])
        elif t == BRANCH:
            taken = int(ev["degree"][i])
            s["branches"] += 1
            if 0 < taken < n_active:
                s["divergent"] += 1
                if s["worst_seq"] is None:
                    s["worst_seq"] = int(ev["seq"][i])
    out = {}
    for line, s in acc.items():
        out[line] = {
            "executions": s["executions"],
            "avg_conflict": round(s["conflict_sum"] / s["shared"], 3) if s["shared"] else None,
            "worst_conflict": s["worst_conflict"] or None,
            "coalescing": round(s["bytes_req"] / s["bytes_moved"], 3) if s["bytes_moved"] else None,
            "divergence": round(s["divergent"] / s["branches"], 3) if s["branches"] else None,
            "worst_seq": s["worst_seq"] if s["worst_seq"] is not None else s["worst_eff_seq"],
            "bytes_moved": s["bytes_moved"],
        }
    return out


MEMORY_TYPES = (GLOBAL_LOAD, GLOBAL_STORE, SHARED_LOAD, SHARED_STORE)


def divergent_body(trace: Trace) -> dict[int, int]:
    """Warp-instructions executed inside a divergent branch body, per branch line."""
    ev, instrs = trace.events, trace.instrs
    open_br: dict[int, tuple[int, int]] = {}
    body: dict[int, int] = defaultdict(int)
    for i in range(len(ev)):
        w, t, m = int(ev["warp"][i]), int(ev["type"][i]), int(ev["mask"][i])
        if t == BRANCH:
            taken = int(ev["base"][i]) & m
            open_br.pop(w, None)
            if 0 < taken < m:
                open_br[w] = (instrs[int(ev["instr"][i])]["line"], taken)
        elif t in MEMORY_TYPES:
            if w in open_br and (m & ~open_br[w][1]) == 0:
                body[open_br[w][0]] += 1
        else:
            open_br.pop(w, None)
    return body


def warp_summary(trace: Trace) -> dict:
    """Per-warp start/end and barrier wait spans (in event-order units)."""
    ev = trace.events
    first, last, sm_of = {}, {}, {}
    arrive: dict[int, int] = {}
    waits: list[dict] = []
    work: dict[int, int] = defaultdict(int)
    occurrence: dict[int, int] = defaultdict(int)
    groups: dict[tuple, list] = defaultdict(list)  # (cta, instr, nth) -> [(work, seq)]
    for i in range(len(ev)):
        w, seq, t = int(ev["warp"][i]), int(ev["seq"][i]), int(ev["type"][i])
        first.setdefault(w, seq)
        last[w] = seq
        sm_of[w] = int(ev["sm"][i])
        if t in MEMORY_TYPES:
            work[w] += 1
        if t == BARRIER_ARRIVE:
            arrive[w] = seq
            key = (int(ev["cta"][i]), int(ev["instr"][i]), occurrence[w])
            occurrence[w] += 1
            groups[key].append((work[w], seq))
            work[w] = 0
        elif t == BARRIER_RELEASE and w in arrive:
            waits.append({"warp": w, "instr": int(ev["instr"][i]), "wait": seq - arrive.pop(w), "seq": seq})
    span = {w: last[w] - first[w] + 1 for w in first}
    # concurrent warps per SM: sweep start/end points
    by_sm: dict[int, list] = defaultdict(list)
    for w in first:
        by_sm[sm_of[w]] += [(first[w], 1), (last[w] + 1, -1)]
    max_resident = 0
    for pts in by_sm.values():
        cur = 0
        for _, d in sorted(pts):
            cur += d
            max_resident = max(max_resident, cur)
    return {
        "warps": len(first),
        "max_resident_per_sm": max_resident,
        "avg_span": float(np.mean(list(span.values()))) if span else 0.0,
        "barrier_wait_by_instr": _wait_summary(waits),
        "barrier_imbalance_by_instr": _imbalance_summary(groups),
    }


def _imbalance_summary(groups: dict) -> dict:
    """Per barrier: mean of (max - mean) / max of per-warp memory work since the last barrier."""
    by: dict[int, list] = defaultdict(list)
    for (cta, instr, _), arr in groups.items():
        ws = [a[0] for a in arr]
        if len(ws) < 2 or max(ws) == 0:
            continue
        by[instr].append(((max(ws) - float(np.mean(ws))) / max(ws), max(a[1] for a in arr)))
    out = {}
    for instr, vals in by.items():
        worst = max(vals)
        out[str(instr)] = {"mean_imbalance": round(float(np.mean([v[0] for v in vals])), 3),
                           "worst": round(worst[0], 3), "worst_seq": int(worst[1])}
    return out


def _wait_summary(waits: list[dict]) -> dict:
    by: dict[int, list] = defaultdict(list)
    for w in waits:
        by[w["instr"]].append(w)
    out = {}
    for instr, ws in by.items():
        worst = max(ws, key=lambda w: w["wait"])
        out[str(instr)] = {
            "mean_wait": float(np.mean([w["wait"] for w in ws])),
            "max_wait": int(worst["wait"]),
            "count": len(ws),
            "worst_seq": int(worst["seq"]),
        }
    return out


def totals(trace: Trace) -> dict:
    ev = trace.events
    t = ev["type"]
    g = (t == GLOBAL_LOAD) | (t == GLOBAL_STORE)
    s = (t == SHARED_LOAD) | (t == SHARED_STORE)
    pops = np.array([bin(int(m)).count("1") for m in ev["mask"][g]]) if g.any() else np.zeros(0)
    req = float(pops.sum() * WORD)
    moved = float(ev["sectors"][g].astype(np.int64).sum() * SECTOR)
    br = t == BRANCH
    br_div = 0
    for i in np.nonzero(br)[0]:
        n = bin(int(ev["mask"][i])).count("1")
        if 0 < ev["degree"][i] < n:
            br_div += 1
    work = (t != BARRIER_ARRIVE) & (t != BARRIER_RELEASE) & (t != EXIT) & (t != BRANCH)
    lanes_on = np.array([bin(int(m)).count("1") for m in ev["mask"][work]]) if work.any() else np.ones(1) * 32
    return {
        "events": int(len(ev)),
        "simt_efficiency": round(float(lanes_on.mean() / 32), 4),
        "global_accesses": int(g.sum()),
        "shared_accesses": int(s.sum()),
        "coalescing": round(req / moved, 4) if moved else 1.0,
        "bank_conflict_events": int((ev["degree"][s] > 1).sum()),
        "avg_conflict": round(float(ev["degree"][s].mean()), 3) if s.any() else 1.0,
        "divergent_branches": br_div,
        "branches": int(br.sum()),
        "barriers": int((t == BARRIER_ARRIVE).sum()),
        "exits": int((t == EXIT).sum()),
        "bytes_moved": moved,
    }


def derive(trace: Trace) -> dict:
    annotate(trace)
    lines = line_stats(trace)
    body = divergent_body(trace)
    for ln, n in body.items():
        if ln in lines:
            lines[ln]["divergent_body"] = n
    return {
        "lines": {str(k): v for k, v in sorted(lines.items())},
        "warps": warp_summary(trace),
        "totals": totals(trace),
    }
