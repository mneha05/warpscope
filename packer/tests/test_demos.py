"""Golden tests: every 'before' demo trips its rule, every 'after' demo is clean."""

from pathlib import Path

import pytest

from warpscope import format as fmt
from warpscope.pack import finalize
from warpscope.sim import run_demo

DEMOS_DIR = Path(__file__).resolve().parents[2] / "demos"


@pytest.fixture(scope="module")
def traces(tmp_path_factory):
    out = {}
    d = tmp_path_factory.mktemp("traces")
    for name in ["transpose_naive", "transpose_padded", "strided_load", "coalesced_load",
                 "reduce_divergent", "reduce_warp_shuffle"]:
        header, ev = run_demo(name, DEMOS_DIR)
        finalize(header, ev, d / f"{name}.wscope")
        out[name] = fmt.read(d / f"{name}.wscope")
    return out


def rules(t):
    return {f["rule"] for f in t.header["derived"]["findings"]}


@pytest.mark.parametrize("before,rule", [
    ("transpose_naive", "bank_conflict"),
    ("strided_load", "uncoalesced"),
    ("reduce_divergent", "divergence"),
])
def test_before_kernels_flagged(traces, before, rule):
    assert rule in rules(traces[before])


@pytest.mark.parametrize("after", ["transpose_padded", "coalesced_load", "reduce_warp_shuffle"])
def test_after_kernels_clean(traces, after):
    assert rules(traces[after]) == set()


def test_bank_conflict_points_at_readback_line(traces):
    t = traces["transpose_naive"]
    f = next(f for f in t.header["derived"]["findings"] if f["rule"] == "bank_conflict")
    src = t.header["kernel"]["source"].splitlines()
    assert "tile[threadIdx.x][threadIdx.y + j]" in src[f["line"] - 1]
    assert f["title"].startswith("32-way")


def test_padding_fixes_conflicts(traces):
    assert traces["transpose_naive"].header["derived"]["totals"]["avg_conflict"] > 10
    assert traces["transpose_padded"].header["derived"]["totals"]["avg_conflict"] == 1.0


def test_fix_is_faster_in_model(traces):
    for before, after in [("transpose_naive", "transpose_padded"), ("strided_load", "coalesced_load"),
                          ("reduce_divergent", "reduce_warp_shuffle")]:
        tb = traces[before].header["measurements"]["time_ms"]
        ta = traces[after].header["measurements"]["time_ms"]
        assert ta < tb, (before, after)


def test_sim_traces_are_labelled(traces):
    for t in traces.values():
        assert t.header["source"] == "sim"
        assert t.header["measurements"]["modeled"] is True


def test_every_warp_exits_once(traces):
    t = traces["transpose_padded"]
    ev = t.events
    exits = ev[ev["type"] == fmt.EXIT]
    assert len(exits) == len(set(ev["warp"].tolist()))


def test_barrier_arrive_and_release_balance(traces):
    ev = traces["reduce_divergent"].events
    assert (ev["type"] == fmt.BARRIER_ARRIVE).sum() == (ev["type"] == fmt.BARRIER_RELEASE).sum()
