"""One trigger and one non-trigger per rule, on hand-built derived stats."""

from warpscope import rules as R

CFG = R.load_config()

HEADER = {
    "kernel": {"source": "a\nb\nc\nd\n"},
    "gpu": {"warps_per_sm": 48, "peak_gbps": 360.0, "peak_gflops": 13000.0},
    "instrs": [{"id": 0, "line": 3}],
    "measurements": {},
}


def derived(lines=None, totals=None, warps=None):
    return {
        "lines": lines or {},
        "totals": {"events": 1000, "bytes_moved": 10_000, **(totals or {})},
        "warps": {"max_resident_per_sm": 48, "avg_span": 100.0, **(warps or {})},
    }


def line(**kw):
    base = {"executions": 100, "avg_conflict": None, "worst_conflict": None, "coalescing": None,
            "divergence": None, "worst_seq": 7, "bytes_moved": 0}
    base.update(kw)
    return base


def test_bank_conflict():
    hit = derived({"2": line(avg_conflict=4.0, worst_conflict=4)})
    miss = derived({"2": line(avg_conflict=1.2, worst_conflict=2)})
    f = R.bank_conflict(HEADER, hit, CFG)
    assert len(f) == 1 and f[0]["title"].startswith("4-way") and f[0]["worst_seq"] == 7
    assert R.bank_conflict(HEADER, miss, CFG) == []


def test_uncoalesced_needs_traffic_share():
    hit = derived({"1": line(coalescing=0.125, bytes_moved=8000)})
    tiny = derived({"1": line(coalescing=0.125, bytes_moved=32)})
    good = derived({"1": line(coalescing=0.9, bytes_moved=8000)})
    assert R.uncoalesced(HEADER, hit, CFG)[0]["rule"] == "uncoalesced"
    assert R.uncoalesced(HEADER, tiny, CFG) == []
    assert R.uncoalesced(HEADER, good, CFG) == []


def test_divergence_needs_body_work():
    hit = derived({"1": line(divergence=0.8, divergent_body=400)})
    cheap = derived({"1": line(divergence=1.0, divergent_body=10)})
    assert R.divergence(HEADER, hit, CFG)[0]["rule"] == "divergence"
    assert R.divergence(HEADER, cheap, CFG) == []


def test_barrier_imbalance():
    hit = derived(warps={"barrier_imbalance_by_instr": {"0": {"mean_imbalance": 0.6, "worst": 0.9, "worst_seq": 3}}})
    miss = derived(warps={"barrier_imbalance_by_instr": {"0": {"mean_imbalance": 0.1, "worst": 0.2, "worst_seq": 3}}})
    f = R.barrier_imbalance(HEADER, hit, CFG)
    assert f[0]["line"] == 3
    assert R.barrier_imbalance(HEADER, miss, CFG) == []


def test_occupancy():
    assert R.occupancy(HEADER, derived(warps={"max_resident_per_sm": 4}), CFG)[0]["rule"] == "occupancy"
    assert R.occupancy(HEADER, derived(warps={"max_resident_per_sm": 32}), CFG) == []


def test_memory_bound():
    slow = dict(HEADER, measurements={"time_ms": 0.01, "bytes": 1e6, "flops": 0})  # 100 GB/s
    fast = dict(HEADER, measurements={"time_ms": 0.003, "bytes": 1e6, "flops": 0})  # 333 GB/s
    nodata = dict(HEADER, measurements={})
    assert R.memory_bound(slow, derived(), CFG)[0]["rule"] == "memory_bound"
    assert R.memory_bound(fast, derived(), CFG) == []
    assert R.memory_bound(nodata, derived(), CFG) == []


def test_diagnose_sorts_by_severity():
    d = derived({"1": line(coalescing=0.125, bytes_moved=8000), "2": line(avg_conflict=2.0, worst_conflict=2)})
    fs = R.diagnose(HEADER, d, CFG)
    assert [f["severity"] for f in fs] == sorted((f["severity"] for f in fs), reverse=True)
    assert len(fs) == 2


def test_custom_config_file(tmp_path):
    p = tmp_path / "r.toml"
    p.write_text(R.resources.files("warpscope").joinpath("rules.toml").read_text()
                 .replace("min_avg_degree = 1.5", "min_avg_degree = 10.0"))
    cfg = R.load_config(str(p))
    assert R.bank_conflict(HEADER, derived({"2": line(avg_conflict=4.0, worst_conflict=4)}), cfg) == []
