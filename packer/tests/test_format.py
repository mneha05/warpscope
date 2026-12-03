import numpy as np
import pytest

from warpscope import format as fmt


def _events(n):
    ev = fmt.empty_events(n)
    ev["seq"] = np.arange(n)
    ev["sm"] = np.arange(n) % 7
    ev["warp"] = np.arange(n) % 300
    ev["type"] = np.arange(n) % 8
    ev["mask"] = 0xFFFFFFFF
    ev["base"] = 0x7F0000000000 + np.arange(n) * 128
    ev["offsets"] = np.arange(32) * 4
    return ev


def test_record_is_160_bytes():
    assert fmt.EVENT_DTYPE.itemsize == 160
    assert fmt.EVENT_DTYPE.fields["base"][1] == 24
    assert fmt.EVENT_DTYPE.fields["offsets"][1] == 32


def test_round_trip_multiple_chunks(tmp_path):
    ev = _events(10_000)
    header = {"source": "test", "kernel": {"name": "k"}, "instrs": []}
    p = tmp_path / "t.wscope"
    size = fmt.write(p, header, ev, chunk_events=4096)
    assert size == p.stat().st_size
    t = fmt.read(p)
    assert t.header["event_count"] == 10_000
    assert len(t.header["chunks"]) == 3
    assert t.header["chunks"][1]["seq0"] == 4096
    assert np.array_equal(t.events, ev)


def test_lane_addresses(tmp_path):
    ev = _events(1)
    p = tmp_path / "t.wscope"
    fmt.write(p, {"instrs": []}, ev)
    t = fmt.read(p)
    assert t.lane_addresses(0)[5] == 0x7F0000000000 + 20


def test_rejects_bad_magic(tmp_path):
    p = tmp_path / "bad.wscope"
    p.write_bytes(b"NOTATRACE" + b"\0" * 20)
    with pytest.raises(ValueError):
        fmt.read_header(p)


def test_wrong_dtype_rejected(tmp_path):
    with pytest.raises(TypeError):
        fmt.write(tmp_path / "x.wscope", {}, np.zeros(3))
