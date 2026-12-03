import numpy as np
import pytest

from agent_fakes import LAUNCH
from wsagent.harness import SpecError, generate, validate
from wsagent.runner import compare_outputs, parse_times
from wsagent.sandbox import docker_cmd


def test_float_outputs_within_tolerance():
    a = {"out": np.array([1.0, 2.0, 3.0], dtype=np.float32)}
    b = {"out": np.array([1.0, 2.0000001, 3.0], dtype=np.float32)}
    assert compare_outputs(a, b, 1e-4, 1e-5).ok


def test_float_outputs_outside_tolerance():
    a = {"out": np.array([1.0, 2.0], dtype=np.float32)}
    b = {"out": np.array([1.0, 2.5], dtype=np.float32)}
    c = compare_outputs(a, b, 1e-4, 1e-5)
    assert not c.ok and "out[1]" in c.detail


def test_nan_fails():
    a = {"out": np.array([1.0], dtype=np.float32)}
    assert not compare_outputs(a, {"out": np.array([np.nan], dtype=np.float32)}, 1, 1).ok


def test_integers_are_exact():
    a = {"h": np.array([1, 2, 3], dtype=np.int32)}
    assert compare_outputs(a, {"h": np.array([1, 2, 3], dtype=np.int32)}, 0.5, 0.5).ok
    assert not compare_outputs(a, {"h": np.array([1, 2, 4], dtype=np.int32)}, 0.5, 0.5).ok


def test_missing_output_fails():
    a = {"out": np.zeros(3, dtype=np.float32)}
    assert not compare_outputs(a, {}, 1e-4, 1e-5).ok


def test_parse_times_median_and_spread():
    t = parse_times("WSCOPE_TIME_MS=1.0\nnoise\nWSCOPE_TIME_MS=3.0\nWSCOPE_TIME_MS=2.0\n")
    assert t.median_ms == 2.0 and t.spread_ms == (1.0, 3.0)
    with pytest.raises(RuntimeError):
        parse_times("nothing here")


def test_harness_includes_kernel_and_modes():
    src = generate("kernel.cu", "transpose_naive", LAUNCH)
    assert '#include "kernel.cu"' in src
    assert "transpose_naive<<<grid, block, 0>>>(a0, a1, a2)" in src
    assert "dim3 grid(8, 8, 1), block(32, 8, 1)" in src
    assert "WSCOPE_TIME_MS" in src and '"/out0.bin"' in src


@pytest.mark.parametrize("bad", [
    {"block": [1, 1, 1], "args": []},
    {"grid": [1, 1, 1], "block": [1, 1, 1], "args": [{"name": "x", "type": "float*", "count": 0}]},
    {"grid": [1, 1, 1], "block": [1, 1, 1], "args": [{"name": "x", "type": "int"}]},
    {"grid": [1, 1, 1], "block": [1, 1, 1], "args": [{"name": "x", "type": "char**", "count": 1}]},
])
def test_bad_specs(bad):
    with pytest.raises(SpecError):
        validate(bad)


def test_sandbox_is_locked_down(tmp_path):
    cmd = docker_cmd(tmp_path / "job", tmp_path / "out", ["nvcc", "x.cu"], env={"A": "1"})
    s = " ".join(cmd)
    assert "--network none" in s
    assert "--read-only" in cmd
    assert "--cap-drop ALL" in s
    assert any(a.endswith(":/job:ro") for a in cmd)
    assert any(a.endswith(":/out:rw") for a in cmd)
    assert "-e A=1" in s
    assert cmd[-2:] == ["nvcc", "x.cu"]
