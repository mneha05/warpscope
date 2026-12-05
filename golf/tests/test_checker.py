from pathlib import Path

import pytest

import checker
from fakes import FakeGPU
from wsagent.patch import PatchRejected

REF = Path(checker.HERE) / "reference"
CH = checker.load_challenges()


def fast_transpose(tag="fast"):
    return f"// {tag}\n" + (REF / "transpose.cu").read_text()


@pytest.mark.parametrize("name", sorted(CH))
def test_every_reference_kernel_is_a_valid_submission(name):
    launch = checker.validate(CH[name], (REF / f"{name}.cu").read_text())
    assert launch["grid"] == CH[name]["launch"]["grid"]


def test_launch_override():
    src = "// @launch grid=(256,256,1) block=(16,16,1) smem=4096\n" + (REF / "transpose.cu").read_text()
    launch = checker.validate(CH["transpose"], src)
    assert launch["grid"] == [256, 256, 1] and launch["block"] == [16, 16, 1] and launch["smem"] == 4096
    assert launch["args"] == CH["transpose"]["launch"]["args"]  # sizes are never overridable


def test_illegal_block_rejected():
    src = "// @launch grid=(1,1,1) block=(64,32,1)\n" + (REF / "transpose.cu").read_text()
    with pytest.raises(PatchRejected):
        checker.validate(CH["transpose"], src)


def test_wrong_signature_rejected():
    r = checker.check("transpose", "__global__ void transpose(float* out) {}", runner=FakeGPU().factory)
    assert not r.ok and r.detail.startswith("rejected")


def test_accepted_run_is_timed_against_reference(tmp_path):
    gpu = FakeGPU(times={"ref": 2.0, "fast": 0.5})
    r = checker.check("transpose", fast_transpose(), tmp_path, runner=gpu.factory)
    assert r.ok and r.time_ms == 0.5 and r.speedup_vs_ref == 4.0
    assert r.trace == "/traces/sub.wscope"


def test_wrong_answer_never_reaches_timing(tmp_path):
    r = checker.check("transpose", fast_transpose(), tmp_path, runner=FakeGPU(wrong=True).factory)
    assert not r.ok and "wrong answer" in r.detail and r.time_ms is None


def test_compile_error_reported(tmp_path):
    r = checker.check("transpose", fast_transpose(), tmp_path, runner=FakeGPU(broken=True).factory)
    assert not r.ok and "compile error" in r.detail and "expected ';'" in r.detail


def test_failed_capture_keeps_the_verified_run(tmp_path):
    r = checker.check("transpose", fast_transpose(), tmp_path, runner=FakeGPU(trace_path=None).factory)
    assert r.ok and r.trace is None
