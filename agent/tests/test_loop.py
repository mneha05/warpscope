from agent_fakes import NAIVE, PADDED, FakeProposer, FakeRunner, reply
from wsagent.loop import run_job


def test_happy_path_fixes_and_stops(job):
    prop = FakeProposer([reply(PADDED)])
    run = FakeRunner(times={"naive": 2.0, "padded": 0.8})
    seen = []
    out = run_job(job, prop, run, max_steps=5, on_step=seen.append)
    assert out["status"] == "done"
    assert len(out["steps"]) == 1 and seen == out["steps"]
    s = out["steps"][0]
    assert s["status"] == "ok" and s["accepted"]
    assert s["speedup"] == 2.0 / 0.8
    assert s["trace"] == "/out/step1.wscope"
    assert "+    __shared__ float tile[TILE][TILE + 1];" in s["diff"]
    assert out["remaining_findings"] == []
    assert out["best"]["tag"] == "step1"


def test_numbers_come_from_runner_not_model(job):
    lying = reply(PADDED, reason="This gives a 50x speedup and runs in 0.001 ms.")
    out = run_job(job, FakeProposer([lying]), FakeRunner(times={"naive": 2.0, "padded": 1.0}))
    s = out["steps"][0]
    assert s["speedup"] == 2.0
    assert s["time_ms"] == 1.0
    assert out["baseline"]["time_ms"] == 2.0


def test_timed_with_20_runs(job):
    run = FakeRunner(times={"naive": 2.0, "padded": 1.0})
    run_job(job, FakeProposer([reply(PADDED)]), run)
    assert ("time", "orig", 20) in run.calls and ("time", "step1", 20) in run.calls


def test_compile_errors_go_back_to_model(job):
    prop = FakeProposer([reply(PADDED), reply(PADDED), reply(PADDED)])
    run = FakeRunner(times={"naive": 2.0, "padded": 1.0}, compile_fail=2)
    out = run_job(job, prop, run, max_steps=1)
    s = out["steps"][0]
    assert s["compile_attempts"] == 3 and s["status"] == "ok"
    assert "identifier \"tilee\" is undefined" in prop.prompts[1]


def test_gives_up_after_three_compile_failures(job):
    prop = FakeProposer([reply(PADDED)] * 3)
    out = run_job(job, prop, FakeRunner(compile_fail=3), max_steps=1)
    s = out["steps"][0]
    assert s["status"] == "compile_failed" and s["compile_attempts"] == 3
    assert out["best"]["tag"] == "orig"


def test_incorrect_patch_is_recorded_not_applied(job):
    out = run_job(job, FakeProposer([reply(PADDED)]), FakeRunner(incorrect=True), max_steps=1)
    s = out["steps"][0]
    assert s["status"] == "incorrect" and "expected 4.5" in s["detail"]
    assert "time_ms" not in s
    assert out["best"]["source"] == NAIVE


def test_rejected_patch_is_kept_in_history(job):
    prop = FakeProposer([reply(PADDED, file="main.cu"), reply(PADDED)])
    out = run_job(job, prop, FakeRunner(times={"naive": 2.0, "padded": 1.0}), max_steps=3)
    assert [s["status"] for s in out["steps"]] == ["rejected", "ok"]
    assert "step 1: rejected" in prop.prompts[1]


def test_slower_patch_is_not_accepted(job):
    out = run_job(job, FakeProposer([reply(PADDED)] + [reply(PADDED)] * 2),
                  FakeRunner(times={"naive": 1.0, "padded": 1.5}), max_steps=1)
    s = out["steps"][0]
    assert s["status"] == "ok" and s["accepted"] is False
    assert out["best"]["tag"] == "orig"


def test_no_steps_when_nothing_to_fix(job):
    job["findings"] = [{"rule": "occupancy", "severity": 10, "title": "minor"}]
    out = run_job(job, FakeProposer([]), FakeRunner())
    assert out["steps"] == []


def test_check_always_compares_against_original(job):
    run = FakeRunner(times={"naive": 2.0, "padded": 1.0})
    run_job(job, FakeProposer([reply(PADDED)]), run)
    assert ("check", "orig", "step1") in run.calls
