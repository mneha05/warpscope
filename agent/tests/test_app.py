from fastapi.testclient import TestClient

from agent_fakes import LAUNCH, PADDED, FakeProposer, FakeRunner, reply
from wsagent.app import create_app


def client(replies, runner):
    app = create_app(lambda: FakeProposer(replies), lambda job: runner, run_inline=True)
    return TestClient(app)


def body(job):
    return {k: job[k] for k in ("source", "kernel_name", "kernel_file", "launch", "findings")}


def test_job_lifecycle(job):
    c = client([reply(PADDED)], FakeRunner(times={"naive": 2.0, "padded": 1.0}))
    r = c.post("/jobs", json=body(job))
    assert r.status_code == 202
    j = c.get(f"/jobs/{r.json()['id']}").json()
    assert j["state"] == "done"
    assert j["steps"][0]["status"] == "ok"
    assert j["result"]["best"]["speedup"] == 2.0
    assert "request" not in j


def test_unknown_job_404():
    assert client([], FakeRunner()).get("/jobs/nope").status_code == 404


def test_bad_launch_spec_422(job):
    b = body(job)
    b["launch"] = {"grid": [1, 1, 1]}
    assert client([], FakeRunner()).post("/jobs", json=b).status_code == 422


def test_bad_kernel_file_name_422(job):
    b = body(job)
    b["kernel_file"] = "../../etc/passwd"
    assert client([], FakeRunner()).post("/jobs", json=b).status_code == 422


def test_errors_are_surfaced(job):
    class Boom(FakeRunner):
        def time(self, tag, runs=20):
            raise RuntimeError("GPU fell off the bus")

    c = client([reply(PADDED)], Boom())
    j = c.get(f"/jobs/{c.post('/jobs', json=body(job)).json()['id']}").json()
    assert j["state"] == "error" and "fell off the bus" in j["error"]


def test_health():
    assert client([], FakeRunner()).get("/health").json() == {"ok": True}


def test_launch_fixture_is_valid():
    assert LAUNCH["grid"] == [8, 8, 1]
