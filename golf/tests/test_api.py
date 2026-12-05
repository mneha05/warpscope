from fastapi.testclient import TestClient

import api
from checker import Result
from leaderboard import Leaderboard


def client(results, board=None):
    calls = []

    def fake_check(name, source):
        calls.append(name)
        return results.pop(0)

    c = TestClient(api.create_app(fake_check, board or Leaderboard()))
    c.calls = calls
    return c


def ok(t, trace=None):
    return Result("transpose", True, "accepted", t, (t * 0.9, t * 1.1), 2.0 / t, trace)


def test_challenges_listed():
    ids = [c["id"] for c in client([]).get("/golf/challenges").json()]
    assert ids == ["transpose", "reduce", "softmax", "histogram", "matmul"]


def test_submit_then_leaderboard():
    c = client([ok(1.0), ok(0.5)])
    assert c.post("/golf/transpose/submit", json={"name": "ada", "source": "x"}).json()["rank"] == 1
    r = c.post("/golf/transpose/submit", json={"name": "bob", "source": "y"}).json()
    assert r["rank"] == 1 and r["speedup_vs_ref"] == 4.0 and r["percentile"] == 50.0
    board = c.get("/golf/transpose/leaderboard").json()
    assert [(e["name"], e["rank"]) for e in board] == [("bob", 1), ("ada", 2)]


def test_rejected_submission_is_422_and_not_ranked():
    c = client([Result("transpose", False, "wrong answer: out differs at 7")])
    r = c.post("/golf/transpose/submit", json={"name": "ada", "source": "x"})
    assert r.status_code == 422 and "wrong answer" in r.json()["detail"]
    assert c.get("/golf/transpose/leaderboard").json() == []


def test_unknown_challenge_404():
    c = client([])
    assert c.get("/golf/nope/leaderboard").status_code == 404
    assert c.post("/golf/nope/submit", json={"name": "a", "source": "x"}).status_code == 404
    assert c.calls == []


def test_bad_name_422():
    assert client([]).post("/golf/transpose/submit", json={"name": "<script>", "source": "x"}).status_code == 422


def test_entry_and_trace(tmp_path):
    f = tmp_path / "t.wscope"
    f.write_bytes(b"WSCOPE\x00\x01")
    c = client([ok(1.0, str(f)), ok(2.0)])
    c.post("/golf/transpose/submit", json={"name": "ada", "source": "src-a"})
    c.post("/golf/transpose/submit", json={"name": "bob", "source": "src-b"})
    a, b = c.get("/golf/transpose/leaderboard").json()
    e = c.get(f"/golf/entries/{a['id']}").json()
    assert e["source"] == "src-a" and e["trace"].endswith("/trace")
    assert c.get(e["trace"]).content == b"WSCOPE\x00\x01"
    assert c.get(f"/golf/entries/{b['id']}/trace").status_code == 404
    assert c.get("/golf/entries/999").status_code == 404
