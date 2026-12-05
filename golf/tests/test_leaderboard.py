from leaderboard import Leaderboard


def test_rank_is_by_best_time_per_player():
    lb = Leaderboard()
    assert lb.submit("transpose", "ada", "a1", 2.0) == 1
    assert lb.submit("transpose", "bob", "b1", 1.0) == 1
    assert lb.submit("transpose", "ada", "a2", 3.0) == 2  # slower retry keeps her best
    assert lb.submit("transpose", "ada", "a3", 0.5) == 1
    board = lb.top("transpose")
    assert [(e.name, e.time_ms, e.rank) for e in board] == [("ada", 0.5, 1), ("bob", 1.0, 2)]


def test_challenges_are_separate():
    lb = Leaderboard()
    lb.submit("transpose", "ada", "a", 1.0)
    lb.submit("reduce", "bob", "b", 1.0)
    assert [e.name for e in lb.top("reduce")] == ["bob"]


def test_ties_go_to_first():
    lb = Leaderboard()
    lb.submit("reduce", "first", "x", 1.0)
    lb.submit("reduce", "second", "y", 1.0)
    assert [e.name for e in lb.top("reduce")] == ["first", "second"]


def test_get_returns_source_and_trace():
    lb = Leaderboard()
    lb.submit("matmul", "ada", "__global__ void matmul", 1.0, (0.9, 1.1), 3.0, "/x.wscope")
    e = lb.top("matmul")[0]
    got, src = lb.get(e.id)
    assert src == "__global__ void matmul"
    assert got.spread_ms == (0.9, 1.1) and got.speedup == 3.0 and got.trace == "/x.wscope"
    assert lb.get(999) is None


def test_percentile():
    lb = Leaderboard()
    for i, t in enumerate([1.0, 2.0, 3.0, 4.0]):
        lb.submit("softmax", f"p{i}", "s", t)
    assert lb.percentile("softmax", 1.0) == 25.0
    assert lb.percentile("softmax", 4.0) == 100.0
    assert lb.percentile("empty", 1.0) == 100.0
