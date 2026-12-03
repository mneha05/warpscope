import numpy as np

from warpscope.derive import bank_conflict_degree, global_footprint

ALL = np.arange(32)


def words(stride_words):
    return ALL * stride_words * 4


def test_column_walk_is_32_way():
    assert bank_conflict_degree(words(32), ALL) == 32


def test_padded_column_walk_is_conflict_free():
    assert bank_conflict_degree(words(33), ALL) == 1


def test_broadcast_is_free():
    assert bank_conflict_degree(np.zeros(32, dtype=np.int64), ALL) == 1


def test_stride_two_is_two_way():
    assert bank_conflict_degree(words(2), ALL) == 2


def test_masked_lanes_ignored():
    # only lanes 0 and 1 active, both bank 0 but different words -> 2-way
    assert bank_conflict_degree(words(32), np.array([0, 1])) == 2
    assert bank_conflict_degree(words(32), np.array([], dtype=int)) == 0


def test_coalesced_float_load():
    sectors, segments, eff = global_footprint(0x1000 + ALL * 4, ALL)
    assert (sectors, segments) == (4, 1)
    assert eff == 1.0


def test_strided_float_load():
    sectors, segments, eff = global_footprint(0x1000 + ALL * 128, ALL)
    assert (sectors, segments) == (32, 32)
    assert eff == 0.125


def test_misaligned_load_touches_extra_segment():
    sectors, segments, _ = global_footprint(0x1000 + 4 + ALL * 4, ALL)
    assert (sectors, segments) == (5, 2)
