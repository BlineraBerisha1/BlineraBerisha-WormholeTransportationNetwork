"""Small deterministic tests for the directed short-segment repair."""
import numpy as np
from solver.search.polish import _repair


def test_bridge_respects_direction_duration_occupation_and_cost():
    # 1 -> 2 -> 4, 1 -> 3 -> 4, and expensive 1 -> 4.
    offsets = np.array([0, 0, 3, 4, 5, 5], np.int64)
    targets = np.array([2, 3, 4, 4, 4], np.int32)
    means = np.array([.001, .0005, .001, .001, .0005], np.float32)
    variances = np.array([.0001, .00005, .0005, .0001, .00005], np.float32)
    order = np.array([1, 0, 2, 3, 4], np.int32)
    blocked = np.zeros(5, np.bool_)

    def repair(lo, hi, max_hops=3, old=.0004):
        return _repair(offsets, targets, means, variances, order, 1, 4,
                       blocked, lo, hi, max_hops, old, 1., 0., 1000)

    np.testing.assert_array_equal(repair(.0019, .0021), [1, 2])
    np.testing.assert_array_equal(repair(.0009, .0011), [1, 3])
    blocked[3] = True
    assert not len(repair(.0009, .0011))
    assert not len(repair(.0019, .0021, max_hops=1))
    assert not len(repair(.0019, .0021, old=.00015))
