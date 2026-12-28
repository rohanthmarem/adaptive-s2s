import numpy as np
import pytest

from scripts import v6_innovation_teacher as limited


def test_chunk_plan_matches_the_full_length_sorted_batch_schedule():
    rng = np.random.default_rng(681)
    sizes = rng.integers(16, 160, 4481)
    ranges = limited.partitions(sizes)
    expected = np.argsort(sizes, kind="stable")
    np.testing.assert_array_equal(np.concatenate(ranges), expected)
    assert all(len(group) % 128 == 0 for group in ranges[:-1])
    assert all(0 < len(group) <= 1024 for group in ranges)
    split = [part[i : i + 128].tolist() for part in ranges for i in range(0, len(part), 128)]
    assert split == [expected[i : i + 128].tolist() for i in range(0, len(expected), 128)]
    with pytest.raises(ValueError):
        limited.partitions(sizes[:-1])


def test_merge_restores_source_order_and_validates_every_index():
    a = np.array([3, 1])
    b = np.array([0, 2])
    first = {
        "ids": a,
        "pooled": np.repeat(a[:, None], 3, axis=1).astype(float),
        "frames": np.array(9),
    }
    last = {
        "ids": b,
        "pooled": np.repeat(b[:, None], 3, axis=1).astype(float),
        "frames": np.array(8),
    }
    z = limited.merge([a, b], [first, last], 3)
    assert z["frames"] == 17
    np.testing.assert_array_equal(z["pooled"][:, 1], np.arange(4))
    for bad in (
        dict(last, ids=a),
        dict(last, ids=b[::-1]),
        dict(last, frames=np.array(0)),
        dict(last, pooled=np.zeros((2, 2))),
        dict(last, pooled=np.full((2, 3), np.nan)),
    ):
        with pytest.raises(ValueError):
            limited.merge([a, b], [first, bad], 3)
    with pytest.raises(ValueError):
        limited.merge([a, b], [first], 3)
    with pytest.raises(ValueError):
        limited.merge([a, a], [first, first], 3)
