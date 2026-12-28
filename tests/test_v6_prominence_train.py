from copy import deepcopy

import numpy as np
import pytest
import torch

from adaptive_s2s import prominence_head as head
from scripts import v6_prominence_train as train


@pytest.fixture(autouse=True)
def single_thread():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(count)


def test_leave_whole_readers_out_even_when_utterance_counts_tie():
    people = {str(i): 10 + i % 3 for i in range(17)}
    groups = train.folds(people)
    assert groups == train.folds(dict(reversed(list(people.items()))))
    assert len(groups) == 5 and "11" in groups[0] and "14" in groups[1]
    assert set.union(*map(set, groups)) == people.keys()
    counts = [sum(people[r] for r in section) for section in groups]
    assert max(counts) - min(counts) <= max(people.values())
    readers = np.repeat(list(people), list(people.values()))
    authors = np.resize(["train", "valid", "test"], len(readers))
    covered = np.zeros(len(readers), int)
    for i in range(5):
        result = train.partition(readers, authors, "reader" + str(i))
        assert set(readers[result == "test"]) == set(groups[i])
        assert set(readers[result == "valid"]) == set(groups[(i + 1) % 5])
        assert set(result) == {"train", "valid", "test"}
        covered += result == "test"
    assert (covered == 1).all()
    np.testing.assert_array_equal(authors, train.partition(readers, authors, "authors"))
    for mode in ("reader-1", "reader5", "test", ""):
        with pytest.raises(ValueError):
            train.partition(readers, authors, mode)


def test_standardization_never_fits_validation_or_test():
    x = np.array([[3, 1, -1], [1, 1, 1], [2, 10, 2], [7, 1, 4]], np.float32)
    take = np.array([True, True, False, False])
    center, scale = head.moments(x, take)
    np.testing.assert_allclose(center, [2, 1, 0])
    np.testing.assert_allclose(scale, [1, 0.0001, 1])
    z = head.normalize(x, center, scale)
    np.testing.assert_allclose(z, [[1, 0, -1], [-1, 0, 1], [0, 5, 2], [5, 0, 4]])
    x[2:] *= 200
    np.testing.assert_array_equal(head.moments(x, take), (center, scale))
    with pytest.raises(ValueError):
        head.moments(x, ~np.ones_like(take))
    with pytest.raises(ValueError):
        head.moments(x, np.ones(4, int))


def test_sound_moves_forward_one_word_but_the_clock_and_individual_turns_stay_fixed():
    x = np.arange(9 * 8, dtype=np.float32).reshape(9, 8)
    got = head.rotate_acoustics(x, [2, 3, 1, 3])
    np.testing.assert_array_equal(got[:, :4], x[:, :4])
    np.testing.assert_array_equal(got[:, 4:], x[[1, 0, 4, 2, 3, 5, 8, 6, 7], 4:])
    with pytest.raises(ValueError):
        head.rotate_acoustics(x, [3, 2, 1, 1])


def test_capture_expansion_and_controls_have_equal_dimension():
    rng = np.random.default_rng(348)
    clock = np.abs(rng.normal(size=(11, 4))).astype(np.float32)
    clock[:, 2:] = 1
    raw = rng.normal(size=(11, 210)).astype(np.float32)
    layers = rng.normal(size=(11, 2, 3, 32)).astype(np.float16)
    before = deepcopy(layers)
    proj = head.Projection(96, 127931)
    values = {}
    for name in train.ARMS:
        tensors = None if name in ("clock", "raw") else layers
        values[name] = proj.transform(name, clock, raw, tensors)
        assert values[name].shape == (11, 790)
        np.testing.assert_array_equal(values[name][:, :3], values["clock"][:, :3])
        assert np.isfinite(values[name]).all()
    np.testing.assert_array_equal(before, layers)
    assert not values["clock"][:, 4:].any()
    assert not values["raw"][:, 214:].any()
    assert not values["wide_now"][:, 214 + 288 :].any()
    assert not values["wide_now"][:, 3].any()
    a = values["wide_fused"][:, 214:].reshape(11, 2, 3, 96)
    b = values["wide_final"][:, 214:].reshape(11, 2, 3, 96)
    assert not b[:, :, :2].any() and np.any(b[:, :, 2])
    np.testing.assert_array_equal(a[:, :, 2], b[:, :, 2])
    np.testing.assert_array_equal(
        a[:, 0], values["wide_now"][:, 214 : 214 + 288].reshape(11, 3, 96)
    )
    assert np.array_equal(values["joint_fused"], values["continued_fused"])
    assert np.array_equal(
        values["wide_fused"],
        head.Projection(96, 127931).transform("wide_fused", clock, raw, layers),
    )
    for arm, z in (
        ("clock", layers),
        ("wide_now", None),
        ("any", layers),
        ("wide_fused", layers[:10]),
    ):
        with pytest.raises(ValueError):
            proj.transform(arm, clock, raw, z)


def test_neighbor_context_does_not_cross_a_turn_boundary():
    torch.manual_seed(7)
    model = head.WordHead(12, 16, 2, 0.25).eval()
    x = torch.randn(11, 12)
    pred = model(x, head.layout([4, 1, 6], 2))
    assert pred.shape == (11,) and torch.isfinite(pred).all()
    hand = torch.cat([model(turn, head.layout([len(turn)], 2)) for turn in x.split([4, 1, 6])])
    torch.testing.assert_close(pred, hand)
    changed = x.clone()
    changed[:4] += 100
    torch.testing.assert_close(pred[4:], model(changed, head.layout([4, 1, 6], 2))[4:])
    with pytest.raises(ValueError):
        model(x, head.layout([4, 1, 5], 2))


def test_fits_are_blind_to_test_targets_and_replay_exactly():
    rng = np.random.default_rng(33)
    lengths = np.resize([1, 3, 6, 4, 2], 42)
    x = rng.normal(size=(sum(lengths), 16)).astype("float32")
    y = (x[:, 1] > 0).astype("float32")
    split = np.resize(["train", "valid", "test"], len(lengths))
    options = train.SPEC["head"] | {"epochs": 4, "batch_turns": 5}
    unseen = np.repeat(split == "test", lengths)
    changed = y.copy()
    changed[unseen] = np.nan
    a = train.fit(x, y, lengths, split, 72, options)
    b = train.fit(x, changed, lengths, split, 72, options)
    assert len(a["trace"]) == 4 and a["epoch"] == int(np.argmax(a["trace"])) + 1
    assert a["trace"] == b["trace"]
    assert a["fit_turns"] == 14
    assert a["eval_turns"] == 14
    for key in ("aligned", "rotated"):
        assert np.all((a[key] > 0) & (a[key] < 1))
        assert a[key].shape == (unseen.sum(),)
        np.testing.assert_array_equal(a[key], b[key])
    assert not np.array_equal(a["aligned"], a["rotated"])
    restored = train.restore(a["checkpoint"], options)
    np.testing.assert_allclose(
        train.predict(restored, x[unseen], lengths[split == "test"]), a["aligned"], atol=2e-6
    )


def test_reject_overlapping_or_empty_partitions():
    x = np.zeros((6, 5), np.float32)
    y = np.linspace(0, 1, 6)
    options = train.SPEC["head"] | {"epochs": 2}
    for split in (
        ["train", "train", "test"],
        ["train", "valid", "test", "valid"],
        ["train", "valid", "future"],
    ):
        with pytest.raises(ValueError):
            train.fit(x, y, np.array([2, 2, 2]), np.asarray(split), 47, options)
