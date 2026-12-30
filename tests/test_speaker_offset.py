import numpy as np
import pytest

from adaptive_s2s.speaker_offset import ActorOffsets


def panel():
    speakers = np.array(["a", "a", "b", "b", "a", "a", "c", "c", "d", "d"])
    domains = np.array([6] * 4 + [8] * 6)
    heard = np.eye(8, dtype=np.float32)[[1, 0, 0, 0, 1, 1, 0, 1, 0, 1]]
    x = np.zeros((10, 3), dtype=np.float32)
    x[:, 0] = 8 * heard[:, 0] + np.array([0, 0, 4, 4, 25, 25, 45, 45, 85, 85])
    x[:, 1:] = np.arange(20).reshape(-1, 2)
    return x, heard, domains, speakers


def test_centering_accounts_for_vote_imbalance_and_shrinks_small_groups():
    args = panel()
    raw = ActorOffsets.fit(*args, correction=False)
    adjusted = ActorOffsets.fit(*args)
    np.testing.assert_allclose(raw.values[:2, 0], [-0.8, 0.8])
    np.testing.assert_allclose(adjusted.values[:2, 0], [-0.6, 0.6])
    assert adjusted.values.dtype == np.float64
    assert len(adjusted.values) == 5
    np.testing.assert_array_equal(adjusted.groups, np.arange(5).repeat(2))


def test_equal_speaker_names_in_different_domains_are_unrelated():
    x, votes, codes, actors = panel()
    base = ActorOffsets.fit(x, votes, codes, actors)
    x[4:] *= 1e3
    votes[4:] = np.roll(votes[4:], 1, axis=1)
    other = ActorOffsets.fit(x, votes, codes, actors)
    np.testing.assert_array_equal(base.values[:2], other.values[:2])
    np.testing.assert_array_equal(base.shift(x, 12, 0)[:4], other.shift(x, 12, 0)[:4])


def test_reordered_rows_produce_the_same_shifts():
    x, votes, codes, actors = panel()
    order = np.random.default_rng(90).permutation(len(x))
    saved = x.copy()
    normal = ActorOffsets.fit(x, votes, codes, actors)
    shuffled = ActorOffsets.fit(x[order], votes[order], codes[order], actors[order])
    changed = normal.shift(x, 1, 7)
    assert changed.dtype == np.float32
    np.testing.assert_array_equal(changed[order], shuffled.shift(x[order], 1, 7))
    np.testing.assert_array_equal(saved, x)
    np.testing.assert_array_equal(changed, normal.shift(x, 1, 7))
    assert not np.array_equal(changed, normal.shift(x, 1, 8))


def test_offsets_preserve_within_speaker_contrast_across_earlier_turns():
    x, *args = panel()
    offsets = ActorOffsets.fit(x, *args)
    shifted = offsets.shift(x, 41, 0)
    delta = shifted - x
    assert np.all(np.linalg.norm(delta, axis=1) > 0)
    np.testing.assert_allclose(delta[::2], delta[1::2], atol=1e-5)
    recent = np.zeros_like(x)
    recent[1::2] = shifted[::2] / 3
    np.testing.assert_allclose(recent[1::2] - x[::2] / 3, delta[1::2] / 3, atol=1e-5)
    assert np.all(recent[::2] == 0)


def test_donors_are_a_derangement_inside_each_domain():
    bank = ActorOffsets.fit(*panel())
    for epoch in range(7):
        donor, factor = bank.draw(7, epoch)
        np.testing.assert_array_equal(np.sort(donor), np.arange(5))
        np.testing.assert_array_equal(bank.domains[donor], bank.domains)
        assert not np.any(donor == np.arange(5))
        assert factor.shape == (5, 1)
        assert np.all((factor >= 0) & (factor < 1))


def test_rotation_preserves_geometry_and_does_not_depend_on_epoch():
    x, *args = panel()
    x = np.tile(x, (1, 17))
    bank = ActorOffsets.fit(x, *args)
    signs = np.random.default_rng(960012).choice([-1.0, 1.0], size=x.shape[1])
    for epoch in (0, 1, 11):
        delta = bank.shift(x, 12, epoch) - x
        rotated = bank.shift(x, 12, epoch, rotated=True) - x
        np.testing.assert_allclose(delta * signs, rotated, atol=1e-5)
        assert not np.allclose(delta, rotated)
        np.testing.assert_allclose(delta @ delta.T, rotated @ rotated.T, atol=0.002)


def test_unbalanced_counts_and_constant_votes_have_a_finite_solution():
    x, votes, codes, actors = panel()
    votes[:] = 0.125
    subset = [0, 1, 2, 4, 6, 7, 8]
    args = [v[subset] for v in (x, votes, codes, actors)]
    bank = ActorOffsets.fit(*args)
    np.testing.assert_allclose(
        bank.values, ActorOffsets.fit(*args, correction=False).values
    )
    np.testing.assert_allclose(
        bank.values[1], (x[2] - x[:3].astype(np.float64).mean(0)) / 9
    )


@pytest.mark.parametrize(
    "bad", ["vector", "length", "empty", "mass", "negative", "label", "solo", "domain"]
)
def test_reject_incomplete_or_invalid_training_panels(bad):
    x, votes, codes, actors = panel()
    if bad == "vector":
        x[0, 0] = np.inf
    if bad == "length":
        actors = actors[1:]
    if bad == "empty":
        x = x[:, :0]
    if bad == "mass":
        votes[0] *= 0.5
    if bad == "negative":
        votes[0, :2] = [-1, 2]
    if bad == "label":
        votes = votes[:, :-1]
    if bad == "solo":
        actors[:4] = "x"
    if bad == "domain":
        codes[-1] = 2
    with pytest.raises(ValueError):
        ActorOffsets.fit(x, votes, codes, actors)


def test_shifts_refuse_wrong_shapes_and_invalid_seeds():
    x, *args = panel()
    estimates = ActorOffsets.fit(x, *args)
    for altered in [x[:-1], x[:, :1], x.astype(np.float64)]:
        with pytest.raises(ValueError):
            estimates.shift(altered, 15, 0)
    with pytest.raises(ValueError):
        estimates.draw(7, -1)
    with pytest.raises(ValueError):
        estimates.draw(True, 1)
