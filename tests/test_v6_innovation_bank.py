import numpy as np
import pytest
import torch
from test_innovation import assembled

from scripts import v6_innovation_bank as bank


def raw_bank():
    n = np.array([8, 92, 12, 60, 72, 28, 16], dtype="i8")
    return np.random.default_rng(6).normal(size=(n.sum(), 6)).astype("f2"), n


@pytest.mark.parametrize("width,centered", [(24, True), (12, False)])
@torch.inference_mode()
def test_streaming_every_sequence_irregular_nonleaking_pooled_replay(width, centered):
    model = assembled(width, centered)
    x, lengths = raw_bank()
    h, counts, worst = bank.causal(model, x, lengths, 3)
    assert h.dtype == np.float16 and np.array_equal(counts, lengths // 4)
    assert worst < 2e-5
    folded = bank.moments(h, counts)
    assert folded.dtype == np.float64
    entries = torch.from_numpy(x).float().split(lengths.tolist())
    ref = [model.encode(w[None])[0][0].numpy().astype("f2").astype("f8") for w in entries]
    reference = np.stack([np.r_[v.mean(0), v.std(0)] for v in ref])
    np.testing.assert_allclose(folded, reference, rtol=1e-3, atol=3e-4)
    a = bank.moments(h[:, :16], counts)
    np.testing.assert_array_equal(bank.subspace(folded, "first"), a)
    b = bank.moments(h[:, 16:], counts)
    np.testing.assert_array_equal(bank.subspace(folded, "last"), b)
    np.testing.assert_array_equal(
        bank.subspace(folded, "last"), bank.subspace(bank.join(a, b), "last")
    )
    np.testing.assert_array_equal(folded, bank.join(a, b))


def test_moments_use_population_sd_and_no_cross_turn_state():
    x = np.asarray([[1, 2], [2, 0], [3, -2], [100, 9]], dtype="f2")
    folded = bank.moments(x, np.array([3, 1]))
    np.testing.assert_allclose(folded, [[2, 0, (2 / 3) ** 0.5, (8 / 3) ** 0.5], [100, 9, 0, 0]])
    for n in ([1, 1], [2, 2, 0], [-1, 5], [3.0, 1.0], []):
        with pytest.raises(ValueError):
            bank.moments(x, np.array(n))
    x[0, 1] = np.nan
    with pytest.raises(ValueError):
        bank.moments(x, np.array([4]))


def test_static_is_orthogonal_not_trained_or_pooled_first():
    rng = np.random.default_rng(513)
    x = rng.normal(size=(45, 26)).astype("f2")
    p = bank.basis(26, 12)
    np.testing.assert_array_equal(p, bank.basis(26, 12))
    np.testing.assert_allclose(p.T @ p, np.eye(12), atol=1e-12)
    n = np.array([14, 31])
    projected = (x.astype("f8") @ p).astype("f2")
    np.testing.assert_array_equal(bank.project(x, n, 12), bank.moments(projected, n))
    with pytest.raises(ValueError):
        bank.basis(11, 12)
    with pytest.raises(ValueError):
        bank.subspace(np.ones((5, 15)), "first")
    with pytest.raises(ValueError):
        bank.subspace(np.ones((5, 16)), "arbitrary")
    with pytest.raises(ValueError):
        bank.join(np.zeros((3, 10)), np.zeros((3, 16)))


@torch.no_grad()
def test_no_bad_grid_or_switched_cache():
    x, n = raw_bank()
    model = assembled()
    for counts in (n + 1, n[:4], n.reshape(-1, 1), np.where(n == 8, 0, n)):
        with pytest.raises(ValueError):
            bank.causal(model, x, counts, 3)
    with pytest.raises(ValueError):
        bank.causal(model.train(), x, n, 3)
    prev = model.eval().encode

    def wrong(values, state=None):
        y, stash = prev(values, state)
        return (y if state is None else y + 0.1), stash

    model.encode = wrong
    with pytest.raises(ValueError):
        bank.causal(model, x, n, 3)


@torch.inference_mode()
def test_teacher_bounded_allocation_and_order_across_slices(monkeypatch):
    sizes = []

    def sliced(_, waves):
        sizes.append(len(waves))
        values = np.array([[v[0]] for v in waves], dtype=np.float16)
        return {
            "states": np.broadcast_to(values, (len(waves), 768)),
            "lengths": np.ones(len(values), dtype=int),
        }

    waves = [np.full(3 + (i * 37) % 157, i) for i in range(311)]
    monkeypatch.setattr(bank.language, "teacher_states", sliced)
    actual = bank.teacher(waves, None)
    np.testing.assert_array_equal(actual["pooled"][:, 0], np.arange(311))
    assert sizes == [128, 128, 55] and int(actual["frames"]) == 311
    assert not actual["pooled"][:, 768:].any()


@torch.inference_mode()
def test_dual_anchor_equals_separate_extraction_and_restart():
    x, n = raw_bank()
    model = assembled()
    small, counts, _ = bank.causal(model.anchor, x, n, 2)
    paired, observed, _ = bank.causal(model, x, n, 2)
    np.testing.assert_array_equal(paired[:, : small.shape[1]], small)
    np.testing.assert_array_equal(observed, counts)
    np.testing.assert_array_equal(
        bank.moments(small, counts), bank.subspace(bank.moments(paired, observed), "first")
    )
