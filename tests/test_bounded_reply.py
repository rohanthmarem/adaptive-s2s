from math import log
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from inkling_duplex import bounded_reply as br


def sample(n, offset=0):
    slot = torch.arange(6 * 8, dtype=torch.float32).reshape(1, 6, 8) + offset
    slot[:, n:] = 0
    slot[0, :n, -4] = torch.arange(1, n + 1) * 0.32
    slot[0, :n, -3] = 0.32
    return slot


def test_acoustic_centering_and_midpoints_preserve_metadata_padding_and_inputs():
    receiver = sample(3)
    center = torch.linspace(0.25, 0.91, 8)
    donor = sample(5, 100)
    stored = receiver.clone()
    const = br.replace_content(receiver, center)
    moved = br.replace_content(receiver, center, donor)
    assert torch.equal(const[:, :3, :4], center[:4].expand(1, 3, 4))
    assert torch.equal(moved[:, :3, :4], donor[:, [0, 2, 4], :4])
    assert torch.equal(
        br.replace_content(donor, center, receiver)[0, :5, :4], receiver[0, [0, 0, 1, 2, 2], :4]
    )
    for v in (const, moved):
        assert torch.equal(v[:, :, 4:], stored[:, :, 4:])
        assert torch.all(v[:, 3:] == 0)
    assert torch.equal(receiver, stored)


def test_reject_invalid_clock_padding_or_center():
    valid = sample(2)
    corrupt = valid.clone()
    corrupt[0, -1, 0] = 1
    with pytest.raises(ValueError):
        br.replace_content(corrupt, torch.ones(8))
    with pytest.raises(ValueError):
        br.replace_content(valid, torch.ones(8), corrupt)
    for c in (torch.ones(4), torch.ones(2, 8), torch.full((8,), torch.nan)):
        with pytest.raises(ValueError):
            br.replace_content(valid, c)
    with pytest.raises(ValueError):
        br.replace_content(valid.repeat(2, 1, 1), torch.zeros(8))


def test_per_prefix_bound_and_shift_invariance():
    rng = np.random.default_rng(32917)
    for length in (11, 256):
        for _ in range(26):
            t, a, c = [rng.normal(size=(1, length)).astype("f4") for j in range(3)]
            prior = np.argmax(t)
            for group, delta in (((t, a), a - t), ((t, a, c), a - c)):
                ref = t + np.clip(delta - delta[0, prior], -log(2), log(2))
                token, top, gap = br.decision(np, group)
                assert top == prior
                assert token == int(np.argmax(ref))
                assert gap == pytest.approx(float(t.max() - t[0, token]))
                assert np.exp(t[0, token] - t.max()) >= 0.5 - 1e-6
                assert br.decision(np, tuple(v + 2.0 for v in group))[0] == token
            assert br.decision(np, (t, a, a)) == (prior, prior, 0.0)


def test_no_independent_branch_divergence_or_unbounded_overrides():
    t = np.array([[0.7, 0.32, 0]], dtype="f2")
    a = np.array([[-100, 2, 5000]], dtype="f2")
    c = np.array([[0.0, -9, 0]], dtype="f2")
    assert br.decision(np, (t, a, c))[:2] == (1, 0)
    assert br.decision(np, (a,)) == (2, 2, 0.0)
    assert br.decision(np, (t,)) == (0, 0, 0.0)
    for bad in (
        (),
        (a, t, c, t),
        (t[0],),
        (t, t[:, :1]),
        (np.vstack([a, t]),),
        (np.empty((1, 0)),),
    ):
        with pytest.raises(ValueError):
            br.decision(np, bad)
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(FloatingPointError):
            br.decision(np, (t, a, np.array([[1, 1, bad]])))


class Model:
    def __init__(self):
        self.text = SimpleNamespace(make_cache=self.cache)
        self.caches = []
        self.plans = {
            7: [[2.0, 1.8, 0.0], [0.0, -4.0, 4.0]],
            8: [[0.0, 6.0, 0.0], [9.0, 0.0, 0.0]],
            9: [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        }

    def cache(self):
        value = []
        self.caches.append(value)
        return value

    def prefix(self, ids, pad, **kwargs):
        return ids, kwargs.get("bridge")

    def advance(self, ids, cache, embeddings=None):
        cache.extend(ids[0].tolist())
        return np.array([self.plans[cache[0]][len(cache) - 1]], dtype=np.float32)


def test_follows_one_selected_prefix_with_three_clean_independent_caches_and_eos():
    model = Model()
    args = {n: (np.array([[i]]), {}) for i, n in enumerate("TAC", 7)}
    for _ in range(2):
        r = br.generate(model, "residual", args, 5, [2], 4, xp=np)
        assert r["tokens"] == [1, 2]
        assert r["changed"] == 1
        assert r["max_gap"] == pytest.approx(0.2, abs=1e-6)
        assert r["seconds"] >= r["first_s"] > 0
    assert model.caches == [[7, 1], [8, 1], [9, 1]] * 2
    truncated = br.generate(model, "audio_text", args, 5, [2], 1, xp=np)
    assert truncated["tokens"] == [1]
    assert br.generate(model, "text", args, 5, [2], 2, xp=np)["tokens"] == [0, 2]
    with pytest.raises(ValueError):
        br.generate(model, "bad", args, 5, [2], 1, xp=np)
    with pytest.raises(ValueError):
        br.generate(model, "shuffled", args, 5, [2], 1, xp=np)
