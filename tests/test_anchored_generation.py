from types import SimpleNamespace

import numpy as np
import pytest


def pick(text, acoustic, weight=0.5, floor=0.1):
    from inkling_duplex.anchored_generation import choose

    t, a = [np.array([x], dtype=np.float32) for x in (text, acoustic)]
    token, english, cue, valid = choose(np, t, a, weight, floor)
    assert valid.item()
    return token.item(), english.item(), cue.item()


def test_anchored_choice_requires_text_support_even_with_confident_audio():
    assert pick([4.0, -2.0, 3.0], [0.5, 24.0, 2.5]) == (2, 0, 1)
    assert pick([0.1, 1.0], [2.0, 0.1]) == (0, 1, 0)
    assert pick([0.2, 5.0, 0.0], [9.0, 0.5, 0.4], 0.9, 0.2) == (1, 1, 0)
    assert pick([3.0, 0.2, 0.3], [0.5, 0.6, 4.0], 0.5, 0.1) == (0, 0, 2)
    assert pick([3.0, 0.2, 0.3], [0.5, 0.6, 4.0], 0.5, 0.01) == (2, 0, 2)
    assert pick([0.0, 0.1], [3.0, 0.0], 0.0) == (1, 1, 0)
    assert pick([0.0, 0.1], [3.0, 0.0], 1.0, 1.0) == (1, 1, 0)
    assert pick([4.0, 4.0], [2.0, 2.0]) == (0, 0, 0)


def test_geometric_pool_uses_logits_and_independent_additive_offsets():
    rng = np.random.default_rng(552)
    for _ in range(200):
        x, y = rng.normal(size=(2, 32)) * 2
        t = np.exp(x)
        a = np.exp(y)
        allowed = t / t.max() >= 0.1
        product = np.where(allowed, t**0.37 * a**0.63, 0)
        assert pick(x, y, 0.63)[0] == int(product.argmax())
        assert pick(x + 9, y - 21, 0.63) == pick(x, y, 0.63)


def test_invalid_activation_never_commits_and_parameters_fail_fast():
    from inkling_duplex.anchored_generation import choose

    values = np.array([[1.0, 2.0, 3.0]], np.float16)
    for broken in (np.nan, np.inf, -np.inf):
        a = values.copy()
        a[0, 1] = broken
        with np.errstate(all="ignore"):
            assert not choose(np, a, values, 0.5, 0.1)[-1].item()
            assert not choose(np, values, a, 0.5, 0.1)[-1].item()
    for weight, floor in (
        (-0.1, 0.1),
        (1.1, 0.4),
        (0.6, 0),
        (0.5, 1.1),
        (np.nan, 0.1),
        (0.5, np.nan),
    ):
        with pytest.raises(ValueError):
            choose(np, values, values, weight, floor)
    for a in (np.zeros((1, 0)), np.ones((2, 3)), np.ones((3,)), np.ones((1, 4))):
        with pytest.raises(ValueError):
            choose(np, values, a, 0.5, 0.1)


class CacheFixture:
    def __init__(self):
        self.calls = []
        self.prefixes = []
        self.caches = []
        self.text = SimpleNamespace(make_cache=self.cache)

    def cache(self):
        node = []
        self.caches.append(node)
        return node

    def prefix(self, ids, pad, **features):
        assert pad == 99
        self.prefixes.append((ids, features))
        return ids, features.get("slots")

    def advance(self, ids, cache, embeddings=None):
        first = cache is self.caches[0]
        cache.append(ids[0].tolist())
        self.calls.append((first, embeddings is not None))
        if len(cache) == 1:
            return np.array([[4.0, -1.0, 3.0, -8.0] if first else [0.5, 24.0, 2.5, -7.0]])
        if len(cache) == 2:
            return np.array([[4.0, 3.0, 1.0, -4.0] if first else [5.0, 3.0, 0.0, -6.0]])
        return np.array([[0.0, 0.0, 0.0, 4.0]])


def test_both_branches_reconsume_the_selected_prefix_without_sharing_state():
    from inkling_duplex.anchored_generation import generate

    decoder = CacheFixture()
    text = np.array([[1, 8, 7]])
    audio = np.array([[1, 23, 8, 7]])
    features = {"bridge": object(), "slots": object(), "zero": False}
    result = generate(decoder, text, audio, features, 99, [3], 5, xp=np)
    assert result.tokens == [2, 0, 3]
    assert result.changed_from_text == 1 and result.changed_from_audio == 1
    assert decoder.caches == [[[1, 8, 7], [2], [0]], [[1, 23, 8, 7], [2], [0]]]
    assert decoder.calls == [(True, False), (False, True)] + [(True, False), (False, False)] * 2
    assert decoder.prefixes[0][1] == {} and decoder.prefixes[1][1] == features
    assert 0 <= result.first <= result.elapsed
    limited = generate(decoder, text, audio, features, 99, [3], 1, xp=np)
    assert len(limited.tokens) == 1 and limited.tokens[-1] != 3
    assert len(decoder.caches) == 4
    with pytest.raises(ValueError):
        generate(decoder, text, audio, {}, 99, [3], 1, xp=np)


def test_half_precision_arithmetic_avoids_low_value_overflow():
    from inkling_duplex.anchored_generation import choose

    text = np.array([[-65504, 65504, 2]], np.float16)
    with np.errstate(over="raise"):
        choice, _, _, valid = choose(np, text, -text, 0.8, 0.01)
    assert choice.item() == 1 and valid.item()
