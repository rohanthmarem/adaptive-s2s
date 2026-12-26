from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def method(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_lexical_removal

    return v6_lexical_removal


def test_erased_word_centroids_coincide_at_all_positions(method):
    rng = np.random.default_rng(77)
    y = np.repeat(np.arange(4), 40)
    samples = rng.normal(size=(len(y), 3, 15))
    samples[:, :, :3] += y[:, None, None]
    p, b, rank = method.operator(samples, y, 1.0)
    result = samples @ p.T + b
    assert rank == 9
    for k in range(4):
        np.testing.assert_allclose(result[y == k].mean(0), result.mean(0), atol=1e-8)
    np.testing.assert_allclose(result.mean((0, 1)), samples.mean((0, 1)), atol=1e-8)
    np.testing.assert_allclose(p @ p, p, atol=1e-8)


def test_degenerate_covariance_is_safe(method):
    y = np.array([0, 1] * 4)
    samples = np.ones((8, 1, 3))
    p, b, rank = method.operator(samples, y, 1.0)
    assert rank == 0
    np.testing.assert_array_equal(p, np.eye(3))
    np.testing.assert_array_equal(b, np.zeros(3))
    with pytest.raises(ValueError):
        method.operator(samples, y, 1.1)


def test_partial_strength_and_folded_head(method):
    rng = np.random.default_rng(7)
    y = np.repeat(np.arange(3), 24)
    x = rng.normal(size=(72, 1, 10))
    w, b = rng.normal(size=(14, 10)), rng.normal(size=14)
    p, q, _ = method.operator(x, y, 0.5)
    new_w, new_b = method.compose(w, b, p, q)
    np.testing.assert_allclose(x @ new_w.T + new_b, (x @ p.T + q) @ w.T + b, atol=2e-6)
    delta = x[y == 0].mean(0) - x[y == 2].mean(0)
    np.testing.assert_allclose(delta @ p.T, delta / 2)


def test_portable_vocab_must_pass_both_corpora_and_both_encoders(method):
    import json
    report = json.loads(Path("experiments/encoder_v6/erasure117.json").read_text())
    result = method.ranking(report)
    assert result["eligible"] == ["mean", "half"]
    assert not result["conditions"]["position"]["gain117"]["passes"]
    assert result["conditions"]["mean"]["plain117"]["passes"]
    report["split"] = "test"
    with pytest.raises(ValueError):
        method.ranking(report)
