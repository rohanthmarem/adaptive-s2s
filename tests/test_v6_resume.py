import numpy as np
import pytest


def test_replay_keeps_exact_rng_continuation_and_invalidates_stale_input(
    tmp_path, monkeypatch
):
    torch = pytest.importorskip("torch")
    from scripts import v6_resume as resume

    cache = tmp_path / "seed"
    folds = [np.arange(12), np.arange(12, 20), np.arange(20, 27)]
    calls = []

    def train():
        calls.append(True)
        return {"WA": 0.5, "best_epoch": 3}, torch.randint(0, 8, (7,)).numpy()

    torch.manual_seed(51)
    initial = torch.get_rng_state()
    a, p = resume.execute(cache, "original", folds, train)
    rand = torch.rand(10)
    assert len(calls) == 1
    torch.set_rng_state(initial)
    b, q = resume.execute(cache, "original", folds, train)
    assert len(calls) == 1
    assert torch.equal(torch.rand(10), rand)
    assert a == b
    np.testing.assert_array_equal(p, q)
    for identity, parts, seed in (
        ("changed", folds, 51),
        ("original", folds[::-1], 51),
        ("original", folds, 52),
    ):
        torch.manual_seed(seed)
        with pytest.raises(ValueError, match="mismatch"):
            resume.execute(cache, identity, parts, train)
    assert len(calls) == 1
    torch.manual_seed(51)
    path = cache.with_suffix(".npz")
    with np.load(path) as record:
        altered = dict(record)
    altered["prediction"][1] = 9
    np.savez(path, **altered)
    with pytest.raises(ValueError):
        resume.execute(cache, "original", folds, train)


def test_compact_batches_match_normal_features_for_two_folds(monkeypatch):
    from pathlib import Path

    import torch

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_paper import run_fold

    torch.set_num_threads(1)
    torch.manual_seed(784)
    features = torch.randn(161, 5, 56).half()
    weights = torch.full((161, 5), 0.2)
    y = torch.arange(161) % 8

    def results(full):
        torch.manual_seed(42)
        return [
            run_fold(
                full,
                weights,
                y,
                (np.arange(129), np.arange(129, 145), np.arange(145, 161)),
                4,
            )
            for _ in range(2)
        ]

    for (r, p), (s, q) in zip(
        results(features), results(features.float()), strict=True
    ):
        np.testing.assert_array_equal(p, q)
        assert r == s
