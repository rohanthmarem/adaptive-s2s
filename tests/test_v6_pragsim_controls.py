from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def controls(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_pragsim_controls
    return v6_pragsim_controls


def test_partial_bootstrap_refits_condition_and_duration_for_each_resample(controls):
    rng = np.random.default_rng(7)
    category = np.repeat(np.arange(5), 9)
    z = rng.normal(size=len(category))
    y = category - z + rng.normal(size=len(category))
    x = np.column_stack([y, 2 * category + z + rng.normal(size=len(y)), -y])
    samples = np.vstack([np.ones(len(y)), rng.integers(0, 3, len(y))])
    samples[1, category == 1] = 0
    scores = controls.adjusted(y, x, category, z, samples)
    for i, sample in enumerate(samples):
        idx = np.repeat(np.arange(len(y)), sample.astype(int))
        a = np.column_stack([np.eye(5)[category], z])[idx]
        values = np.column_stack([y, x])[idx]
        residuals = values - a @ np.linalg.lstsq(a, values, rcond=None)[0]
        assert scores[i] == pytest.approx(np.corrcoef(residuals.T)[0, 1:], abs=1e-9)


def test_no_signal_after_removing_reader_and_method_is_not_a_neutral_result(controls):
    rng = np.random.default_rng(31)
    n = 60
    y = rng.normal(size=n)
    d = rng.normal(size=n)
    g = np.repeat(np.arange(6), 10)
    score = controls.adjusted(y, np.column_stack([g, y]), g, d, np.ones((1, n)))
    assert np.isnan(score[0, 0])
    assert score[0, 1] == pytest.approx(1)


def test_human_fit_never_uses_synthetic_or_test_targets(controls):
    rng = np.random.default_rng(6)
    x = rng.normal(size=(60, 8))
    y = rng.normal(size=60)
    m = np.tile(np.arange(1, 7), 10)
    sessions = np.repeat(["EN1", "EN2", "ES"], 20)
    groups = np.tile(np.arange(10), 6)
    full, human = controls.fits(x, y, sessions, groups, m)
    marked = y.copy()
    marked[(m == 6) | (sessions != "EN1")] += 20
    after, clean = controls.fits(x, marked, sessions, groups, m)
    test = (sessions != "EN1") & (m != 6)
    assert np.isfinite(human[test]).all()
    assert np.isnan(human[~test]).all()
    assert np.allclose(human[test], clean[test])
    assert not np.allclose(full[test], after[test])


def test_exact_matching_strata_across_sessions(controls):
    rows = [{"session": s, "method": m, "reader": r, "seed": i}
            for s in ["EN1", "ES"] for m in [1, 2] for r in "ad" for i in range(6)]
    order = controls.shuffled(rows)
    assert sorted(order) == list(range(len(rows)))
    for row, i in zip(rows, order):
        assert row["seed"] != rows[i]["seed"]
        assert all(row[key] == rows[i][key] for key in ["session", "method", "reader"])


def test_additional_encoders_preserve_existing_scores_and_design(controls):
    base = {"encoders": {"v5": "a"}, "scores": {"v5": [0.3, 0.5]}, "pairs": 19}
    larger = {"encoders": {"v5": "a", "wide": "b"}, "scores": {"v5": [0.3, 0.5 + 1e-13]}, "pairs": 19}
    controls.require_reproduction(base, larger)
    for changes in ({"pairs": 18}, {"encoders": {}}, {"scores": {"v5": [.2, .5]}},
                    {"scores": {"v5": [.3]}}, {"scores": {"v5": [.3, float("nan")]}}):
        with pytest.raises(ValueError):
            controls.require_reproduction(base, larger | changes)
