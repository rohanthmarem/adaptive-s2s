import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from eval_es_corpus import leave_source_out, sample


def test_sample_uses_all_sources_even_if_dominance_is_missing():
    files = [
        f"Corpus_Globalv1/Audio{s}/Audio{s}_{i}-01-04-0.wav"
        for s in range(1, 15)
        for i in range(64)
    ]
    result = list(sample(files))
    assert len(set(result)) == 224
    assert set(result).isdisjoint(sample(files, replication=True))
    assert {r[1] for r in result} == set(range(1, 15))
    assert all(r[2:] == (1, 4) for r in result)


def test_held_out_ratings_cannot_affect_own_predictions():
    rng = np.random.default_rng(11)
    features = rng.normal(size=(24, 5))
    groups = np.arange(24) % 4
    y = rng.normal(size=(24, 2))
    baseline = leave_source_out(features, y, groups)
    y[groups == 0] += 100
    changed = leave_source_out(features, y, groups)
    np.testing.assert_allclose(baseline[groups == 0], changed[groups == 0])
    assert not np.allclose(baseline[groups == 1], changed[groups == 1])
