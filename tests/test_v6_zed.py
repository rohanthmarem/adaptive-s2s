import numpy as np
import pytest

from scripts import v6_zed as zed


def test_eder_preserves_fractional_boundaries_and_last_partial_tick():
    y = zed.reference(0.175, "angry", 0.06, 0.13)
    np.testing.assert_allclose(
        y, [[0.060, 0.020, 0, 0], [0.030, 0.050, 0, 0], [0.015, 0, 0, 0]], atol=1e-9
    )
    p = np.eye(4)[[0, 1, 1]]
    score = zed.observation(y, p)
    assert score["EDER"] == pytest.approx(1 - 0.11 / 0.175)
    assert score["late"] == pytest.approx(1 - 0.09 / 0.175)
    assert np.array(score["confusion"]).sum() == pytest.approx(0.175)
    assert score["hit"] == pytest.approx(0.05 / 0.07)
    assert score["quiet"] == pytest.approx(0.06 / 0.105)


def test_perfect_constant_and_absent_intervals():
    y = zed.reference(0.32, "sad", 0, 0.32)
    p = np.eye(4)[[3] * 4]
    result = zed.observation(y, p)
    assert p.shape == y.shape
    assert result["EDER"] == pytest.approx(0)
    assert result["quiet"] is None
    assert result["event_AP"] is None
    assert result["late"] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        zed.observation(y, p[:3])
    with pytest.raises(ValueError):
        zed.reference(0.32, "happy", 0.13, 0.34)
    with pytest.raises(ValueError):
        zed.reference(0.32, "calm", 0.1, 0.3)


def test_eder_averages_per_utterance_with_speaker_cluster_uncertainty():
    groups = ["s1", "s1", "s1", "s2"]
    z = np.array([0.0, 0.0, 0.0, 0.8])
    result = zed.paired(z, np.zeros_like(z), groups)
    assert result["mean"] == pytest.approx(0.2)
    assert result["speaker_macro"] == pytest.approx(0.4)
    assert result["ci95"] == pytest.approx([0.0, 0.8])
    with pytest.raises(ValueError):
        zed.paired(z, z, groups[:2])


def test_soft_event_ap_respects_tied_scores_and_nonuniform_duration():
    ref = zed.reference(0.2, "happy", 0.04, 0.12)
    model = np.ones_like(ref) / 4
    assert zed.observation(ref, model)["event_AP"] == pytest.approx(0.4)
    model = np.eye(4)[[2, 2, 0]]
    assert zed.observation(ref, model)["event_AP"] == pytest.approx(0.5)
