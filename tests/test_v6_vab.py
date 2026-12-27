import hashlib

import numpy as np
import pytest

from scripts import v6_vab as study


def test_only_verified_files_from_the_locked_dataset_are_accepted():
    sample = b"pcm"
    verified = {
        "rfilename": "audio/A.wav",
        "size": 3,
        "lfs": {"sha256": hashlib.sha256(sample).hexdigest()},
    }
    assert study.matches(verified, sample)
    assert not study.matches(verified, b"pdm")
    assert not study.matches(verified, sample + b"!")
    license = {
        "rfilename": "LICENSE",
        "size": 3,
        "blobId": hashlib.sha1(b"blob 3\0" + sample).hexdigest(),
    }
    assert study.matches(license, sample)
    with pytest.raises(ValueError):
        study.inventory({"sha": "wrong", "siblings": [license]})
    with pytest.raises(ValueError):
        study.inventory(
            {"sha": study.SPEC["revision"], "siblings": [license, verified, verified]}
        )


def test_excluding_calm_preserves_the_other_seven_classes():
    labels = [
        "angry",
        "disgusted",
        "fearful",
        "happy",
        "neutral",
        "sad",
        "calm",
        "surprised",
    ]
    x = np.array([[0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.60, 0.22]])
    prediction = study.restrict(labels, x)
    assert prediction.shape == (1, 7)
    np.testing.assert_allclose(prediction.sum(-1), 1)
    assert prediction[0, -1] == pytest.approx(0.55)
    with pytest.raises(ValueError):
        study.restrict(labels, np.zeros((1, 8)))


def test_short_tail_gets_only_its_real_sample_weight():
    a, b = np.eye(7)[:2]
    pooled = study.combine([a, b], [48000, 16000])
    np.testing.assert_allclose(pooled, 0.75 * a + 0.25 * b)
    with pytest.raises(ValueError):
        study.combine([a, b], [1, 0])


def test_permutation_of_manifest_and_unknown_classes_are_not_silent():
    ids = ["a", "b"]
    labs = study.SPEC["classes"]
    good = [{"audio_id": k, "required_emotion": labs[i]} for i, k in enumerate(ids)]
    np.testing.assert_array_equal(study.labels(good[::-1], ids, per_class=None), [0, 1])
    for bad in (
        [good[0], good[0]],
        [good[0], dict(good[1], required_emotion="calm")],
        good[:1],
    ):
        with pytest.raises(ValueError):
            study.labels(bad, ids, per_class=None)


def test_partial_reference_gets_paired_support_only():
    y = np.repeat(np.arange(7), 2)
    primary = y.copy()
    primary[0] = 6
    control = y.copy()
    control[0] = -1
    control[2] = 5
    a = study.summary(y, control, primary, {"seed": 2, "draws": 1000})
    assert (a["scored"], a["correct"], a["wins"], a["losses"]) == (13, 12, 1, 0)
    assert a["primary_minus_arm"] == pytest.approx(1 / 13)
    assert a["recall"]["angry"] == 1.0
    with pytest.raises(ValueError):
        study.summary(y, primary, control, {"seed": 2, "draws": 1})


def test_no_cached_predictions_reused_across_revisions(tmp_path):
    path = tmp_path / "x.npz"
    data = np.ones((2, 2, 7)) / 7
    np.savez(path, probs=data, tag="A")
    np.testing.assert_array_equal(study.stored(path, "A"), data)
    with pytest.raises(ValueError):
        study.stored(path, "B")
    np.savez(path, probs=data * 0.5, tag="A")
    with pytest.raises(ValueError):
        study.stored(path, "A")


def test_vab_wide_feature_extraction_keeps_pitch_history():
    from adaptive_s2s.causal_prosody import extract_causal_frames
    from adaptive_s2s.delivery_model import SAMPLES

    x = np.arange(SAMPLES * 114, dtype=np.float32)
    audio = (
        0.13 * np.sin(0.088 * x + 2 * np.sin(0.001 * x)) + 0.02 * np.sin(x * 0.29)
    ).astype(np.float32)
    audio[:SAMPLES] = 0.0
    expected = extract_causal_frames(audio)[0]
    np.testing.assert_allclose(
        study.continuous_frames(audio, 48), expected, atol=1e-6, rtol=1e-6
    )
    with pytest.raises(ValueError):
        study.continuous_frames(audio[:-1], 48)
