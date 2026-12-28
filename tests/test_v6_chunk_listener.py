import numpy as np
import pytest

from scripts import v6_chunk_listener as study


@pytest.mark.parametrize("branch", ["converted", "adapted"])
def test_fusion_concatenates_the_unchanged_anchor_and_last_tap_statistics(branch):
    anchor = np.random.default_rng(6).standard_normal((4, 640), dtype=np.float32)
    features = np.random.default_rng(7).standard_normal((4, 1536), dtype=np.float32)
    alone = study.combine(branch, features, None)
    joint = study.combine(branch + "_fused", features, anchor)
    np.testing.assert_array_equal(joint[:, :640], anchor)
    np.testing.assert_array_equal(joint[:, 640:], alone)
    assert joint.shape == (4, 2176) and joint.dtype == np.float32
    for bad in (
        None,
        anchor[:3],
        anchor.astype(float),
        anchor[:, :-1],
        np.full_like(anchor, np.nan),
    ):
        with pytest.raises(ValueError):
            study.combine(branch + "_fused", features, bad)
    for bad in (features.astype(float), features[:, 1:], np.full_like(features, np.inf)):
        with pytest.raises(ValueError):
            study.combine(branch, bad, None)
    with pytest.raises(ValueError):
        study.combine("unknown", features, None)


def test_frozen_head_paths_preserve_arm_seed_and_type():
    for arm in study.bank.ARMS:
        seed = study.fit.CFG["seeds"][0]
        name = "relative"
        path, meta = study.case(arm, seed, name, {"arm": arm})
        assert path.stem == f"{arm}.{name}.{seed}"
        assert meta == {"arm": arm, "seed": seed, "network": name}
        for args in [("bad", seed, name), (arm, -1, name), (arm, seed, "missing")]:
            with pytest.raises(ValueError):
                study.case(*args, {"arm": arm})
        with pytest.raises(ValueError):
            study.case(arm, seed, name, {"arm": "other"})


def test_no_recalibration_after_freeze(monkeypatch, tmp_path):
    fit = tmp_path / "seal.json"
    fit.touch()
    monkeypatch.setattr(study.bank, "FIT", fit)
    with pytest.raises(ValueError):
        study.calibrate("converted", True)
