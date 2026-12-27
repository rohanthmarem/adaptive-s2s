import numpy as np
import pytest

from scripts import ears_exposure as audit


def speech(seed=71, frames=169):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(frames, 42))
    x = (x + np.roll(x, 1, axis=0) + np.roll(x, 2, axis=0)) / 3
    return x.astype(np.float32)


def test_center_rejects_silence_and_stationary_spectrum():
    base = speech()
    assert audit.anchor(np.zeros((88, 42))) is None
    assert audit.anchor(np.repeat(base[:1], 110, axis=0)) is None
    assert audit.anchor(base[: audit.SPAN - 1]) is None
    with pytest.raises(ValueError):
        audit.anchor(base[:, :8])


def test_centered_match_tolerates_level_and_static_filter():
    a = speech()[: audit.SPAN]
    b = 2 * a + np.arange(len(a))[:, None] + np.arange(42)[None, :]
    assert np.vdot(audit.signature(a), audit.signature(b)) == pytest.approx(
        1.0, abs=1e-5
    )


def test_shifted_crop_recovered_with_same_offsets_after_batch_boundary():
    ref = [speech(seed) for seed in range(48)]
    query = [ref[i][11:120] for i in (0, 47, 29)] + [speech(76), ref[3][:10]]
    matches = audit.search(query, ref, block_size=13)
    for i, (answer, idx) in enumerate(zip(matches[:3], [0, 47, 29], strict=True)):
        assert answer["source"] == idx
        assert answer["delta"] == 11
        assert answer["score"] == pytest.approx(1.0, abs=1e-5)
        assert answer["n"] > 0
    assert matches[3]["score"] < audit.THRESHOLD
    assert matches[4] is None


def test_permuting_source_order_only_changes_row_numbers():
    refs = [speech(i) for i in range(18)]
    out = audit.search([refs[4]], list(reversed(refs)), block_size=20)
    assert out[0]["source"] == 13 and out[0]["score"] > 0.999
