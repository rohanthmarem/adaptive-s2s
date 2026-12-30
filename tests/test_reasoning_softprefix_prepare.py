import numpy as np
import pytest

from scripts import reasoning_softprefix_prepare as prepare


def test_timing_receipt_includes_both_extra_source_hashes(monkeypatch):
    expected = {"fit": "A", "selection": {"weights": 5}, "lineage": "B", "timing": "C"}
    monkeypatch.setattr(prepare.timing, "validate", lambda: expected.copy())
    prepare.verify_listener(expected, {"lineage": "B", "timing": "C"})
    for key in expected:
        changed = expected.copy()
        changed.pop(key)
        with pytest.raises(ValueError):
            prepare.verify_listener(changed, {"lineage": "B", "timing": "C"})
    for key in expected:
        monkeypatch.setattr(prepare.timing, "validate", lambda key=key: expected | {key: "different"})
        with pytest.raises(ValueError):
            prepare.verify_listener(expected, {"lineage": "B", "timing": "C"})
    monkeypatch.setattr(prepare.timing, "validate", lambda: expected)
    with pytest.raises(ValueError):
        prepare.verify_listener(expected, {"lineage": "B", "timing": "other"})


def test_same_numeric_packs_and_no_forward_padding(monkeypatch):
    seen = {"g960": set(), "g8": set()}
    monkeypatch.setattr(prepare.data, "pcm", lambda row: (np.ones(1280), "hash"))
    monkeypatch.setattr(prepare.data, "capture", lambda listener, pcm: (
        np.ones((1,964), np.float32), np.ones((1,8), np.float32)
    ))
    proxy = np.zeros((1,3,388), np.float32)
    proxy[0,0,-4:] = 1
    expected = {"pcm_order":prepare.cohort.fingerprint(["hash"]), "total_ticks":1}
    result, report = prepare.extract(None,"train",[{}],proxy,seen,expected)
    assert report["clock_max_abs"] == 0 and report["slots"] == 1
    assert result["valid"].tolist() == [[True,False,False]]
    for key, dim in (("g960",964), ("g8",8)):
        assert result[key].shape == (1,3,dim)
        assert result[key][0,0].min() == 1 and result[key][0,1:].max() == 0
    with pytest.raises(ValueError, match="Duplicate"):
        prepare.extract(None,"test",[{}],proxy,seen,expected)
    proxy[0,0,-1] = 0
    with pytest.raises(ValueError, match="clock"):
        prepare.extract(None,"test",[{}],proxy,seen,expected)
