from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def spans(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_spans

    return v6_spans


def test_unlabeled_ami_targets_cannot_become_negatives(spans):
    row = dict(clean=True, ap_types=[], dsfl_hesit=None, uncertain=True, partial_agree=False)
    assert spans.annotation("ami_scenario", row) is None
    assert spans.annotation("ami_scenario", row | dict(dsfl_hesit=False)) == [-1] * 8 + [0]
    assert spans.annotation("ami_scenario", row | dict(ap_types=["UNC"])) == [-1] * 6 + [1, 0, -1]
    assert spans.annotation("ami_scenario", row | dict(clean=False, dsfl_hesit=True)) is None
    assert spans.annotation("sbc", dict(labels=[1] * 6)) == [1] * 6 + [-1] * 3


def test_no_ticks_after_annotated_end_or_zero_length(spans):
    assert spans.bounds(dict(start=2.4, end=2.55), 90) == (14, 30, 31)
    assert spans.bounds(dict(start=0.02, end=0.079), 90) is None
    assert spans.bounds(dict(start=0.02, end=0.16), 1) == (0, 0, 1)
    assert spans.bounds(dict(start=0, end=5.2), 90) is None


def test_span_history_and_padding_never_enter_pooling(spans, monkeypatch, tmp_path):
    rows = [
        ("a", "team1", np.ones((20, 42)), 3, [0] * 9),
        ("b", "team1", np.full((8, 42), -1), 1, [1] * 9),
    ]
    monkeypatch.setattr(spans, "checked_entries", lambda: [dict(split="train", source="sbc")])
    monkeypatch.setattr(spans, "examples", lambda rec: rows)
    spans.build(tmp_path, "train")
    batches = spans.Spans(tmp_path, "train")
    x, valid = batches.batch(np.array([1, 0]))
    assert valid.tolist() == [[False, True, False, False, False], [False, False, True, True, True]]
    assert (x[0, :8] == -1).all() and (x[0, 8:] == 0).all()
    (tmp_path / "train.f16").write_bytes(b"stale")
    with pytest.raises(ValueError, match="Mismatched"):
        spans.Spans(tmp_path, "train")
