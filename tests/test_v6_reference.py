from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def reference(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_reference

    return v6_reference


def test_paper_style_split_covers_every_clip_once(reference):
    folds = list(reference.clip_folds(1440, 20261226))
    assert len(folds) == 10
    for train, validation, test in folds:
        assert (len(train), len(validation), len(test)) == (1152, 144, 144)
        assert len(set(train) | set(validation) | set(test)) == 1440
    assert sorted(np.concatenate([t for _, _, t in folds])) == list(range(1440))


def test_training_pack_rejects_held_out_rows(reference, tmp_path):
    from v6_data import pack

    with pytest.raises(ValueError, match="exclude test"):
        pack(tmp_path / "bad.npz", [{"split": "train"}, {"split": "test"}], None, None)
