from copy import deepcopy

import numpy as np
import pytest
import torch

from scripts import v6_speech_centroids_data as data


def example():
    panel = {
        "clips": [
            {"delivery": name, "speaker": str(i % 2), "split": "train", "audio_path": str(i)}
            for i, name in enumerate(data.PLAN["labels"])
        ]
    }
    return panel, data.corpus.fingerprint(panel)


def test_fit_uses_unique_training_clips_only():
    panel, order = example()
    labels, actors = data.classes(panel, order, 5, 2)
    assert torch.equal(labels, torch.arange(5))
    assert actors.tolist() == [0, 1, 0, 1, 0]


@pytest.mark.parametrize(
    "change", ["test", "val", "duplicate", "label", "count", "order", "speakers", "empty"]
)
def test_reject_other_splits_and_observation_changes(change):
    panel, checksum = example()
    rows = panel["clips"]
    if change in ("test", "val"):
        rows[0]["split"] = change
    if change == "duplicate":
        rows[2]["audio_path"] = rows[0]["audio_path"]
    if change == "label":
        rows[1]["delivery"] = "other"
    if change == "empty":
        rows[0]["speaker"] = ""
    if change == "order":
        rows.reverse()
    if change != "order":
        checksum = data.corpus.fingerprint(panel)
    with pytest.raises(ValueError):
        data.classes(
            panel, checksum, 4 if change == "count" else 5, 3 if change == "speakers" else 2
        )


def test_publish_and_replay(tmp_path):
    p = tmp_path / "x.npy"
    x = torch.ones(5, 8, 324)
    x[:, :, -3] = 0.32
    x[:, :, -4] = x[:, :, -3].cumsum(1)
    spec = data.archive(p, x, True)
    assert spec["sha"] == data.ps.digest(p)
    assert np.array_equal(np.load(p, allow_pickle=False), x.numpy())
    assert data.archive(p, x, False) == spec
    with pytest.raises(FileExistsError):
        data.archive(p, x, True)
    y = x.clone()
    y[1, 2, 17] += 0.01
    with pytest.raises(ValueError):
        data.archive(p, y, False)
    with p.open("ab") as f:
        f.write(b"hidden")
    with pytest.raises(ValueError):
        data.archive(p, x, False)


def test_registered_design(monkeypatch):
    assert data.protocol()["primary"] == "wf_gated"
    original = deepcopy(data.PLAN)
    monkeypatch.setitem(original["inference"], "bins", 7)
    monkeypatch.setattr(data, "PLAN", original)
    with pytest.raises(ValueError):
        data.protocol()
