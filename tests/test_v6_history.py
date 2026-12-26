from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def imports(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_history_pack_uses_only_train_and_separates_speakers():
    from v6_history import pack

    rows = [{"speaker": "speaker_" + str(i // 4), "index": i, "corpus": "a",
             "split": "validation" if i == 2 else "train"} for i in range(8)]
    rng = np.random.default_rng(22)
    waves = [rng.normal(0, 0.1, size=1280 * 10).astype(np.float32) for _ in rows]

    def read(r):
        assert r["split"] == "train"
        return waves[r["index"]]

    data = pack(rows, read)
    assert data["history_frames"].shape[1:] == (4, 42)
    entries = data["history_ranges"]
    assert sorted(entries[:, 0]) == sorted(list(set(range(8)) - {2}) * 2)
    assert len(set(entries[:, 1])) == 4
    for key in set(entries[:, 1]):
        group = entries[entries[:, 1] == key]
        assert len({rows[i]["speaker"] for i in group[:, 0]}) == 1
        assert len(set(group[:, 5])) == 1
        assert group[0, 2] == key


def test_history_auxiliary_loss_never_sees_other_tracks_or_future(tmp_path):
    from train_v6 import History
    from v6_history import pack

    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

    rows = [{"speaker": "s", "n": i, "corpus": "a", "split": "train"} for i in range(5)]
    x = pack(rows, lambda r: np.full(13 * 1280, 0.01 * (r["n"] + 1), np.float32))
    path = tmp_path / "data.npz"
    np.savez(path, train=np.ones(5, dtype=bool), **x)
    archive = History(path, torch.arange(5), seed=29, length=40)
    selected = torch.arange(10)
    frames, live, pooled, ids = archive.batch(selected)
    for i, (row, start, _, end, _, _) in enumerate(x["history_ranges"]):
        wanted = x["history_frames"][max(start, end - 40):end].reshape(-1, 42)
        assert ids[i] == row
        assert live[i].sum() == min(end - start, 40)
        assert pooled[i].sum() == min(end - start, 32)
        assert not frames[i, len(wanted):].count_nonzero()
        np.testing.assert_allclose(frames[i, :len(wanted)].numpy(), wanted.astype(np.float32) / 31.75)
    model = StreamingAffect(EncoderConfig(width=32, layers=2))
    projection = torch.nn.Linear(64, 5)
    targets = torch.arange(5), torch.full((5,), 6), torch.eye(8)[:5], torch.eye(5)
    args = Namespace(history_batch=4, augment=0.1, teacher_weight=1, oof_weight=0, listener_weight=1, rav_weight=2)
    loss = archive.loss(model, projection, targets, args)
    assert loss.isfinite()
    loss.backward()
    assert model.layers[0].qkv.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        History(path, torch.arange(4), seed=29, length=40)
    x["history_ranges"][-1, 1] = 0
    np.savez(path, train=np.ones(5, dtype=bool), **x)
    with pytest.raises(ValueError):
        History(path, torch.arange(5), seed=29, length=40)
