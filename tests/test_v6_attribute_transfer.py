import json

import numpy as np
import pytest

from scripts import run_v6_attribute_transfer as transfer
from scripts.v6_cache import digest


def sample(path):
    x = np.arange(16 * 42, dtype=np.float16).reshape(16, 42)
    ticks = np.array([3, 1])
    np.savez(
        path,
        ticks=ticks,
        x=x,
        private=np.arange(200),
        flac=np.arange(300),
        groups=["i", "j"],
        label=[0, 1],
    )
    return {"sha": digest(path), "clips": 2, "ticks": 4}


def test_only_acoustic_frames_and_lengths_leave_the_machine(tmp_path):
    raw = tmp_path / "dataset.npz"
    item = sample(raw)
    a = tmp_path / "clip.npz"
    desc = transfer.strip(raw, item, a)
    assert desc == {"sha": digest(a), "name": a.name, "clips": 2, "ticks": 4}
    with np.load(a) as z, np.load(raw) as ref:
        assert set(z.files) == {"x", "ticks"}
        for key in z.files:
            np.testing.assert_array_equal(z[key], ref[key])
    with pytest.raises(ValueError):
        transfer.strip(raw, item | {"clips": 3}, a)
    with pytest.raises(ValueError):
        transfer.strip(raw, item | {"sha": "000"}, a)


def test_missing_changed_or_surplus_predictions_are_invalid(tmp_path):
    plan = {
        "job": "a" * 32,
        "splits": {"test": {"arms": ["tiny"], "shards": [{"clips": 2}]}},
    }
    request = tmp_path / "request.json"
    request.write_text(json.dumps(plan))
    path = tmp_path / "test.npz"
    np.savez(path, tiny=np.zeros((2, 3)))
    receipt = {
        "request": digest(request),
        "job": plan["job"],
        "outputs": {path.name: digest(path)},
    }
    seal = tmp_path / "complete.json"
    seal.write_text(json.dumps(receipt))
    assert transfer.check(tmp_path, plan) == receipt["outputs"]
    np.savez(path, tiny=np.zeros((1, 3)))
    with pytest.raises(ValueError):
        transfer.check(tmp_path, plan)
    for table in [
        {"tiny": np.zeros((1, 3))},
        {"tiny": np.full((2, 3), np.nan)},
        {"other": np.zeros((2, 3))},
    ]:
        np.savez(path, **table)
        receipt["outputs"][path.name] = digest(path)
        seal.write_text(json.dumps(receipt))
        with pytest.raises(ValueError):
            transfer.check(tmp_path, plan)


def test_worker_preserves_clip_order_for_ragged_batches_and_rejects_extra_fields(
    tmp_path,
):
    import torch

    from scripts import v6_attribute_gpu as worker

    path = tmp_path / "raw.npz"
    item = sample(path)
    stripped = tmp_path / "blind.npz"
    desc = transfer.strip(path, item, stripped)

    def model(x, mask):
        v = x.reshape(len(x), -1, 4, 42)[:, :, :, 0].mean(-1)
        return torch.stack(
            [v[:, 0], (v * mask).sum(-1) / mask.sum(-1), mask.sum(-1)], dim=1
        )

    one = worker.predict(model, stripped, desc, 1, "cpu")
    both = worker.predict(model, stripped, desc, 2, "cpu")
    np.testing.assert_array_equal(one, both)
    np.testing.assert_array_equal(both, [[63, 231, 3], [567, 567, 1]])
    with pytest.raises(ValueError):
        worker.predict(model, path, item | {"name": path.name}, 2, "cpu")


def test_shard_reassembly_is_ordered_and_verified(tmp_path):
    from scripts import v6_attribute_gpu as worker

    path = tmp_path / "larger.pt"
    first = tmp_path / "larger.pt.part000"
    second = tmp_path / "larger.pt.part001"
    first.write_bytes(b"right")
    second.write_bytes(b" order")
    etalon = tmp_path / "original"
    etalon.write_bytes(b"right order")
    worker.materialize(path, digest(etalon))
    assert path.read_bytes() == etalon.read_bytes()
    with pytest.raises(ValueError):
        worker.materialize(path, "0" * 64)
