import hashlib
import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts.v6_nv_gpu import Clips, fit, restore, training_data


def small(phase, d):
    rng = np.random.default_rng(45)
    ticks = rng.integers(2, 8, size=13)
    size = ticks.sum() * 4
    groups = np.repeat([1, 2], [6, 7]) + (10 if phase == "dev" else 0)
    values = rng.random((len(ticks), 3), dtype=np.float32)
    arrays = {"ticks": ticks, "seen": groups % 2 == 1, "values": values,
                  "x": rng.normal(0, 1, (size, 42)).astype(np.float16), "groups": groups}
    path = d / f"{phase}_000.npz"
    np.savez(path, **arrays)
    return {"phase": phase, "shards": [{"name": path.name, "sha": hashlib.sha256(path.read_bytes()).hexdigest(),
                                        "clips": 13, "ticks": int(ticks.sum())}]}


def test_clips_check_uploads_and_zero_all_padding(tmp_path):
    index = small("dev", tmp_path)
    data = Clips(index, tmp_path, "cpu")
    ids = np.array([data.ticks.argmin(), data.ticks.argmax()])
    x, valid, y, groups = data.batch(ids)
    assert torch.equal(valid.sum(1), torch.from_numpy(data.ticks[ids]))
    assert not x[0, data.ticks.min() * 4:].count_nonzero()
    assert y.shape == (2, 3)
    assert (groups > 10).all()
    with pytest.raises(ValueError, match="recording"):
        training_data({"train": {**index, "phase": "train"}, "dev": index}, tmp_path, "cpu")
    with pytest.raises(ValueError, match="split"):
        training_data({"train": index, "hold": index}, tmp_path, "cpu")
    index["shards"][0]["sha"] = "bad"
    with pytest.raises(ValueError, match="checksum"):
        Clips(index, tmp_path, "cpu")


def test_tiny_training_reloads_exact_predictions_and_tamper_fails(tmp_path):
    from scripts.v6_nv_index import DESIGN

    cfg = json.loads(DESIGN.with_name("nv_growth.json").read_text())
    cfg["train"].update(epochs=2, batch=6)
    cfg["evaluation"]["min_examples"] = 4
    cfg["arms"]["sample"] = {"encoder": "tiny", "insert_after": [1, 2], "train_last": 0}
    encoder = StreamingAffect(EncoderConfig(layers=2, width=16, heads=2))
    checkpoint = tmp_path / "tiny.pt"
    torch.save({"weights": encoder.state_dict(), "config": asdict(encoder.cfg)}, checkpoint)
    cfg["initial"]["tiny"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    groups = {p: small(p, tmp_path) for p in ("train", "dev")}
    training, dev = training_data(groups, tmp_path, "cpu")
    summary = fit("sample", cfg, training, dev, tmp_path, tmp_path)
    assert len(summary["curve"]) == 2 and summary["layers"] == 4
    snap = torch.load(tmp_path / "sample.pt", weights_only=True)
    assert not any(k.startswith("body.layers.0.") for k in snap["delta"])
    loaded = restore(snap, cfg, tmp_path, "cpu")
    with torch.inference_mode():
        x, mask, _, _ = dev.batch(np.arange(13))
        result = loaded(x, mask) * snap["scale"] + snap["center"]
    with np.load(tmp_path / "sample_dev.npz") as dump:
        np.testing.assert_allclose(dump["pred"], result.numpy(), atol=1e-5)
    del snap["delta"]["regressor.bias"]
    with pytest.raises(ValueError, match="Incomplete"):
        restore(snap, cfg, tmp_path, "cpu")
    checkpoint.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="parent"):
        restore(snap, cfg, tmp_path, "cpu")


@pytest.mark.parametrize("arm", ["v5", "acoustic_frames"])
def test_references_only_fit_the_pool_and_output(arm, tmp_path):
    from adaptive_s2s.causal_prosody import CausalProsodyStudent
    from scripts.v6_nv_index import DESIGN

    cfg = json.loads(DESIGN.with_name("nv_growth.json").read_text())
    cfg["train"].update(epochs=1, batch=6)
    cfg["evaluation"]["min_examples"] = 4
    if arm == "v5":
        student = CausalProsodyStudent()
        path = tmp_path / "v5.pt"
        torch.save({"weights": student.state_dict()}, path)
        cfg["initial"][arm] = hashlib.sha256(path.read_bytes()).hexdigest()
    train, dev = training_data({p: small(p, tmp_path) for p in ("train", "dev")}, tmp_path, "cpu")
    with pytest.raises(ValueError, match="replace"):
        fit(arm, cfg, train, dev, tmp_path, tmp_path)
    out = tmp_path / "results"
    out.mkdir()
    summary = fit(arm, cfg, train, dev, tmp_path, out)
    assert summary["layers"] == 0
    snap = torch.load(out / (arm + ".pt"), weights_only=True)
    assert {k.split(".")[0] for k in snap["delta"]} == {"pool", "regressor"}
    model = restore(snap, cfg, tmp_path, "cpu")
    model.train()
    if arm == "v5":
        assert not model.backbone.training
    model.eval()
    with torch.inference_mode():
        x, valid, _, _ = dev.batch(np.arange(13))
        original = model(x, valid)
        x[~valid.repeat_interleave(4, dim=1)] += 50
        torch.testing.assert_close(original, model(x, valid))
        result = original * snap["scale"] + snap["center"]
    with np.load(out / f"{arm}_dev.npz") as saved:
        np.testing.assert_allclose(saved["pred"], result.numpy(), atol=1e-5)
