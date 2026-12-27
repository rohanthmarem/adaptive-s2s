import json
from pathlib import Path

import numpy as np
import pytest
import torch

from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts import v6_paths_gpu as gpu
from scripts.v6_nv_gpu import Clips, checkpoint
from scripts.v6_nv_model import PodcastModel


@pytest.fixture
def fake(tmp_path):
    torch.manual_seed(2)
    cfg = json.loads(Path("experiments/encoder_v6/nv_paths.json").read_text())
    cfg["train"].update({"epochs": 2, "batch": 4})
    net = StreamingAffect(EncoderConfig(layers=4, width=16))
    backbone = tmp_path / "test.pt"
    torch.save({"weights": net.state_dict(), "config": vars(net.cfg)}, backbone)
    parent = PodcastModel(net, train_last=2)
    spec = {
        "arms": {"partial12": {"train_last": 2, "insert_after": [], "encoder": "test"}},
        "initial": {"test": gpu.sha(backbone)},
    }
    (tmp_path / "nv_growth.json").write_text(json.dumps(spec))
    path = tmp_path / "partial12.pt"
    torch.save(
        checkpoint("partial12", spec, parent, torch.zeros(3), torch.ones(3), 2), path
    )
    cfg["parent_ref"]["sha"] = gpu.sha(path)
    rows = tmp_path / "tiny.npz"
    rng = np.random.default_rng(1)
    n = 32
    np.savez(
        rows,
        x=rng.normal(size=(n * 16, 42)).astype("f"),
        ticks=np.full(n, 4),
        values=rng.normal(size=(n, 3)).astype("f"),
        groups=np.arange(n) // 8,
        seen=np.zeros(n, bool),
    )
    clips = Clips(
        {
            "shards": [
                {"name": rows.name, "sha": gpu.sha(rows), "ticks": n * 4, "clips": n}
            ]
        },
        tmp_path,
        "cpu",
    )
    return tmp_path, cfg, clips


@pytest.mark.parametrize("path", ["serial", "fork", "joint"])
def test_small_cpu_fit_replays_the_selected_checkpoint_and_refuses_missing_weights(
    fake, path
):
    folder, cfg, data = fake
    parent, location, scale = gpu.origin(folder, cfg)
    report = gpu.fit(parent, path, cfg, data, data, location, scale, folder)
    snap = torch.load(folder / (path + ".pt"), map_location="cpu", weights_only=True)
    replayed = gpu.rebuild(parent, snap, cfg)
    values = gpu.estimate(replayed, data, location, scale, 4)
    with np.load(folder / (path + "_dev.npz")) as f:
        np.testing.assert_allclose(values, f["pred"], rtol=1.0e-6, atol=1.0e-6)
    assert (
        report["epoch"]
        == snap["epoch"]
        == int(np.argmax([c["dev"]["score"] for c in report["curve"]])) + 1
    )
    assert report["updates"] == 16
    snap["delta"].popitem()
    with pytest.raises(ValueError):
        gpu.rebuild(parent, snap, cfg)


def test_augmentation_uses_only_valid_ticks_and_keeps_a_real_tick(fake):
    _, cfg, _ = fake
    ticks = torch.arange(4)[None, :] < torch.arange(1, 5)[:, None]
    settings = cfg["train"] | {"mask_probability": 1.0}
    gen = torch.Generator().manual_seed(0)
    x = ticks.repeat_interleave(4, dim=1).unsqueeze(2).expand(4, 16, 42).float()
    y = gpu.mask_interval(x, ticks, torch.full((42,), 3.0), settings, gen)
    marks = y.reshape(4, 4, 4, 42).eq(3.0)
    assert torch.all(marks.all((2, 3)) == marks.any((2, 3)))
    assert torch.all(~marks[~ticks])
    assert torch.all(marks.any((2, 3)).sum(1) < ticks.sum(1))


def test_refuse_changed_source(fake):
    folder, cfg, _ = fake
    cfg["parent_ref"]["sha"] = "a" * 64
    with pytest.raises(ValueError):
        gpu.origin(folder, cfg)


def test_blind_transfer_replays_all_fitted_topologies_without_labels(fake):
    from scripts import run_v6_attribute_transfer as transfer
    from scripts import v6_attribute_gpu as worker

    root, cfg, data = fake
    parent, center, scale = gpu.origin(root, cfg)
    (root / "nv_paths.json").write_text(json.dumps(cfg))
    for name in cfg["paths"]:
        gpu.fit(parent, name, cfg, data, data, center, scale, root)
        (root / (name + ".pt")).rename(root / ("fit_" + name + ".pt"))
    item = {"clips": 32, "ticks": 128, "sha": gpu.sha(root / "tiny.npz")}
    part = transfer.strip(root / "tiny.npz", item, root / "blind.npz")
    arms = ["partial12", *cfg["paths"]]
    plan = {
        "job": "a" * 32,
        "batch": 4,
        "files": {f.name: gpu.sha(f) for f in root.glob("*.pt")},
        "splits": {
            "slue": {"arms": arms, "shards": [part]},
            "nv": {"arms": ["partial12"], "shards": [part]},
        },
    }
    (root / "request.json").write_text(json.dumps(plan))
    worker.run(root, root, plan["job"], "cpu")
    assert set(transfer.check(root, plan)) == {"slue.npz", "nv.npz"}
    result = json.loads((root / "complete.json").read_bytes())
    assert result["center"] == center.tolist() and result["scale"] == scale.tolist()
    with np.load(root / "slue.npz") as values:
        for name in cfg["paths"]:
            with np.load(root / (name + "_dev.npz")) as ref:
                np.testing.assert_allclose(values[name], ref["pred"], atol=1e-5)
