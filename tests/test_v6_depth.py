import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_depth

    return v6_depth


def test_same_parent_reproduces_last_state_and_identical_training_budget(study):
    import copy

    import torch

    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

    torch.set_num_threads(1)
    initial = StreamingAffect(EncoderConfig(width=16, layers=4, dropout=0.0)).eval()
    samples = torch.randn(2, 16, 42)
    wanted = initial.encode(samples)[0]
    counts = []
    for recipe in [{"train_last": 2, "insert_after": []}, {"train_last": 0, "insert_after": [2, 4]}]:
        model = copy.deepcopy(initial)
        state = torch.random.get_rng_state()
        stamp = study.configure(model, recipe, samples)
        assert torch.equal(state, torch.random.get_rng_state())
        assert stamp["initial_error"] < 1e-6
        assert stamp["layers"] == 4 + len(recipe["insert_after"])
        counts.append(stamp["trainable"])
        result = model.encode(samples)[0]
        torch.testing.assert_close(result, wanted)
        result.norm(dim=-1).sum().backward()
        assert all(not p.requires_grad for p in model.frame.parameters())
        for i, layer in enumerate(model.layers):
            assert layer.training == (i in stamp["optimized"])
            assert all(p.requires_grad == layer.training for p in layer.parameters())
        assert all(p.requires_grad for p in model.pool.parameters())
    assert counts[0] == counts[1]


def test_reload_reduced_and_grown_ssl_controls_with_new_depth(study, monkeypatch, tmp_path):
    import torch
    import train_v6

    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
    from scripts.run_v6_colab import verify_download

    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    rng = np.random.default_rng(41)
    shard = tmp_path / "sample.npz"
    np.savez(shard, x=rng.integers(-70, 70, (8, 8, 4, 42), dtype=np.int8),
             speech=rng.standard_normal((8, 8, 96)), mid=rng.standard_normal((8, 8, 96)),
             final=rng.standard_normal((8, 768)))
    index = tmp_path / "ssl.json"
    index.write_text(json.dumps({"seconds": {"ami": 8 * 5.12},
                                 "shards": [{"path": shard.name, "sha256": train_v6.digest(shard)}]}))
    parent = tmp_path / "parent.pt"
    cfg = EncoderConfig(width=16, layers=4, dropout=.16)
    torch.save({"config": asdict(cfg), "weights": StreamingAffect(cfg).state_dict(),
                "pretraining": {"index_sha": train_v6.digest(index)}}, parent)
    design = tmp_path / "study.json"
    spec = json.loads(Path("experiments/encoder_v6/depth_ssl_protocol.json").read_bytes())
    spec.update(parent_sha=train_v6.digest(parent), index_sha=train_v6.digest(index))
    spec["training"].update(width=16, layers=4, codes=4, batch=2, pretrain_epochs=2)
    spec["variants"]["grow12"]["train_last"] = 2
    spec["variants"]["grow18"]["insert_after"] = [2, 4]
    design.write_text(json.dumps(spec))
    checkpoints = []
    for name, depth in (("grow12", 4), ("grow18", 6)):
        out = tmp_path / name
        argv = ["depth", "--pretrain-only", "--smoke", "--job", name, "--name", name,
                "--index", str(index), "--init", str(parent), "--out", str(out)]
        for key, val in spec["training"].items():
            argv.extend(["--" + key.replace("_", "-"), str(val[0] if isinstance(val, list) else val)])
        monkeypatch.setattr(sys, "argv", argv)
        args = train_v6.parse(pretraining=True)
        study.run(args, design)
        rng_state = torch.random.get_rng_state()
        verify_download(out, name)
        ckpt = torch.load(out / "pretrained.pt", weights_only=True)
        report = json.loads((out / "depth.json").read_bytes())
        model = StreamingAffect(EncoderConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["weights"])
        assert report["layers"] == ckpt["pretraining"]["config"]["layers"] == depth
        assert np.isfinite(ckpt["pretraining"]["loss"]).all()
        checkpoints.append((report, rng_state))
    assert checkpoints[0][0]["trainable"] == checkpoints[1][0]["trainable"]
    assert torch.equal(checkpoints[0][1], checkpoints[1][1])
    args.lag = 0
    with pytest.raises(ValueError, match="recipe"):
        study.run(args, design)


def test_launch_depth_prohibits_data_mix_and_pins_both_sources(tmp_path, capsys):
    import argparse

    from scripts.run_v6_colab import launch

    options = argparse.Namespace(run="grow12", ssl=tmp_path, init=tmp_path / "init.pt", training=["--pretrain-only"],
                                 growth=True, continuation=True, out=tmp_path, preview=True, spans=None, gpu="T4")
    with pytest.raises(ValueError, match="one"):
        launch(options, tmp_path)
    options.continuation = False
    (tmp_path / "ssl.json").write_text('{"shards":[]}')
    launch(options, tmp_path)
    preview = capsys.readouterr().out
    for name in ["v6_depth.py", "depth_ssl_protocol.json", "v6_nv_model.py", "pretrain_v6.py"]:
        assert f"/content/{name}" in preview
    assert "distill_protocol" not in preview and "development.npz" not in preview
