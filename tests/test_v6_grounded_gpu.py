from copy import deepcopy

import numpy as np
import pytest
import torch

from scripts import run_v6_reply_lora as original
from scripts import v6_grounded_gpu as runner


def synthetic_case():
    train = {
        "audio": torch.tensor([[1, 14, 15, 16, 3, 0], [1, 14, 15, 15, 16, 3]]),
        "pairs": torch.tensor([[0, 1]]),
        "core_first": torch.tensor([[5, 6, 10, 2, 0], [5, 8, 11, 2, 0]]),
        "core_last": torch.tensor([[6, 10, 5, 2, 0], [8, 11, 5, 2, 0]]),
    }
    from test_v6_reply import samples

    train["small"] = samples()
    val = {k: v.clone() for k, v in train.items() if k in ("audio", "small")}
    val["text"] = torch.tensor([[1, 3], [1, 3]])
    settings = deepcopy(original.scale.corpus.PLAN)
    settings["frozen"].update(
        embedding_dimension=32, projector_hidden=16, pad=0, audio_start_pad_end=[14, 15, 16]
    )
    settings["training"].update(
        epochs=2, lr=0.003, batch_pairs=1, micro_pairs=1, wiring={"pairs": 1, "steps": 5}
    )
    settings["decoding"].update(max_new_tokens=4, batch=2)
    settings["widths"]["small"] = 2
    adapter = deepcopy(original.PLAN)
    adapter["train"]["lr"] = 0.003
    cfg = (
        settings["frozen"]
        | settings["training"]
        | settings["decoding"]
        | {"stops": [2, 0], "width": 2}
    )
    return train, val, cfg, adapter["train"]


def test_synthetic_pair_uses_both_orders_and_removes_other_fields():
    train, val, cfg, _ = synthetic_case()
    runner.validate(train, val, cfg)
    for name, (key, mode) in runner.FITS.items():
        data, control = runner.inputs(train, name)
        assert set(data) == {"pairs", "audio", "target", "small"}
        assert torch.equal(data["target"], train[key])
        assert control == mode
    with pytest.raises(ValueError):
        runner.inputs(train, "original")


@pytest.mark.parametrize(
    "key", ["target", "text", "candidates", "test", "speaker", "reference", "held"]
)
def test_unregistered_read_fails(key):
    train, val, cfg, _ = synthetic_case()
    with pytest.raises(ValueError):
        runner.validate(train | {key: train["audio"]}, val, cfg)
    if key != "text":
        with pytest.raises(ValueError):
            runner.validate(train, val | {key: val["audio"]}, cfg)


@pytest.mark.parametrize(
    "key,index,replacement",
    [
        ("audio", (0, 2), 5),
        ("audio", (0, 3), 12),
        ("audio", (0, 4), 15),
        ("core_last", (1, 1), 0),
        ("core_last", (0, 2), 15),
        ("core_first", (0, 0), 2),
        ("core_first", (1, 2), 2),
        ("core_first", (0, 3), 4),
        ("pairs", (0, 0), 1),
        ("pairs", (0, 0), 2),
    ],
)
def test_bad_context_marker_reply_or_pair_fails(key, index, replacement):
    train, val, cfg, _ = synthetic_case()
    train[key][index] = replacement
    with pytest.raises(ValueError):
        runner.validate(train, val, cfg)


def test_slot_and_pair_corruption():
    train, val, cfg, _ = synthetic_case()
    for key in ("core_first", "core_last"):
        with pytest.raises(ValueError):
            runner.validate(train | {key: train[key][[0, 0]]}, val, cfg)
    with pytest.raises(ValueError):
        runner.validate(train | {"core_last": train["core_first"]}, val, cfg)
    with pytest.raises(ValueError):
        runner.validate(train | {"small": train["small"].flip(0)}, val, cfg)
    val["small"][0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        runner.validate(train, val, cfg)


def test_fixed_two_epoch_training_and_unconstrained_inference(tmp_path):
    from test_reply_lora import toy

    train, val, cfg, options = synthetic_case()
    sample = toy()
    config = deepcopy(sample.config)
    config.num_hidden_layers = 4
    config.layer_types = ["linear_attention"] * 3 + ["full_attention"]
    torch.manual_seed(205)
    model = type(sample)(config).eval().requires_grad_(False)
    original_state = deepcopy(model.state_dict())
    base = tmp_path / "prior.pt"
    out = tmp_path / "result"
    out.mkdir()
    arm, _ = runner.inputs(train, "core_first")
    joint, _ = runner.tuning.prepare(model, arm, "paired", cfg, options)
    torch.save(joint.export(), base)
    metrics = runner.experiment(model, base, out, train, val, cfg, options)
    assert {f.name for f in out.iterdir()} == {k + ".pt" for k in runner.FITS} | {
        k + ".npz" for k in runner.ARMS
    }
    assert sum(v["steps"] for v in metrics["arms"].values()) == 8
    assert sum(v["teacher_sequences"] for v in metrics["arms"].values()) == 32
    assert all(v["epoch"] == 2 for v in metrics["arms"].values())
    assert metrics["wiring"]["exact_disable"]
    assert len({v["init"] for k, v in metrics["arms"].items() if k != "timing"}) == 1
    for key in runner.ARMS:
        with np.load(out / (key + ".npz"), allow_pickle=False) as data:
            assert set(data) == {"generated", "lengths"}
            assert data["generated"].shape == (2, 4)
            assert data["lengths"].shape == (2,)
            if key.endswith("_text"):
                assert np.array_equal(data["generated"][0], data["generated"][1])
    assert all(torch.equal(t, model.state_dict()[k]) for k, t in original_state.items())
    assert all(t.grad is None for t in model.parameters())
    with pytest.raises(FileExistsError):
        runner.experiment(model, base, out, train, val, cfg, options)


def synthetic_packets(path):
    train, val, *_ = synthetic_case()
    for name, packet in [("train", train), ("val", val)]:
        np.savez(path / (name + ".npz"), **{key: t.numpy() for key, t in packet.items()})
    return train, val


def test_numeric_packets_are_bound_to_the_uploaded_bytes(tmp_path):
    train, val = synthetic_packets(tmp_path)
    for part, packet in [("train", train), ("val", val)]:
        path = tmp_path / (part + ".npz")
        expected = runner.tuning.gpu.qa.digest(path)
        got = runner.numeric_packet(path, expected, part)
        assert set(got) == set(packet)
        assert all(torch.equal(v, got[k]) for k, v in packet.items())
        with pytest.raises(ValueError):
            runner.numeric_packet(path, "0" * 64, part)
        with pytest.raises(ValueError):
            runner.numeric_packet(path, expected, "test")


@pytest.mark.parametrize("mutation", ["float_tokens", "answer", "duplicate", "wide"])
def test_rejects_bad_host_payloads(tmp_path, mutation):
    import zipfile

    _, val = synthetic_packets(tmp_path)
    path = tmp_path / "val.npz"
    if mutation == "duplicate":
        with zipfile.ZipFile(path, "a") as archive, pytest.warns(UserWarning):
            archive.writestr("text.npy", archive.read("text.npy"))
    else:
        if mutation == "float_tokens":
            val["text"] = val["text"].float()
        elif mutation == "answer":
            val["target"] = val["text"]
        elif mutation == "wide":
            val["small"] = val["small"].to(torch.float64)
        np.savez(path, **{key: t.numpy() for key, t in val.items()})
    with pytest.raises(ValueError):
        runner.numeric_packet(path, runner.tuning.gpu.qa.digest(path), "val")


def remote_trial(tmp_path):
    import json

    cfg = {
        "epochs": 2,
        "width": 320,
        "seed": 25104,
        "max_new_tokens": 40,
        "stops": [248046, 248044],
    }
    digest = runner.tuning.gpu.qa.digest
    for name in runner.SOURCES | runner.PAYLOAD:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(name.encode())
    trial = {
        "original": digest(tmp_path / "original.pt"),
        "model": {"config.json": "a" * 64},
        "cfg": cfg,
        "options": {"seed": 25104},
        "targets": "c" * 64,
        "arms": runner.ARMS,
        "fits": runner.FITS,
    }
    (tmp_path / "trial.json").write_text(json.dumps(trial))
    files = {k: digest(tmp_path / k) for k in runner.SOURCES | runner.PAYLOAD}
    return {
        "files": files,
        "trainer": files["v6_grounded_gpu.py"],
        "targets": trial["targets"],
        "study": runner.STUDY,
    }


@pytest.mark.parametrize("change", ["none", "file", "extra", "stamp", "sequence", "epoch"])
def test_guard_before_model_load(tmp_path, change):
    import json

    signature = remote_trial(tmp_path)
    digest = runner.tuning.gpu.qa.digest
    if change == "extra":
        signature["files"]["test_audio.npz"] = "d" * 64
    if change == "file":
        (tmp_path / "val.npz").write_text("changed")
    if change == "stamp":
        signature["targets"] = "c" * 63
    if change in ("epoch", "sequence"):
        path = tmp_path / "trial.json"
        d = json.loads(path.read_bytes())
        if change == "epoch":
            d["cfg"]["epochs"] = 4
        else:
            d["arms"].reverse()
        path.write_text(json.dumps(d))
        signature["files"]["trial.json"] = digest(path)
    path = tmp_path / "source.json"
    path.write_text(json.dumps(signature))
    if change == "none":
        receipt, settings = runner.configuration(tmp_path, runner.STUDY, digest(path))
        assert settings["targets"] == receipt["targets"]
        assert len(runner.OUTPUTS) == 13
    else:
        with pytest.raises(ValueError):
            runner.configuration(tmp_path, runner.STUDY, digest(path))
