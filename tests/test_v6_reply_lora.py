from copy import deepcopy

import numpy as np
import pytest
import torch
from test_reply_lora import toy
from test_v6_reply import synthetic_inputs

from scripts import run_v6_reply_lora as runner
from scripts import v6_decoder_scale as scale
from scripts import v6_reply_corpus as data
from scripts import v6_reply_lora_gpu as worker
from scripts import v6_reply_lora_report as report


def test_training_and_inference_restore_frozen_language_model(tmp_path):
    model = toy()
    original = deepcopy(model.state_dict())
    plan = deepcopy(data.PLAN)
    plan["frozen"].update(
        embedding_dimension=32, projector_hidden=16, pad=0, audio_start_pad_end=[14, 15, 16]
    )
    plan["training"].update(
        epochs=2, lr=0.003, batch_pairs=1, micro_pairs=1, wiring={"pairs": 1, "steps": 5}
    )
    plan["widths"] = dict.fromkeys(plan["widths"], 2)
    plan["labels"] = ["n", "e"]
    plan["decoding"].update(max_new_tokens=3, batch=2)
    manifest = synthetic_inputs(tmp_path, plan)
    spec = deepcopy(runner.PLAN)
    spec["train"]["lr"] = 0.003
    spec["studies"]["small"].update(blocks=2, full=1, micro_pairs=1, batch=2)
    settings = worker.configure(plan, scale.PLAN, spec, "small")
    directory = tmp_path / "out"
    directory.mkdir()
    record = worker.experiment(model, settings, manifest, spec, tmp_path, directory, "small")
    assert set(record["arms"]) == set(spec["arms"])
    assert record["wiring"]["gradient_paths"] == 8
    assert record["wiring"]["exact_disable"] is True
    assert all(torch.equal(value, model.state_dict()[k]) for k, value in original.items())
    assert not any(p.grad is not None for p in model.parameters())
    assert not any(layer._forward_hooks for layer in model.modules())
    assert len(list(directory.iterdir())) == 14
    for arm in spec["arms"]:
        info = record["arms"][arm]
        assert info["replay_error"] == 0
        assert len(info["targets"]) == 8
        assert info["parameters"] > info["projection"] > 0
        report.weights(directory / (arm + ".pt"), info)
    for key in spec["arms"] + spec["controls"]:
        with np.load(directory / (key + ".npz"), allow_pickle=False) as values:
            scores = values["logp"]
            assert scores.shape == (2, 2)
            assert np.isfinite(scores).all()
            if key.startswith("plain") or key == "text":
                np.testing.assert_array_equal(scores[0], scores[1])
    with (
        np.load(directory / "paired.npz") as paired,
        np.load(directory / "disabled.npz") as disabled,
    ):
        assert not np.array_equal(paired["logp"], disabled["logp"])
    path = directory / "timing.pt"
    state = torch.load(path, weights_only=True, map_location="cpu")
    state["adapters"]["weights"]["branches.0.b"].zero_()
    torch.save(state, path)
    with pytest.raises(ValueError, match="rank update"):
        report.weights(path, record["arms"]["timing"])


@pytest.mark.parametrize("study", ["small", "large"])
def test_predeclared_runtime_and_untouched_comparison(study, tmp_path, monkeypatch):
    monkeypatch.setattr(runner.late, "FORECAST", tmp_path / "predictions.json")
    monkeypatch.setattr(runner.late, "SCORE", tmp_path / "test.json")
    base = deepcopy(data.PLAN)
    settings = worker.configure(base, scale.PLAN, runner.PLAN, study)
    assert base == data.PLAN
    assert settings["training"]["epochs"] == base["training"]["epochs"]
    assert settings["training"]["batch_pairs"] == base["training"]["batch_pairs"]
    assert worker.gpu.required(study, settings) == {"small", "language"}
    runtime = runner.STUDIES[study]
    command = [
        "colab-pool",
        "run",
        "--account",
        "auto",
        "--gpu",
        "T4",
        "--pip",
        "transformers==" + base["frozen"]["transformers"],
        "--timeout",
        str(runtime["timeout"]),
        "--study",
        study,
    ]
    actual = runner.runtime(command, study)
    assert actual[actual.index("--gpu") + 1] == runtime["device"]
    packages = actual[actual.index("--pip") + 1]
    assert ("bitsandbytes" in packages) == (study == "large")
    command[3] = "mac"
    with pytest.raises(ValueError):
        runner.runtime(command, study)
    for key in ("seed", "weight_decay"):
        changed = deepcopy(runner.PLAN)
        changed["train"][key] += 1
        with pytest.raises(ValueError):
            worker.configure(base, scale.PLAN, changed, study)


def test_unique_payload_and_locked_untuned_control():
    paths = runner.files(scale.base())
    assert paths[runner.TRAINER.name] == runner.TRAINER
    assert paths["inkling_duplex/reply_lora.py"].is_file()
    assert not any("private" in str(path) or "phase6" in str(path) for path in paths.values())
    assert sum(path.stat().st_size for path in paths.values()) < 20_000_000
    assert all(
        key in paths
        for key in ("scale.json", "tokens.json", "inputs.json", "plan.json", "adapters.json")
    )
    for study in runner.STUDIES:
        with pytest.raises(ValueError):
            runner.result(study, "../../bad")
        with pytest.raises(ValueError):
            runner.receipt(study, "../bad")
