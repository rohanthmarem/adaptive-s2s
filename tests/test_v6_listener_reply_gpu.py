from copy import deepcopy

import numpy as np
import pytest
import torch
from test_reply_lora import toy
from test_v6_reply import synthetic_inputs

from scripts import run_v6_reply_lora as runner
from scripts import v6_listener_reply_data as data
from scripts import v6_listener_reply_gpu as worker
from scripts import v6_reply_lora_report as report


def sample(root):
    config = deepcopy(toy().config)
    config.num_hidden_layers = 4
    config.layer_types = ["linear_attention"] * 3 + ["full_attention"]
    torch.manual_seed(205)
    model = type(toy())(config).eval().requires_grad_(False)
    base = deepcopy(runner.scale.corpus.PLAN)
    base["frozen"].update(
        embedding_dimension=32, projector_hidden=16, pad=0, audio_start_pad_end=[14, 15, 16]
    )
    base["training"].update(
        epochs=2, lr=0.003, batch_pairs=1, micro_pairs=1, wiring={"pairs": 1, "steps": 5}
    )
    base["widths"] = dict.fromkeys(base["widths"], 2)
    base["labels"] = ["a", "b"]
    base["decoding"].update(max_new_tokens=3, batch=2)
    stamp = synthetic_inputs(root, base)
    adapter = deepcopy(runner.PLAN)
    adapter["train"]["lr"] = 0.003
    adapter["studies"]["small"].update(blocks=4, full=1, micro_pairs=1, batch=2)
    settings = worker.tuning.configure(base, runner.scale.PLAN, adapter, "small")
    plan = data.design()
    slots = {"parts": {}}
    for split, source in stamp["inputs"].items():
        with np.load(root / source["data"]["small"]["file"]) as features:
            values = features["small"]
        files = {}
        for arm, width in data.WIDTHS.items():
            x = np.concatenate(
                [np.tile(values[:, :, :2], (1, 1, width // 2)), values[:, :, -4:]], axis=2
            )
            x[:, :, 0] *= 2
            x[:, :, :-4] -= x[:, :, :-4].mean(axis=2, keepdims=True)
            path = root / f"{split}_{arm}.npz"
            np.savez(path, small=x)
            files[arm] = {
                "file": path.name,
                "shape": {"small": list(x.shape)},
                "sha": data.digest(path),
            }
        slots["parts"][split] = files
    return model, (plan, adapter, settings, stamp, slots)


def test_protocol_denies_extra_arms_or_different_widths():
    plan = data.design()
    assert worker.assignment("timing") == ("compact", "timing")
    assert worker.assignment("random") == ("compact", "shuffled")
    for arm in data.WIDTHS:
        assert worker.assignment(arm) == (arm, "paired")
    assert len(set(worker.output_names(plan))) == 14
    for invalid in ("shuffled", "paired", "small", "test", "../compact"):
        with pytest.raises(ValueError):
            worker.assignment(invalid)
    for change in (
        {"training": plan["training"][::-1]},
        {"primary": "raw"},
        {"acoustic": dict(plan["acoustic"], widths=data.WIDTHS | {"timing": 320, "random": 8})},
    ):
        with pytest.raises(ValueError):
            worker.output_names(plan | change)


def test_timing_and_randomization_change_only_their_intended_features(tmp_path):
    _, packed = sample(tmp_path)
    a = worker.load(tmp_path, packed, "train", "compact")
    b = worker.load(tmp_path, packed, "train", "random")
    c = worker.load(tmp_path, packed, "train", "timing")
    assert all(torch.equal(a[k], b[k]) and torch.equal(a[k], c[k]) for k in a)
    same = worker.tuning.gpu.examples(a, torch.tensor([0]), "paired", torch.tensor([True]))
    swap = worker.tuning.gpu.examples(b, torch.tensor([0]), "shuffled", torch.tensor([True]))
    timed = worker.tuning.gpu.examples(c, torch.tensor([0]), "timing", torch.tensor([True]))
    assert torch.equal(same[0], swap[0]) and torch.equal(same[2], swap[2])
    assert torch.equal(same[1][[1, 0, 3, 2]], swap[1])
    assert torch.equal(same[1], timed[1])
    assert torch.equal(same[2][:, :, -4:], timed[2][:, :, -4:])
    assert same[2][:, :, :-4].any() and not timed[2][:, :, :-4].any()
    assert packed[2]["widths"]["small"] == 2


@pytest.mark.parametrize("field", ["language", "compact"])
def test_even_rehashed_extra_supervision_is_rejected(tmp_path, field):
    _, packed = sample(tmp_path)
    entry = (
        packed[3]["inputs"]["test"]["data"][field]
        if field == "language"
        else packed[4]["parts"]["test"][field]
    )
    path = tmp_path / entry["file"]
    with np.load(path) as items:
        x = dict(items)
    x["target"] = np.array([1, 2])
    np.savez(path, **x)
    entry["sha"] = data.digest(path)
    entry["shape"]["target"] = [2]
    with pytest.raises(ValueError):
        worker.load(tmp_path, packed, "test", "compact")


def test_slots_cannot_be_substituted_across_branches_or_partitions(tmp_path):
    _, packed = sample(tmp_path)
    entry = packed[4]["parts"]["val"]
    entry["raw"] = entry["compact"]
    with pytest.raises(ValueError):
        worker.load(tmp_path, packed, "val", "raw")
    entry["compact"] = packed[4]["parts"]["train"]["compact"]
    with pytest.raises(ValueError):
        worker.load(tmp_path, packed, "val", "random")


def test_fixed_backbone_full_trial_before_prediction(tmp_path, monkeypatch):
    model, packed = sample(tmp_path)
    weights = deepcopy(model.state_dict())
    out = tmp_path / "output"
    out.mkdir()
    access = worker.load

    def audited(root, spec, part, name):
        if part == "test":
            assert {p.stem for p in out.glob("*.pt")} == set(worker.FAMILIES)
        return access(root, spec, part, name)

    monkeypatch.setattr(worker, "load", audited)
    result = worker.experiment(model, packed, tmp_path, out)
    assert result["wiring"]["exact_disable"]
    assert set(result["arms"]) == set(worker.FAMILIES)
    assert all(torch.equal(w, weights[k]) for k, w in model.state_dict().items())
    assert not any(m._forward_hooks for m in model.modules())
    assert all(p.grad is None for p in model.parameters())
    assert len(list(out.iterdir())) == 26
    for key in worker.FAMILIES:
        report.weights(out / (key + ".pt"), result["arms"][key])
        assert result["arms"][key]["replay_error"] <= 0.005
    for key in worker.output_names(packed[0]):
        with np.load(out / (key + ".npz"), allow_pickle=False) as pred:
            assert pred["logp"].shape == (2, 2) and np.isfinite(pred["logp"]).all()
            if key.startswith("text_"):
                np.testing.assert_array_equal(pred["logp"][0], pred["logp"][1])
    with np.load(out / "compact.npz") as a, np.load(out / "anchor.npz") as b:
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
