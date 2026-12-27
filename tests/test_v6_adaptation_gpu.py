import json
from pathlib import Path

import numpy as np
import pytest
import torch

from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts import v6_adaptation_gpu as gpu

SPEC = json.loads(Path("experiments/encoder_v6/adaptation_plan.json").read_bytes())[
    "train"
]


def examples():
    ticks = np.array([3, 8, 18, 33, 7, 32, 5, 4])
    classes = np.array([6, 6, 6, 8, 6, 8, 6, 8])
    y = np.arange(len(ticks)) % 5
    return {
        "ticks": ticks,
        "frames": np.full((4 * ticks.sum(), 42), -32, dtype=np.int8),
        "classes": classes,
        "train": np.arange(8) < 4,
        "y": y,
        "votes": np.eye(8, dtype=np.float32)[y] * 0.3
        + np.eye(8, dtype=np.float32)[y + 1] * 0.7,
    }


def network():
    return StreamingAffect(EncoderConfig(width=16, layers=3, heads=2, dropout=0.1))


def test_equal_corpus_mass_on_each_split_and_all_classes_compete():
    data = gpu.Examples(examples(), "cpu")
    assert data.weight[:3].sum().item() == pytest.approx(2.0)
    assert data.weight[3].item() == pytest.approx(2.0)
    assert data.weight[4:].sum().item() == 0
    assert data.labels.shape == (8, 2, 8)
    pred = torch.zeros_like(data.labels)
    assert gpu.losses(pred, data.labels, [0.3, 0.7]).numpy() == pytest.approx(
        np.full(8, np.log(8))
    )
    pred[:3, :, -1] += 2
    assert (gpu.losses(pred, data.labels, [0.3, 0.7])[:3] > np.log(8)).all()


@pytest.mark.parametrize("bad", ["ticks", "label", "overlap", "target", "extra", "nan"])
def test_reject_misaligned_training_data(bad):
    x = examples()
    if bad == "ticks":
        x["ticks"][0] += 1
    if bad == "label":
        x["y"][1] = 6
    if bad == "overlap":
        x["train"][3] = False
    if bad == "target":
        x["votes"][1, 2] = -0.01
    if bad == "extra":
        x["ids"] = np.arange(8)
    if bad == "nan":
        x["votes"][1, 2] = np.nan
    with pytest.raises(ValueError):
        gpu.Examples(x, "cpu")


def test_mask_is_contiguous_and_uses_raw_training_center():
    data = gpu.Examples(examples(), "cpu")
    config = SPEC["time_mask"] | {"probability": 1}
    center = torch.linspace(-1, 1, 42)
    ids = np.arange(4)
    x, valid = data.batch(ids)
    assert valid.sum(1).tolist() == [3, 8, 18, 33]
    assert x[0, 0, 0].item() == pytest.approx(-32 / 31.75)
    for seed in range(7):
        masked = gpu.augment(
            x, center, data.ticks[ids], config, np.random.default_rng(seed)
        )
        for i, width in enumerate((0, 1, 2, 3)):
            replaced = torch.nonzero((masked[i] == center).all(-1)).flatten()
            assert len(replaced) == width * 4
            if width:
                assert replaced[0] % 4 == 0
                assert replaced[-1] < valid[i].sum() * 4
                assert torch.equal(
                    replaced, torch.arange(replaced[0], replaced[0] + width * 4)
                )
    assert torch.equal(x, data.batch(ids)[0])


@pytest.mark.parametrize("mode", ["all", "readout"])
def test_gradient_scope_and_learning_rate_order(mode):
    model = network()
    groups = gpu.groups(model, mode, SPEC)
    rates = {id(p): g["lr"] for g in groups for p in g["params"]}
    assert len(rates) == sum(len(g["params"]) for g in groups)
    for key, p in model.named_parameters():
        assert (
            (id(p) in rates)
            == p.requires_grad
            == (key.split(".")[0] in SPEC["groups"][mode])
        )
    assert rates[id(model.listener[1].bias)] == SPEC["head_rate"]
    if mode == "all":
        end = rates[id(model.layers[-1].project.weight)]
        assert end == SPEC["body_rate"]
        assert rates[id(model.layers[0].project.weight)] == pytest.approx(
            end * SPEC["layer_decay"] ** 2
        )
        assert (
            rates[id(model.frame[0].bias)] < rates[id(model.layers[0].project.weight)]
        )


def test_schedule_covers_last_partial_batch():
    factors = [gpu.multiplier(i, 100, SPEC) for i in range(100)]
    assert factors[:8] == pytest.approx(np.arange(1, 9) / 8)
    assert np.all(np.diff(factors[7:]) < 0)
    assert factors[-1] == pytest.approx(SPEC["final_rate_fraction"])


def test_order_and_mask_seeds_match_across_modes():
    examples_ = gpu.Examples(examples(), "cpu")
    initial = network()
    initial_state = {"config": vars(initial.cfg), "weights": initial.state_dict()}
    spec = SPEC | {"epochs": 2, "batch_size": 3}
    results = []

    def capture(actor, listener, votes, corpus):
        assert actor.shape == listener.shape == votes.shape == (4, 8)
        assert set(corpus) == {"cremad", "ravdess"}
        return {"bias": [0.0] * 8, "listener_weight": 0.7, "temperature": 1.0}

    def decreasing(logits, votes, corpus):
        return 10.0 - len(results)

    def combine(a, b, config):
        results.append((a.copy(), b.copy()))
        return 0.3 * a + 0.7 * b

    reports = []
    for mode in ("readout", "all"):
        results.clear()
        snap, report, outputs = gpu.fit(
            initial_state, examples_, spec, mode, 17, (capture, combine, decreasing)
        )
        assert report["selected"] == 2 and report["steps"] == 4
        assert outputs.shape == (3, 4, 2, 8)
        assert torch.equal(initial.frame[0].bias, snap["weights"]["frame.0.bias"]) == (
            mode == "readout"
        )
        assert not torch.equal(
            initial.listener[1].weight, snap["weights"]["listener.1.weight"]
        )
        reports.append((report["permutations"], outputs[0]))
    assert reports[0][0] == reports[1][0]
    np.testing.assert_array_equal(reports[0][1], reports[1][1])
