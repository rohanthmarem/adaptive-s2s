from copy import deepcopy
from itertools import combinations

import numpy as np
import pytest
import torch
from test_reply_lora import toy

from scripts import v6_native_code_data as data
from scripts import v6_native_code_gpu as gpu


def prompt(word=6):
    return [word, 248070] + [248076] * 8 + [248071, 11, 9]


def fixture(split="train"):
    answers = torch.tensor([[5, 7, 3, 0], [5, 7, 4, 3], [5, 2, 3, 0], [5, 6, 3, 0], [5, 8, 3, 0]])
    if split == "test":
        return {
            "audio": torch.tensor([prompt(8), prompt(10)]),
            "text": torch.tensor([[8, 11, 9], [10, 11, 9]]),
            "candidates": torch.stack((answers, answers.roll(2, 0))),
        }
    return {
        "audio": torch.tensor([prompt()] * 5),
        "codes": torch.arange(5),
        "target": answers,
        "pairs": torch.tensor(list(combinations(range(5), 2))),
    }


def specification():
    config = deepcopy(data.PLAN)
    config["backbone"].update(pad=0, embedding_dimension=32)
    config["training"].update(
        epochs=2,
        lr=0.025,
        examples={"train": [5, 10], "val": [5, 10]},
        parameters=1280,
        batch_pairs=4,
        micro_pairs=2,
        wiring={"pairs": 4, "steps": 4},
    )
    config["decoding"].update(max_new_tokens=3, batch=4)
    config["test_bank"]["rows"] = 2
    config["cohort"]["val"]["scripts"] = 1
    return config


def tiny(root):
    model = toy()
    model.set_input_embeddings(torch.nn.Embedding(248100, 32))
    model.eval().requires_grad_(False)
    conf = specification()
    stamp = {"files": {}, "stops": [3, 0]}
    for part in ("train", "val", "test"):
        name = f"{part}_code.npz"
        values = {
            k: v.numpy().astype(np.int64 if k in ("codes", "pairs") else np.int32)
            for k, v in fixture(part).items()
        }
        np.savez(root / name, **values)
        stamp["files"][part] = {
            "file": name,
            "sha": gpu.qa.digest(root / name),
            "shapes": {k: list(v.shape) for k, v in values.items()},
        }
    return model, conf, stamp


def test_ordered_pairs_preserve_positions_and_cross_only_the_cue():
    batch = fixture()
    original = {k: v.clone() for k, v in batch.items()}
    indices = torch.tensor([0, 6])
    assert batch["pairs"][indices].tolist() == [[0, 1], [1, 4]]
    prompts, answers, codes = gpu.examples(batch, indices, torch.tensor([True, False]))
    assert torch.equal(prompts, batch["audio"][[0, 0, 1, 1, 1, 1, 4, 4]])
    assert torch.equal(answers, batch["target"][[0, 1, 1, 0, 1, 4, 4, 1]])
    assert codes.tolist() == [1, 1, 0, 0, 1, 1, 4, 4]
    assert all(torch.equal(batch[k], v) for k, v in original.items())
    for flags in [torch.tensor([True]), torch.zeros(2), torch.zeros((2, 1), dtype=torch.bool)]:
        with pytest.raises(ValueError):
            gpu.examples(batch, indices, flags)


def test_both_axes_have_identical_diagonal_and_different_off_diagonal():
    logits = torch.tensor([-1.0, -2.0, -3.0, -4.0, -2.0, -7.0, -4.0, -8.0], requires_grad=True)
    cfg = {"beta": 4.0, "nll_weight": 0.25}
    first = gpu.base.losses(logits, 4.0, 0.25)
    second = gpu.base.losses(logits[[0, 3, 2, 1, 4, 7, 6, 5]], 4.0, 0.25)
    assert not torch.allclose(first, second)
    assert torch.equal(gpu.objective(logits, cfg, "original"), first)
    for arm in ["direct", "reverse", "uniform"]:
        torch.testing.assert_close(gpu.objective(logits, cfg, arm), (first + second) / 2)
    gpu.objective(logits, cfg, "direct").mean().backward()
    assert (logits.grad[::2] < 0).all() and (logits.grad[1::2] > 0).all()
    with pytest.raises(ValueError):
        gpu.objective(logits, cfg, "text")


def test_first_difference_mass_includes_shorter_stop_and_crossed_orientation():
    _, targets, _ = gpu.examples(fixture(), torch.tensor([0]), torch.tensor([False]))
    cfg = {"pad": 0, "stops": [3, 0]}
    ordinary = torch.tensor([[1 / 3, 1 / 3, 1 / 3, 0.0], [0.25] * 4])
    fork = ordinary / 2
    fork[:, 2] += 0.5
    for arm in ("direct", "reverse", "uniform", "original"):
        weights = gpu.importance(targets, cfg, arm)
        expected = fork if arm in ("direct", "reverse") else ordinary
        torch.testing.assert_close(weights, expected[[0, 1, 1, 0]])
    for bad in (targets[[0, 0, 0, 0]], targets.roll(1, 0), targets[:2], targets[:, :2]):
        with pytest.raises(ValueError):
            gpu.importance(bad, cfg, "direct")


def test_dev_traces_use_only_one_neutral_anchor_per_emotion():
    original = fixture()
    pairs = gpu.dev_indices(original)
    assert original["pairs"][pairs].tolist() == [[0, 1], [0, 2], [0, 3], [0, 4]]
    reordered = original | {"pairs": original["pairs"].flip(0)}
    assert torch.equal(
        reordered["pairs"][gpu.dev_indices(reordered)], original["pairs"][:4].flip(0)
    )
    with pytest.raises(ValueError):
        gpu.dev_indices(original | {"pairs": original["pairs"][4:]})


def test_held_bank_has_crosses_but_no_labels_or_clip_weights():
    held = fixture("test")
    grid = gpu.cross(held)
    assert set(grid) == {"text", "audio", "candidates", "codes", "pq"}
    assert grid["codes"].tolist() == list(range(5)) * 2
    assert torch.equal(grid["codes"], grid["pq"])
    assert torch.equal(grid["text"], held["text"].repeat_interleave(5, 0))
    assert torch.equal(grid["candidates"], held["candidates"].repeat_interleave(5, 0))
    with pytest.raises(ValueError):
        gpu.cross(held | {"pairs": torch.empty((0, 2))})


@pytest.mark.parametrize(
    "key",
    [
        "repeated",
        "foreign_prompt",
        "missing_pair",
        "held_mapping",
        "stop",
        "padding",
        "duplicate",
        "negative",
        "audio",
        "target",
    ],
)
def test_split_loader_rejects_corruption_even_if_archive_is_resigned(tmp_path, key):
    _, cfg, stamp = tiny(tmp_path)
    part = "test" if key in ("held_mapping", "audio", "negative") else "val"
    item = stamp["files"][part]
    arrays = gpu.qa.verified(tmp_path / item["file"], item["sha"])
    if key == "repeated":
        arrays["codes"][-1] = arrays["codes"][1]
    elif key == "foreign_prompt":
        arrays["audio"][-1, 0] += 1
    elif key == "missing_pair":
        arrays["pairs"][0] = arrays["pairs"][-1]
    elif key == "held_mapping":
        arrays["codes"] = np.arange(2, dtype=np.int64)
    elif key == "stop":
        arrays["target"][0, 2] = 7
    elif key == "padding":
        arrays["target"][1, 1] = 0
    elif key == "duplicate":
        arrays["target"][0] = arrays["target"][2]
    elif key == "negative":
        arrays["text"][0, 0] = -9
    elif key == "audio":
        arrays["audio"][1, 3] = 9
    else:
        arrays["target"] = arrays["target"].astype(np.float32)
    path = tmp_path / item["file"]
    np.savez(path, **arrays)
    item["shapes"] = {k: list(a.shape) for k, a in arrays.items()}
    item["sha"] = gpu.qa.digest(path)
    with pytest.raises(ValueError):
        gpu.load(tmp_path, item, part, gpu.settings(cfg, stamp))


def test_teacher_forced_uniform_matches_existing_mean_logp(tmp_path):
    model, conf, stamp = tiny(tmp_path)
    cfg = gpu.settings(conf, stamp)
    bridge, _ = gpu.initialize(model, cfg)
    data = gpu.load(tmp_path, stamp["files"]["train"], "train", cfg)
    ids = torch.tensor([0, 5])
    inputs = gpu.examples(data, ids, torch.zeros(2, dtype=torch.bool))
    expected = gpu.base.log_scores(model, bridge, inputs, cfg)
    for arm in ("uniform", "original"):
        actual = gpu.training_scores(model, bridge, cfg, inputs, arm)
        torch.testing.assert_close(actual, expected)
    assert not torch.allclose(gpu.training_scores(model, bridge, cfg, inputs, "direct"), expected)


def test_train_all_four_on_small_qwen_with_real_ids_and_replay_before_crosses(
    tmp_path, monkeypatch
):
    model, conf, stamp = tiny(tmp_path)
    initial = gpu.audit.model_hash(model)
    out = tmp_path / "out"
    out.mkdir()
    order = []
    original = gpu.load

    def capture(root, asset, split, cfg):
        order.append(split)
        if split == "test":
            assert all((out / f"{arm}.pt").exists() for arm in gpu.ARMS)
        return original(root, asset, split, cfg)

    monkeypatch.setattr(gpu, "load", capture)
    result = gpu.experiment(model, conf, stamp, tmp_path, out)
    assert order == ["train", "val", "test"]
    assert result["frozen"] == gpu.audit.model_hash(model) == initial
    assert result["wiring"]["initial"] > result["wiring"]["final"]
    assert result["wiring"]["reset"] and result["wiring"]["steps"] == 4
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert set(result["arms"]) == set(gpu.ARMS)
    assert len({v["initial"] for v in result["arms"].values()}) == 1
    for arm, meta in result["arms"].items():
        assert meta["parameters"] == 5 * 8 * 32
        assert meta["epoch"] == 1 + np.argmin(meta["validation"])
        assert meta["greedy_identical"] and meta["replay_error"] <= 1e-5
        assert (sum(meta["swaps"]) > 0) == (arm == "reverse")
        assert np.load(out / (arm + "_dev.npy")).shape == (2, 16)
        assert torch.load(out / (arm + ".pt"), weights_only=True)["codes"].shape == (5, 8, 32)
    for arm in conf["test_bank"]["conditions"]:
        with np.load(out / f"{arm}.npz") as bank:
            assert bank["logp"].shape == (10, 5)
            assert bank["generated"].shape == (10, 3)
            if arm in ("text", "zero"):
                for k in bank.files:
                    assert np.array_equal(bank[k][::5].repeat(5, axis=0), bank[k])


def test_only_frozen_decoder_can_enter_training(tmp_path):
    model, config, stamp = tiny(tmp_path)
    model.get_input_embeddings().weight.requires_grad_(True)
    with pytest.raises(ValueError):
        gpu.experiment(model, config, stamp, tmp_path, tmp_path / "out")


def test_cannot_train_controls_or_change_the_order():
    plan = specification()
    for change in (
        ["direct", "uniform", "reverse", "original", "zero", "text"],
        ["direct", "reverse", "uniform", "original", "text"],
    ):
        plan["test_bank"]["conditions"] = change
        with pytest.raises(ValueError):
            gpu.settings(plan, {"stops": [3, 0]})
