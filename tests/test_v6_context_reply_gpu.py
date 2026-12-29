import pytest
import torch

from scripts import v6_context_reply_gpu as job


def test_half_loss_on_fork_and_half_on_whole_answer_including_stop():
    ref = torch.tensor([[5, 4, 7, 0], [5, 4, 6, 7], [5, 4, 6, 7], [5, 4, 7, 0]])
    expected = torch.tensor([[1 / 6, 1 / 6, 2 / 3, 0.0], [1 / 8, 1 / 8, 5 / 8, 1 / 8]])
    actual = job.importance(ref, 0, True)
    torch.testing.assert_close(actual, torch.cat([expected, expected.flip(0)]))
    uniform = job.importance(ref, 0, False)
    torch.testing.assert_close(uniform[0], torch.tensor([1 / 3, 1 / 3, 1 / 3, 0]))
    torch.testing.assert_close(uniform[1], torch.full((4,), 0.25))
    for bad in (ref[:3], ref[[0, 0, 2, 3]], ref[:, 0:1]):
        with pytest.raises(ValueError):
            job.importance(bad, 0, True)


def test_swap_only_the_960_channels_after_the_anchor_preserve_both_target_orders():
    values = torch.arange(1, 1285).float()[None, None].repeat(4, 1, 1)
    values += torch.arange(4)[:, None, None] * 10000
    values[:, :, -4:-2] = 0.32
    ids = torch.arange(4).view(4, 1)
    data = {
        "pairs": torch.tensor([[2, 1], [1, 3]]),
        "target": ids,
        "audio": ids + 100,
        "small": values,
    }
    prompts, answers, slots = job.examples(data, torch.arange(2), torch.tensor([True, False]))
    assert prompts[:, 0].tolist() == [102, 102, 101, 101, 101, 101, 103, 103]
    assert answers[:, 0].tolist() == [2, 1, 1, 2, 1, 3, 3, 1]
    assert torch.equal(slots[:, :, 320:-4], values[[1, 1, 2, 2, 1, 1, 3, 3], :, 320:-4])
    assert torch.equal(slots[:, :, :320], values[[2, 2, 1, 1, 1, 1, 3, 3], :, :320])
    assert torch.equal(slots[:, :, -4:], values[[2, 2, 1, 1, 1, 1, 3, 3], :, -4:])
    assert torch.equal(values, data["small"])


def test_no_use_of_assignment_key_in_donor_selection():
    prompts = torch.tensor([[3, 4], [8, 1], [3, 4], [5, 2], [5, 2], [3, 4], [8, 1]])
    assert job.permutation(prompts).tolist() == [2, 6, 5, 4, 3, 0, 1]
    with pytest.raises(ValueError):
        job.permutation(prompts[:4])


def tiny_checkpoint(root):
    from copy import deepcopy

    import numpy as np
    from test_v6_listener_reply_gpu import sample

    from scripts import v6_context_reply_data as source

    model, (_, adapter, settings, stamp, _) = sample(root)
    cfg = settings["frozen"] | settings["training"]
    plan = deepcopy(source.design())
    plan["cohort"] = settings["cohort"]
    plan["optimization"] = {**settings["training"], "lr": 0.001}
    slots = {"parts": {}}
    for split in stamp["inputs"]:
        with np.load(root / f"{split}_small.npz") as data:
            values = data["small"]
        x = np.concatenate([np.tile(values[:, :, :2], (1, 1, 640)), values[:, :, -4:]], axis=2)
        path = root / f"{split}_context.npz"
        np.savez(path, small=x)
        slots["parts"][split] = {
            "sha": source.digest(path),
            "file": path.name,
            "shape": {"small": list(x.shape)},
        }
    packed = plan, adapter, settings, stamp, slots
    train = job.load(root, packed, "train", "wide")
    x = train["small"]
    train["small"] = torch.cat([x[..., :320], x[..., -4:]], -1)
    parent = job.tuning.Joint(
        job.gpu.initialize(model, train, cfg, "paired"), model, adapter["train"]
    )
    with torch.no_grad():
        for unit in parent.adapters.branches:
            unit.b.fill_(0.002)
    torch.save(parent.export(), root / job.ARCHIVE)
    return model, packed


def test_all_six_fits_reload_on_a_real_small_transformer_and_leave_parent_unchanged(tmp_path):
    import numpy as np

    model, packed = tiny_checkpoint(tmp_path)
    before = job.tuning.audit.model_hash(model)
    out = tmp_path / "out"
    out.mkdir()
    summary = job.experiment(model, packed, tmp_path, out)
    assert summary["unchanged"]["decoder"] == job.tuning.audit.model_hash(model) == before
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    assert summary["original"] == {"identical": 2, "error": 0.0}
    assert summary["wiring"]["start_and_disabled_exact"]
    assert summary["wiring"]["final"] < summary["wiring"]["initial"]
    assert len(summary["targets"]) == 16
    assert set(summary["arms"]) == set(job.FAMILIES)
    assert len({row["parameters"] for row in summary["arms"].values()}) == 1
    assert {p.stem for p in out.glob("*.npz")} == set(job.output_names(packed[0]))
    for name in job.FAMILIES:
        assert (out / (name + ".pt")).exists()
        assert np.load(out / (name + "_dev.npy")).shape == (2, 4)
        assert summary["arms"][name]["replay_error"] == 0
        state = torch.load(out / (name + ".pt"), weights_only=True)
        assert "anchor" not in str(state.keys())


def test_historical_output_check_rejects_moved_reply_or_logits():
    import numpy as np

    data = {
        "generated": np.array([[1, 2]]),
        "lengths": np.array([2]),
        "logp": np.array([[-1.0, -2.0]]),
    }
    assert job.recheck(data, data)["identical"] == 1
    for key, value in data.items():
        with pytest.raises(ValueError):
            job.recheck(data, data | {key: value + 1})


def test_badly_shaped_or_reassigned_assets_stop_loading(tmp_path):
    import copy

    _, packed = tiny_checkpoint(tmp_path)
    for split in ("train", "val", "test"):
        for name in job.FAMILIES:
            result = job.load(tmp_path, packed, split, name)
            assert result["small"].shape[-1] == 1284
    changed = copy.deepcopy(packed)
    changed[-1]["parts"]["test"] = packed[-1]["parts"]["train"]
    with pytest.raises(ValueError):
        job.load(tmp_path, changed, "test", "wide")
    with pytest.raises(ValueError):
        job.load(tmp_path, packed, "test", "chosen")
    trial = copy.deepcopy(packed[0])
    trial["training"].reverse()
    with pytest.raises(ValueError):
        job.output_names(trial)
