import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from scripts import run_v6_reply_lora as baseline
from scripts import v6_reply_replay_gpu as replay

PLAN = json.loads(Path("experiments/encoder_v6/reply_replay_plan.json").read_bytes())


def small_case():
    from test_reply_lora import toy
    from test_v6_reply import samples

    base = baseline.scale.corpus.PLAN
    cfg = (
        base["frozen"]
        | base["training"]
        | base["decoding"]
        | {
            "pad": 0,
            "audio_start_pad_end": [14, 15, 16],
            "embedding_dimension": 32,
            "projector_hidden": 16,
            "batch_pairs": 2,
            "micro_pairs": 1,
        }
    )
    train = {
        "small": samples(),
        "audio": torch.tensor([[1, 14, 15, 16, 3, 0], [1, 14, 15, 15, 16, 3]]),
        "pairs": torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0]]),
        "target": torch.tensor([[5, 6, 10, 2, 0], [5, 8, 11, 2, 0]]),
    }
    return toy(), train, cfg, baseline.PLAN["train"]


def test_corrected_forward_preserves_score_jacobian():
    scores = torch.tensor([-0.94, -2.0], requires_grad=True)
    exact = torch.tensor([-0.93999987, -2], dtype=torch.float64)
    corrected = replay.rounded(scores, exact)
    assert torch.equal(corrected, exact.float())
    assert corrected.dtype == scores.dtype
    (corrected * torch.tensor([12.0, -3.0])).sum().backward()
    torch.testing.assert_close(scores.grad, torch.tensor([12.0, -3.0]), rtol=0, atol=0)


def test_native_steps_match_prior_trainer_exactly():
    model, train, cfg, options = small_case()
    prior = replay.tuning
    a = replay.steps(model, train, cfg, options, "native", 2)
    b = replay.steps(model, train, cfg, options, "native", 2)
    joint, optimizer = prior.prepare(model, train, "paired", cfg, options)
    assert a == b
    assert a["bridge"] == prior.audit.hash_tensors(joint.bridge.state_dict().items())
    order = torch.randperm(4, generator=torch.Generator().manual_seed(cfg["seed"] + 1))
    with joint.adapters.connected(model):
        for row, batch in zip(a["steps"], order.split(2), strict=True):
            objective = prior.gpu.train_step(
                model,
                joint,
                train,
                batch,
                torch.zeros(4, dtype=torch.bool),
                "paired",
                cfg,
                optimizer,
            )
            assert row["objective"] == objective
            assert row["state"] == prior.audit.hash_tensors(joint.state_dict().items())
            assert row["grad"] == prior.audit.hash_tensors(
                (name, p.grad) for name, p in joint.named_parameters()
            )
    assert a["steps"][0]["state"] != a["steps"][1]["state"]
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("recipe", PLAN["recipes"])
def test_compare_all_observable_stages(recipe):
    model, train, cfg, options = small_case()
    left = replay.steps(model, train, cfg, options, recipe, 2)
    right = deepcopy(left)
    assert replay.compare(left, right)["exact"]
    right["steps"][1]["raw"] = "3" * 64
    summary = replay.compare(left, right)
    assert summary["first"]["raw"] == 2
    assert summary["exact"] == (recipe == "sum")
    right["steps"][1]["grad"] = "8" * 64
    assert not replay.compare(left, right)["exact"]
    right["steps"].pop()
    with pytest.raises(ValueError):
        replay.compare(left, right)


def test_reject_initialization_drift_or_unknown_intervention():
    model, train, cfg, options = small_case()
    with pytest.raises(ValueError):
        replay.steps(model, train, cfg, options, "pooled", 1)
    left = replay.steps(model, train, cfg, options, "native", 1)
    with pytest.raises(ValueError):
        replay.compare(left, left | {"initial": "1" * 64})
    with pytest.raises(ValueError):
        replay.steps(model, train, cfg, options, "native", 3)
    assert replay.compare(left, {"blocked": "RuntimeError"})["exact"] is False


def test_replay_payload_contains_only_training_inputs(tmp_path):
    from scripts import run_v6_reply_replay as job
    from scripts import v6_prosem as ps

    data, config = job.material()
    assert {k for k in data if not k.endswith(".py")} == {"train_language.npz", "train_small.npz"}
    assert list(config["rows"]) == ["language", "small"]
    assert config["reference"]["train"]["clips"] == 647
    assert "test" not in config["reference"]
    assert not any("val_" in k or "test_" in k for k in data)
    assert "target" in config["rows"]["language"]["shape"]
    signature = {
        "settings": config,
        "study": "reply_replay",
        "files": {k: ps.digest(p) for k, p in data.items()},
    }
    ps.write_json(tmp_path / "source.json", signature)
    for k, p in data.items():
        dest = tmp_path / k
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(p.read_bytes())
    digest = ps.digest(tmp_path / "source.json")
    train, settings = replay.prepare(tmp_path, digest)
    assert set(train) == {"small", "audio", "target", "text", "fixed_audio", "pairs"}
    assert settings == config
    (tmp_path / "train_language.npz").write_bytes(b"")
    with pytest.raises(ValueError):
        replay.prepare(tmp_path, digest)


def test_verified_replicate_inventory():
    model, train, cfg, options = small_case()
    one = replay.steps(model, train, cfg, options, "native", 1)
    policy = PLAN | {"steps": 1, "bridge": one["bridge"], "batch_pairs": 2, "micro_pairs": 1}
    records = [one | {"recipe": mode} for mode in replay.schedule(policy)]
    result = replay.summarize(records, policy)
    assert all(stats["exact"] for stats in result.values())
    for wrong in (records[:-1], records[1:] + [records[0]], records + [one]):
        with pytest.raises(ValueError):
            replay.summarize(wrong, policy)
    bad = deepcopy(records)
    bad[0]["steps"][0]["objective"] = float("nan")
    with pytest.raises(ValueError):
        replay.summarize(bad, policy)
    bad = deepcopy(records)
    bad[2]["steps"][0]["grad"] = "a"
    with pytest.raises(ValueError):
        replay.summarize(bad, policy)
    records[6] = {"recipe": "sum", "blocked": "RuntimeError", "operator": "index_add"}
    with pytest.raises(ValueError):
        replay.summarize(records, policy)
    records[6] = one | {"recipe": "sum"}
    records[5] = {"recipe": "strict", "blocked": "RuntimeError", "operator": "index_add"}
    assert replay.summarize(records, policy)["strict"] == {"exact": False, "blocked": True}
