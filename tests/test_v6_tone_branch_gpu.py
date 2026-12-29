import json
from pathlib import Path

import pytest
import test_v6_tone_rollout_gpu as fx
import torch
from torch import nn

from scripts import v6_tone_branch_gpu as gpu


class Fixed(nn.Module):
    def __init__(self, amount=0.0):
        super().__init__()
        self.amount = amount

    def forward(self, hidden, embeddings, codes, valid):
        assert codes.shape == valid.shape[:-1]
        assert hidden.shape == (*codes.shape, 12)
        assert embeddings.shape == (*valid.shape, 12)
        shifts = torch.zeros_like(valid, dtype=torch.float64)
        shifts[..., 1] = self.amount
        return shifts.masked_fill(~valid, 0)


@pytest.fixture
def env():
    return fx.env.__wrapped__()


def policies(amount=0.6):
    return {"branch": Fixed(amount), "rotated": Fixed()}


def run(env, n=0, amount=0.6):
    model, layer, support, cfg = env
    return gpu.greedy(model, layer, policies(amount), fx.prompt(n), support, cfg)


def test_three_paths_keep_only_one_adjustment(env):
    r = run(env)
    assert r["step"].tolist() == [1, 1, 2, 1]
    assert r["branch_choices"].tolist() == [1, 1, 1, 1]
    assert r["rotated_choices"].tolist() == [0] * 4
    assert r["branch"][0].tolist() == [1, 3, 6, 10, -1, -1]
    assert r["context"][0].tolist() == [1, 2, 6, 10, -1, -1]
    assert r["branch"][2].tolist() == [1, 4, 7, 10, -1, -1]
    assert torch.equal(r["rotated"], r["context"])
    assert all(dims[0] == 17 for dims, _ in env[0].calls)
    assert len(env[0].calls) == 4


def test_winner_remaining_unchanged_also_consumes_opportunity(env):
    r = run(env, amount=0.01)
    assert r["branch_choices"].tolist() == [0, 0, 1, 0]
    assert r["branch"][0].tolist() == r["context"][0].tolist()


@pytest.mark.parametrize("prefix", [0, 1, 2, 3, 5, 8, 9])
def test_anchor_compatible_with_existing_greedy(env, prefix):
    r = run(env, prefix)
    model, layer, support, cfg = env
    old = gpu.parent.greedy(
        model, dict.fromkeys(gpu.parent.ARMS, layer), fx.prompt(prefix), support, cfg
    )
    assert torch.equal(r["context"], torch.from_numpy(old["context"]))


@pytest.mark.parametrize("n", [5, 8])
def test_noop_including_full_cap(env, n):
    result = run(env, n)
    assert (result["step"] == -1).all()
    assert torch.equal(result["branch"], result["context"])
    assert (result["branch_choices"] == 0).all()
    assert (result["hidden"] == 0).all()
    assert (result["context"][:, 0] == (10 if n == 5 else 8)).all()


@pytest.mark.parametrize("fault", ["cache", "nan", "duplicate", "before"])
def test_greedy_gate(env, monkeypatch, fault):
    model = env[0]
    original = model.model

    def changed(*args, **kwargs):
        out = original(*args, **kwargs)
        t = out.last_hidden_state
        if fault == "cache":
            out.cache = None
        if fault == "nan":
            t[0, 0, 0] = float("nan")
        if fault == "duplicate":
            t[13, -1, 9] = 100
        if fault == "before":
            t[4, -1, 9] = 100
        return out

    monkeypatch.setattr(model, "model", changed)
    with pytest.raises(ValueError):
        run(env)


def test_forbid_repeated_or_missing_arm(env):
    model, layer, support, cfg = env
    with pytest.raises(ValueError):
        gpu.greedy(model, layer, {"branch": Fixed()}, fx.prompt(0), support, cfg)


def test_bounded_changes_only(env):
    with pytest.raises(ValueError):
        run(env, amount=0.71)


def test_teacher_scores_include_non_candidates_and_stop(env):
    model, layer, support, cfg = env
    b = fx.batch()
    b["targets"][:, 3, :2] = torch.tensor([5, 10])
    teacher, _ = gpu.roll.teacher(model, layer, b, support, cfg)
    r = gpu.correct(teacher, policies())
    assert torch.equal(r["rotated"], r["context"])
    assert r["context"].dtype == torch.float64
    assert torch.equal(r["context"], teacher["anchor"].double())
    assert r["branch"][0, 0, 0] < r["context"][0, 0, 0]
    assert r["branch"][0, 0, 1] > r["context"][0, 0, 1]
    assert r["branch"][0, 0, 2] < r["context"][0, 0, 2]
    assert r["branch"][0, 0, 3] == r["context"][0, 0, 3]


def test_batch_receipts_and_checks(env):
    model, layer, support, cfg = env
    b = fx.batch()
    collected = gpu.collect(model, layer, policies(), b["prompts"], support, cfg)
    assert collected["step"].shape == (2, 4)
    assert collected["branch"].shape == (2, 4, 6)
    assert collected["branch_delta"].shape == (2, 4, 4)
    assert collected["branch_delta"].dtype == torch.float64


def test_pack_keeps_no_order_key():
    assert gpu.PUBLIC == {
        "inputs.json",
        "settings.json",
        "context.pt",
        "branch.pt",
        "rotated.pt",
        "dev_tone.npz",
        "initial_tone.npz",
    }
    assert "train" not in gpu.PARTS
    assert (
        set(
            json.loads(
                Path("experiments/encoder_v6/tone_branch_development_plan.json").read_bytes()
            )["public_artifacts"]
        )
        == gpu.PUBLIC
    )


def test_reject_mislabeled_checkpoint(tmp_path):
    c = gpu.branch.ToneBranch()
    f = tmp_path / "model.pt"
    torch.save(c.state_dict(), f)
    sha = gpu.parent.audit.model_hash(c)
    restored = gpu.restore(f, sha, "cpu")
    assert not restored.training and not any(p.requires_grad for p in restored.parameters())
    with pytest.raises(ValueError):
        gpu.restore(f, "0" * 64, "cpu")
    torch.save(c.half().state_dict(), f)
    with pytest.raises(ValueError):
        gpu.restore(f, sha, "cpu")
