from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from scripts import v6_tone_rollout_gpu as roll


class Chain(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding.from_pretrained(torch.eye(12, dtype=torch.float16))
        self.head = nn.Linear(12, 12, bias=False)
        self.head.weight = self.embed.weight
        t = torch.full((12, 12), -4, dtype=torch.float16)
        t[:, 10] = 3
        t[0, 10] = -4
        t[0, 1] = 4
        t[1, 10] = -4
        t[1, 2:6] = torch.tensor([5, 4.75, 4.5, 3])
        t[2:5, 10] = -4
        t[2:5, 6:8] = torch.tensor([5, 5])
        t[5, 11] = 2.9
        t[8, 10] = -3
        t[8, 8] = 4
        self.register_buffer("table", t)
        self.calls = []

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head

    def model(self, inputs_embeds, *, cache=None, use_cache):
        self.calls.append((inputs_embeds.shape[:2], cache))
        return SimpleNamespace(
            last_hidden_state=inputs_embeds @ self.table,
            cache=(cache or 0) + 1 if use_cache else None,
        )


class Conditioner(nn.Module):
    def forward(self, hidden):
        changes = hidden.new_zeros(len(hidden), 4, 4, dtype=torch.float32)
        changes[:, 1, 1] = 0.5
        changes[:, 2, 2] = 1.25
        return changes


@pytest.fixture
def env():
    model = Chain().eval()
    adapter = Conditioner().eval()
    cfg = {
        "cap": 6,
        "width": 12,
        "vocab": 12,
        "stops": [10, 11],
        "ordinary_exclusions": [9, 10, 11],
        "pad": 11,
        "micro_groups": 1,
        "head_chunk": 8,
        "teacher_pack": 4,
        "reserved_start": 9,
        "subset_normalization_max_abs": 1e-4,
    }
    support = torch.tensor([2, 3, 4, 5])
    return model, adapter, support, cfg


def prompt(n):
    return torch.tensor([n, -1, -1])


def test_one_decision_consumes_site_and_retains_winner(env):
    model, layer, support, cfg = env
    x = roll.explore(model, layer, prompt(0), support, cfg)
    assert x["step"].tolist() == [1, 1, 2, 1]
    assert x["valid"].sum(-1).tolist() == [3, 2, 2, 3]
    assert x["ids"][0].tolist() == [2, 3, 4, -1]
    assert x["ids"][1].tolist() == [3, 2, -1, -1]
    assert x["generated"].shape == (4, 4, 6)
    assert x["generated"][0, 1].tolist() == [1, 3, 6, 10, -1, -1]
    assert x["generated"][2, 0].tolist() == [1, 4, 6, 10, -1, -1]
    assert x["generated"][3, 2].tolist() == [1, 4, 6, 10, -1, -1]
    assert (x["generated"][~x["valid"]] == -1).all()
    assert (x["embeddings"][~x["valid"]] == 0).all()
    assert (x["embeddings"][0, 1] == model.embed.weight[3]).all()
    assert (x["hidden"][0] == model.table[1]).all()
    assert model.calls == [((17, 1), cache) for cache in (None, 1, 2, 3)]


def test_anchor_matches_original_parent(env):
    model, adapter, support, cfg = env
    x = roll.explore(model, adapter, prompt(0), support, cfg)
    reference = roll.parent.greedy(
        model, dict.fromkeys(roll.parent.ARMS, adapter), prompt(0), support, cfg
    )
    np.testing.assert_array_equal(x["generated"][:, 0], reference["context"])


@pytest.mark.parametrize(("start", "expected"), [(5, [10, -1, -1, -1, -1, -1]), (8, [8] * 6)])
def test_no_site_keeps_immediate_stop_and_truncation(env, start, expected):
    model, layer, support, cfg = env
    r = roll.explore(model, layer, prompt(start), support, cfg)
    assert (r["step"] == -1).all()
    assert (r["ids"] == -1).all()
    assert r["valid"].sum().item() == 4
    assert r["generated"][:, 0].tolist() == [expected] * 4
    for k in ("embeddings", "hidden", "logp"):
        assert (r[k] == 0).all()


def test_prevent_rebranching_when_winner_stays(env):
    model, layer, support, cfg = env
    model.table[1, 4] = 4.75
    r = roll.explore(model, layer, prompt(0), support, cfg)
    assert r["ids"][0].tolist() == [2, 3, 4, -1]
    assert r["generated"][0, 0].tolist() == [1, 2, 6, 10, -1, -1]


def test_excludes_special_winner_but_not_later_ordinary_site(env):
    model, layer, support, cfg = env
    model.table[0, 9] = 4.25
    model.table[9] = model.table[1].clone()
    r = roll.explore(model, layer, prompt(0), support, cfg)
    assert r["generated"][:, 0, 0].tolist() == [9] * 4
    assert r["step"][0] == 1


def test_disallowed_member_cannot_be_drafted(env):
    model, layer, support, cfg = env
    cfg["ordinary_exclusions"] += [2]
    r = roll.explore(model, layer, prompt(0), support, cfg)
    assert r["step"][0] == 2
    assert r["ids"][0].tolist() == [6, 7, -1, -1]


def test_prefix_first_not_highest_branch_count(env):
    model, layer, support, cfg = env
    model.table[0, 6] = 3.5
    r = roll.explore(model, layer, prompt(0), support, cfg)
    assert r["step"].tolist() == [0] * 4
    assert r["generated"][1, 1].tolist() == [6, 10, -1, -1, -1, -1]


def test_full_normalizer_not_topk_renormalization(env):
    model, layer, support, cfg = env
    r = roll.explore(model, layer, prompt(0), support, cfg)
    assert r["logp"].dtype == torch.float64
    torch.testing.assert_close(r["logp"][0, :3], model.table[1].double().log_softmax(0)[2:5])
    assert r["logp"][0, :3].exp().sum() < 1
    assert (r["logp"][~r["valid"]] == 0).all()


def test_tied_model_has_no_nested_fork_or_invalid_selection(env):
    model, layer, support, cfg = env
    model.table[1].fill_(2)
    r = roll.explore(model, layer, prompt(0), support, cfg)
    assert r["ids"][0].tolist() == [0, 1, 2, 3]
    assert r["generated"][0, 2].tolist() == [1, 2, 6, 10, -1, -1]


def test_missing_cache_refused(env, monkeypatch):
    model, layer, support, cfg = env
    f = model.model

    def uncached(*args, **kwargs):
        y = f(*args, **kwargs)
        y.cache = None
        return y

    monkeypatch.setattr(model, "model", uncached)
    with pytest.raises(ValueError, match="cache"):
        roll.explore(model, layer, prompt(0), support, cfg)


def test_diverging_duplicate_refused(env, monkeypatch):
    model, layer, support, cfg = env
    f = model.model

    def drift(*args, **kwargs):
        y = f(*args, **kwargs)
        y.last_hidden_state[-1, -1, 5] = 99
        return y

    monkeypatch.setattr(model, "model", drift)
    with pytest.raises(ValueError, match="duplicate"):
        roll.explore(model, layer, prompt(0), support, cfg)


def test_invalid_logits(env):
    model, layer, support, cfg = env
    model.table[0, 10] = torch.nan
    with pytest.raises(ValueError):
        roll.explore(model, layer, prompt(0), support, cfg)


def batch():
    gold = torch.tensor(
        [
            [1, 2, 6, 10, -1, -1],
            [1, 3, 10, -1, -1, -1],
            [1, 5, 10, -1, -1, -1],
            [10, -1, -1, -1, -1, -1],
        ]
    )
    return {"prompts": torch.stack([prompt(0), prompt(5)]), "targets": gold[None].repeat(2, 1, 1)}


def test_teacher_causal_positions_lengths_and_slot_mapping(env):
    model, layer, support, cfg = env
    b = batch()
    x, stats = roll.teacher(model, layer, b, support, cfg)
    assert x["logp"].shape == (2, 4, 4, 4)
    assert x["step"][0, 0].tolist() == [1, 1, 1, -1]
    assert x["step"][1, 0].tolist() == [1, 1, 1, -1]
    assert x["step"][0, 2].tolist() == [2, 2, -1, -1]
    assert x["lengths"].tolist() == [[4, 3, 3, 1]] * 2
    assert x["slot"][0, 0].tolist() == [0, 1, -1, -1]
    assert x["slot"][0, 1].tolist() == [1, 0, -1, -1]
    assert x["slot"][0, 2].tolist() == [0, -1, -1, -1]
    assert stats["selected_gold_error"] < 1e-5
    assert (x["hidden"][x["step"] == -1] == 0).all()
    assert (x["embeddings"][x["step"] == -1] == 0).all()
    for i in range(2):
        for j in range(4):
            seq = b["targets"][i, j]
            y = seq[seq >= 0]
            states = model.table[torch.cat([b["prompts"][i, :1], y[:-1]])]
            full = states.float()[:, None, :].expand(-1, 4, -1).clone()
            full[:, :, support] += layer(states)
            want = full.log_softmax(-1)[torch.arange(len(y)), :, y].mean(0)
            torch.testing.assert_close(x["anchor"][i, :, j].float(), want, atol=1e-5, rtol=1e-5)


def settings():
    import json
    from pathlib import Path

    plan = json.loads(Path("experiments/encoder_v6/tone_readout_plan.json").read_bytes())
    config = {
        k: plan[k] for k in ("study", "backbone", "intervention", "training", "decoding", "checks")
    }
    config["prompt"] = plan["inputs"]["prompt"]
    inputs = json.loads(Path("experiments/encoder_v6/tone_readout_inputs.json").read_bytes())
    receipt = {
        "cap": 192,
        "stops": inputs["stops"],
        "files": {k: inputs["files"][k] for k in roll.PARTS},
        "ordinary_exclusions": [248044, 248046],
    }
    return config, receipt


def test_only_public_train_and_anchor():
    assert roll.PUBLIC == {
        "inputs.json",
        "settings.json",
        "context.pt",
        "train_tone.npz",
        "initial_tone.npz",
    }
    cfg = roll.settings(*settings())
    assert cfg["cap"] == 192 and cfg["stops"] == [248046, 248044]
    assert not roll.ordinary(cfg, "cpu")[248044:].any()
    assert not any("dev" in name or "local" in name for name in roll.PUBLIC)


@pytest.mark.parametrize(
    "issue",
    ["stops", "extra", "reserved", "part", "special", "sha", "cap", "shape", "design", "threshold"],
)
def test_changed_settings(issue):
    plan, meta = settings()
    match issue:
        case "stops":
            meta["stops"].reverse()
        case "extra":
            meta["csv"] = "train.csv"
        case "reserved":
            plan["intervention"]["reserved_start"] = 248100
        case "part":
            meta["files"]["dev"] = meta["files"]["train"]
        case "special":
            meta["ordinary_exclusions"] = [-1]
        case "sha":
            meta["files"]["initial"]["sha"] = "0" * 64
        case "cap":
            meta["cap"] = 128
        case "shape":
            meta["files"]["train"]["shapes"]["prompts"][0] = 1
        case "design":
            plan["backbone"]["model"] = "incompatible"
        case "threshold":
            plan["checks"]["subset_normalization_max_abs"] = 2
    with pytest.raises(ValueError):
        roll.settings(plan, meta)


def test_refuse_broken_full_normalizer(monkeypatch, env):
    model, layer, support, cfg = env
    base = roll.parent.score

    def changed(*a):
        result = base(*a)
        result[0, 3, 1, 1] -= 0.2
        return result

    monkeypatch.setattr(roll.parent, "score", changed)
    with pytest.raises(ValueError, match="teacher score"):
        roll.teacher(model, layer, batch(), support, cfg)


def test_pack_all_query_actions_once(env):
    model, layer, support, cfg = env
    r, stats = roll.collect(model, layer, batch(), support, cfg)
    assert r["generated"].shape == (2, 4, 4, 6)
    assert stats["queries"] == 2 and stats["paths"] == 14 and stats["replayed"] == 2
    assert stats["generated_tokens"] == 44 and stats["at_cap"] == 0
    assert stats["opportunities"] == 4
    assert stats["empty"] == 4
    assert stats["altered"] == 6


def test_first_prompt_replay_checks_all_codes(env, monkeypatch):
    model, layer, support, cfg = env
    f = roll.parent.greedy

    def changed(*a):
        output = f(*a)
        output["context"][3, 1] = 4
        return output

    monkeypatch.setattr(roll.parent, "greedy", changed)
    with pytest.raises(ValueError, match="Replay"):
        roll.collect(model, layer, batch(), support, cfg)


def test_teacher_uses_exact_original_logit_chunks_for_every_pivot(env):
    model, layer, support, cfg = env
    b = batch()
    calls = []

    def record(module, args, output):
        calls.append(len(output))
        if len(output) > cfg["head_chunk"]:
            output[:, 0] += 0.003
            output[:, 7] += 0.25
        return output

    cfg["head_chunk"] = 7
    with model.head.register_forward_hook(record):
        x, stats = roll.teacher(model, layer, b, support, cfg)
    assert calls == [7, 7, 7, 1] * 2
    assert stats["selected_gold_error"] < 1e-5
    assert x["lengths"].sum() == 22


def test_teacher_keeps_correction_microbatch_on_incomplete_group(env):
    model, layer, support, cfg = env
    b = batch()
    q = {k: torch.cat([v, v[0:1]], 0) for k, v in b.items()}
    cfg["micro_groups"] = 2
    calls = []

    def condition(module, args, output):
        calls.append(len(output))
        if len(output) not in (22, 11):
            output[:, :, 0] += 0.05
        return output

    with layer.register_forward_hook(condition):
        _, stats = roll.teacher(model, layer, q, support, cfg)
    assert stats["selected_gold_error"] < 1e-5
    assert calls == [22, 11] * 2


def test_teacher_fails_on_real_drift_in_selected_logit_even_with_aligned_chunks(env):
    model, layer, support, cfg = env
    b = batch()
    seen = []

    def corrupt(module, args, output):
        if len(seen) >= 3:
            output[:, 1] += 1
        seen.append(len(output))
        return output

    with (
        model.head.register_forward_hook(corrupt),
        pytest.raises(
            ValueError, match="(Dense teacher score mismatch|Teacher head replay mismatch)"
        ),
    ):
        roll.teacher(model, layer, b, support, cfg)


def test_teacher_fails_if_original_bucket_changes_even_on_non_target(env):
    model, layer, support, cfg = env
    seen = []

    def replace(module, args, output):
        if len(seen) >= 3:
            output[:, 4] -= 1.0
        seen.append(len(output))
        return output

    with (
        model.head.register_forward_hook(replace),
        pytest.raises(ValueError, match="Teacher head replay mismatch"),
    ):
        roll.teacher(model, layer, batch(), support, cfg)


def test_attribution_separates_alternate_readout_from_alternate_head(env):
    model, layer, support, cfg = env

    def head_drift(module, args, output):
        if len(output) > cfg["head_chunk"]:
            output[:, 1] += 0.4
        return output

    def layer_drift(module, args, output):
        if len(output) > 11:
            output[:, :, 0] += 0.05
        return output

    with model.head.register_forward_hook(head_drift), layer.register_forward_hook(layer_drift):
        _, stats = roll.teacher(model, layer, batch(), support, cfg, diagnose=True)
    d = stats["projection_replay"]
    assert d["original"] < 1e-5
    assert d["alternate_head"] > d["alternate_readout"] > 0.001
    assert d["both"] > 0.001
