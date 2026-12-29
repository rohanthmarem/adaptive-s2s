import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts import v6_tone_stop_trace as trace


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding.from_pretrained(torch.eye(12, dtype=torch.float16))
        self.head = nn.Linear(12, 12, bias=False)
        self.head.weight = self.embed.weight
        table = torch.full((12, 12), -6, dtype=torch.float16)
        table[:, 10:] = 1
        table[0, 2:6] = 3
        table[3, 6] = 4
        table[4, 9] = 4
        table[5, 7] = 4
        table[6, 11] = 2
        table[7, 1] = 3
        table[8, 8] = 3
        self.register_buffer("table", table)
        self.calls = []
        self.perturb = None

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head

    def model(self, inputs_embeds, *, cache=None, use_cache):
        ids = inputs_embeds.argmax(-1)
        prior = cache if cache is not None else ids[:, :0]
        prefix = torch.cat((prior, ids), dim=1)
        self.calls.append((use_cache, ids.shape, prefix.clone()))
        hidden = self.table[ids]
        hidden[:, :, 0] += (prefix.cumsum(1)[:, -ids.shape[1] :] % 5) / 16
        if self.perturb is not None and use_cache:
            self.perturb(hidden, prefix.shape[1] - 2)
        return SimpleNamespace(last_hidden_state=hidden, cache=prefix if use_cache else None)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.groups = []

    def forward(self, h):
        self.groups.append(h.shape)
        diagonal = torch.eye(4, device=h.device)
        return (h[:, 2] == 3)[:, None, None] * diagonal


@pytest.fixture
def inputs():
    shapes = trace.roll.INPUTS["train"]["shapes"]
    batch = {k: torch.full(shape, -1, dtype=torch.int64) for k, shape in shapes.items()}
    batch["prompts"][:, :2] = torch.tensor([7, 0])
    batch["targets"][..., :2] = torch.tensor([[2, 11], [3, 11], [4, 11], [5, 11]])
    batch["shuffled"][:] = torch.arange(4)
    cfg = {
        "width": 12,
        "vocab": 12,
        "prompt": 224,
        "cap": 192,
        "size": 4,
        "reserved_start": 9,
        "ordinary_exclusions": [9, 10, 11],
        "stops": [11, 10],
    }
    model = Decoder().eval()
    return model, Layer().eval(), batch, torch.arange(2, 6), cfg


def test_plan_matches_frozen_parent_and_worker():
    root = Path(__file__).resolve().parents[1]
    plan = json.loads((root / "experiments/encoder_v6/tone_stop_trace_plan.json").read_text())
    population = plan["population"]
    assert population["split"] == "train" and population["n"] == trace.QUERIES == 12
    assert population["train_sha256"] == trace.roll.INPUTS["train"]["sha"]
    assert population["initial_sha256"] == trace.roll.INPUTS["initial"]["sha"]
    assert population["model_sha256"] == trace.roll.MODEL
    assert population["context_sha256"] == trace.roll.ANCHOR
    assert population["settings_sha256"] == trace.roll.CONFIG_SHA
    assert plan["audit"]["positions"] == list(trace.POSITIONS)
    assert plan["audit"]["late_from"] == trace.LATE
    assert plan["audit"]["limits"] == trace.LIMITS
    assert plan["decode"]["rows"] == list(trace.ROWS)
    assert plan["decode"]["order"] == list(trace.ORDER)
    assert plan["decode"]["input_rows"] == list(trace.EXPAND)
    assert plan["decode"]["batch"] == len(trace.EXPAND)
    assert plan["decode"]["cap"] == trace.POSITIONS[-1] + 1 == 192
    assert plan["trace"]["hidden"]["epsilon"] == trace.EPS


def test_parent_parity_shapes_restarts_and_complete_stop_inclusive_suffixes(inputs):
    model, layer, batch, support, cfg = inputs
    batch["prompts"][1, :3] = torch.tensor([1, 7, 0])
    data, audit = trace.capture(*inputs, n=12)
    json.dumps(audit, allow_nan=False)
    assert audit["passed"] and audit["queries"] == 12 and audit["paths"] == 60
    assert audit["at_cap"] == 0 and audit["empty"] == 0
    assert audit["overall"]["rows"] == 12 * (5 + 5 + 3 + 1)
    assert audit["at_stop"]["rows"] == 60
    assert audit["by_position"]["8"]["rows"] == 0
    assert audit["late"]["rows"] == 0
    assert audit["late"]["argmax_change_rate"] is None
    assert audit["late"]["logits_max_abs"] is None
    assert audit["checks"]["late_argmax_change_rate"] is None
    assert audit["incremental_forwards"] == 12 * 4
    assert 0 <= audit["reference_seconds"] <= audit["seconds"]
    assert audit["reference_forwards"] == 12 * 4
    assert all(shape == (4, 12) for shape in layer.groups)
    assert len(layer.groups) == len(model.calls)
    assert sum(cached and size[1] > 1 for cached, size, _ in model.calls) == 12
    for cached, size, prefix in model.calls:
        assert size[0] == 17
        assert torch.equal(prefix[:16], prefix[:4].repeat(4, 1))
        if not cached:
            assert size[1] == prefix.shape[1]
    for forward, fresh in zip(model.calls[::2], model.calls[1::2], strict=True):
        assert forward[0] and not fresh[0]
        assert torch.equal(forward[-1], fresh[-1])
    for i in (0, 1):
        parent = trace.roll.parent
        result = parent.greedy(model, dict.fromkeys(parent.ARMS, layer), batch["prompts"][i], support, cfg)
        assert torch.equal(data["generated"][i, :4], torch.from_numpy(result["context"]))
        assert torch.equal(data["generated"][i, 4], torch.from_numpy(result["zero"][0]))
    pad = data["generated"] < 0
    for name, array in data.items():
        assert array.shape == ((12, 5, 192, 12) if name == "hidden" else (12, 5, 192))
        assert array.device.type == "cpu" and not array.requires_grad
        if name == "generated" or name.endswith("_id"):
            assert array.dtype == torch.long and (array[pad] == -1).all()
        else:
            assert array.dtype == (torch.float16 if name == "hidden" else torch.float32)
            assert not array[pad].any()
    assert data["generated"][0, :, :4].tolist() == [
        [2, 10, -1, -1],
        [3, 6, 11, -1],
        [4, 9, 10, -1],
        [5, 7, 1, 10],
        [2, 10, -1, -1],
    ]
    assert data["nonstop_logit"][0, :, 0].tolist() == [4, 4, 4, 4, 3]
    assert data["stop_id"][0, 0, 0] == 10
    assert data["nonstop_id"][0, 2, 1] == 9
    assert data["ordinary_id"][0, 2, 1] < 9
    assert data["ordinary_logit"][0, 2, 1] < data["nonstop_logit"][0, 2, 1]
    raw = model.table[0].float().clone()
    raw[0] += 2 / 16
    expected = (raw * torch.rsqrt(raw.square().mean() + 1e-6)).half()
    assert torch.equal(data["hidden"][0, 0, 0], expected)


def test_unmodified_cap_and_independent_full_prefixes_including_last_position(inputs):
    model, _, batch, _, _ = inputs
    batch["prompts"][0, 1] = 8
    data, audit = trace.capture(*inputs, n=1)
    assert audit["passed"] and audit["at_cap"] == 5
    assert audit["generated_tokens"] == 960 and audit["empty"] == 0
    assert audit["overall"]["rows"] == 30 and audit["at_stop"]["rows"] == 0
    assert audit["late"]["rows"] == 15
    assert (data["generated"] == 8).all()
    full = [x for cached, _, x in model.calls if not cached]
    assert [x.shape[1] for x in full] == [2, 3, 10, 34, 98, 193]
    for ids in full:
        assert (ids[:, 0] == 7).all() and (ids[:, 1:] == 8).all()


def test_immediate_eos_counts_once_at_scheduled_position_and_no_post_stop(inputs):
    inputs[2]["prompts"][0, 1] = 6
    data, audit = trace.capture(*inputs, n=1)
    assert audit["empty"] == 5 and audit["reference_forwards"] == 1
    assert audit["overall"]["rows"] == audit["at_stop"]["rows"] == 5
    assert (data["generated"][0, :, 0] == 11).all()
    assert (data["generated"][0, :, 1:] == -1).all()


@pytest.mark.parametrize("fault", ["tie", "material", "stop", "drift"])
def test_late_disagreements_are_measured_without_repair(inputs, fault):
    model, _, batch, _, _ = inputs
    batch["prompts"][0, 1] = 8
    model.table[8, 7] = 2.984375
    model.table[8, 10] = 2.96875

    def perturb(h, position):
        if position == 96:
            if fault == "drift":
                h[0, -1, 1] -= 2
            else:
                h[0, -1, 10 if fault == "stop" else 7] = 4 if fault == "material" else 3.015625

    model.perturb = perturb
    data, audit = trace.capture(*inputs, n=1)
    row = audit["by_position"]["96"]
    assert row["rows"] == 5
    assert row["argmax_changes"] == int(fault != "drift")
    assert row["near_ties"] == int(fault in ("tie", "stop"))
    assert row["material_changes"] == int(fault == "material")
    assert row["stop_flips"] == int(fault == "stop")
    assert row["near_tie_stop_flips"] == int(fault == "stop")
    assert row["cross_regret"] == {"drift": 0, "material": 1, "tie": 0.015625, "stop": 0.03125}[fault]
    assert audit["numeric_passed"] == (fault in ("tie", "stop"))
    assert audit["passed"] == (fault == "tie")
    assert data["generated"][0, 0, 96] == {"stop": 10, "drift": 8}.get(fault, 7)
    assert (data["generated"][0, 1:, :] == 8).all()
    json.dumps(audit, allow_nan=False)


@pytest.mark.parametrize("winner", [7, 10])
def test_last_tick_changes_are_retained_and_gated_separately_from_pooled_rate(inputs, winner):
    model, _, batch, _, _ = inputs
    batch["prompts"][0, 1] = 8
    model.table[8, winner] = 2.984375

    def perturb(h, position):
        if position == 191:
            h[:2, -1, winner] = 3.015625

    model.perturb = perturb
    data, audit = trace.capture(*inputs, n=2)
    assert audit["numeric_passed"] and not audit["passed"]
    assert audit["overall"]["argmax_change_rate"] == 2 / 44
    assert audit["late"]["argmax_change_rate"] == 2 / 15
    assert audit["checks"]["argmax_change_rate"] and not audit["checks"]["late_argmax_change_rate"]
    assert audit["by_position"]["191"]["near_ties"] == 2
    assert audit["at_stop"]["rows"] == (7 if winner == 10 else 5)
    assert audit["at_cap"] == (3 if winner == 10 else 5)
    assert data["generated"][0, :, -1].tolist() == [winner, winner, 8, 8, 8]


@pytest.mark.parametrize("problem", ["count", "dev", "shape", "support", "gap", "cap", "training"])
def test_invalid_training_contract_rejected_before_forward(inputs, problem):
    model, layer, batch, support, cfg = inputs
    if problem == "dev":
        del batch["shuffled"]
    if problem == "shape":
        batch["prompts"] = batch["prompts"][:73]
    if problem == "support":
        support[0] = 9
    if problem == "gap":
        batch["prompts"][0, 3] = 3
    if problem == "cap":
        cfg["cap"] = 191
    if problem == "training":
        layer.train()
    with pytest.raises(ValueError):
        trace.capture(*inputs, n=13 if problem == "count" else 1)
    assert not model.calls
