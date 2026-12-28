from copy import deepcopy

import numpy as np
import pytest
import torch
from test_reply_lora import toy
from test_v6_reply import synthetic_inputs
from torch import nn
from torch.nn import functional as F

from scripts import run_v6_reply_lora as runner
from scripts import v6_decoder_scale as scale
from scripts import v6_reply_corpus as data
from scripts import v6_reply_lora_gpu as worker
from scripts import v6_reply_reduction as audit


def capture(modified=0, drift=0.0, skip=False):
    head = nn.Identity()
    answers = torch.tensor([[1, 2, 0], [2, 1, 3], [1, 2, 0], [2, 1, 3]])
    rows = (answers != 0).nonzero(as_tuple=True)[0]
    targets = answers[answers != 0]
    torch.manual_seed(1)
    logits = torch.randn(10, 4)
    logits[2, 2] += modified

    def observed():
        tensors = [head(x) for x in logits.split(3)]
        loss = F.cross_entropy(torch.cat(tensors), targets, reduction="none")
        scores = -torch.zeros(4).index_add(0, rows, loss) / (answers != 0).sum(1)
        scores[1] += drift
        if skip:
            head(logits[:1])
        return scores

    result = audit.trace(head, answers, 0, observed)
    assert not head._forward_hooks
    return result


def test_preserve_original_instrument_discrepancies_and_reject_hidden_forward_changes():
    first = capture()
    info = audit.compare(first, capture(drift=1e-6), "disabled")
    assert not info["legacy_exact"]
    assert info["changed"] == 1 and info["max_abs"] > 0
    assert info["canonical_exact"] and info["logits_exact"]
    assert info["tokens"] == 10 and info["answers"] == 4
    assert info["rank_changes"] == 0
    same = audit.compare(first, capture(), "zero")
    assert same["legacy_exact"]
    with pytest.raises(ValueError, match="logits"):
        audit.compare(first, capture(modified=0.01), "disabled")
    with pytest.raises(ValueError, match="reduction"):
        capture(drift=0.005)
    with pytest.raises(ValueError):
        capture(skip=True)


def test_identical_answer_totals_cannot_mask_changed_individual_token_logits():
    head = nn.Identity()
    labels = torch.tensor([[1], [1]])

    def sample(logits):
        def score():
            return -F.cross_entropy(head(logits), labels[:, 0], reduction="none")

        return audit.trace(head, labels, 0, score)

    logits = torch.tensor([[2.0, 1.0, 4.0], [2.0, 1.0, 4.0]])
    first = sample(logits)
    other = sample(logits + 2)
    assert torch.equal(first.raw, other.raw)
    with pytest.raises(ValueError, match="logits"):
        audit.compare(first, other, "zero")
    near = audit.trace(
        head,
        labels,
        0,
        lambda: (
            -F.cross_entropy(head(logits), labels[:, 0], reduction="none")
            + torch.tensor([2e-7, 0.0])
        ),
    )
    with pytest.raises(ValueError, match="rank"):
        audit.compare(first, near, "disabled")


def test_record_binds_name_dtype_shape_and_all_bytes():
    m = nn.Linear(6, 2)
    original = audit.model_hash(m)
    assert original == audit.model_hash(deepcopy(m))
    with torch.no_grad():
        m.weight[1, -1] += 1
    assert original != audit.model_hash(m)
    assert original != audit.model_hash(m.half())
    a = torch.tensor([0.0, 1.0])
    assert audit.hash_tensors([("x", a)]) != audit.hash_tensors([("y", a)])
    assert audit.hash_tensors([("x", a)]) != audit.hash_tensors([("x", a.unsqueeze(0))])
    assert audit.hash_tensors([("x", a)]) != audit.hash_tensors([("x", a.view(torch.int32))])
    assert len(audit.hash_tensors([("x", a[:0]), ("s", torch.tensor(False))])) == 64


def test_reduction_identity_rejects_missing_and_malformed_columns_and_removes_hooks():
    head = nn.Identity()
    labels = torch.tensor([[2], [1]])
    for labels_bad in [
        labels * 0,
        labels.flatten(),
        labels.float(),
        torch.tensor([[1, 0, 2], [2, 1, 0]]),
    ]:
        with pytest.raises(ValueError):
            audit.trace(head, labels_bad, 0, lambda: torch.ones(2))
    with pytest.raises(ValueError):
        audit.trace(head, labels, 0, lambda: torch.ones(2))
    with pytest.raises(RuntimeError, match="test"):
        audit.trace(head, labels, 0, lambda: (_ for _ in ()).throw(RuntimeError("test")))
    assert not head._forward_hooks


def test_experiment_checks_every_token_before_fit_and_retains_disabled_replay(tmp_path):
    model = toy()
    initial = audit.model_hash(model)
    plan = deepcopy(data.PLAN)
    plan["frozen"].update(
        embedding_dimension=32, projector_hidden=16, pad=0, audio_start_pad_end=[14, 15, 16]
    )
    plan["training"].update(
        epochs=1, lr=0.003, batch_pairs=1, micro_pairs=1, wiring={"pairs": 1, "steps": 5}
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
    w = record["wiring"]
    assert w["exact_disable"] and w["legacy_exact"]
    assert w["body"] == initial == record["body_after"] == audit.model_hash(model)
    assert w["checks"]["disabled"]["tokens"] >= 4
    assert w["checks"]["disabled"]["tokens"] == w["checks"]["zero"]["tokens"]
    assert w["checks"]["zero"]["score_sha256"] == w["checks"]["disabled"]["score_sha256"]
    assert len(list(directory.iterdir())) == 14
    audit.verify(record, 1)
    for k, v in (
        ("legacy_exact", False),
        ("max_abs", np.nan),
        ("rank_changes", 1),
        ("tokens", 3),
        ("logits_exact", False),
    ):
        bad = deepcopy(record)
        bad["wiring"]["checks"]["zero"][k] = v
        with pytest.raises(ValueError):
            audit.verify(bad, 1)
    for k in ("logits_sha256", "token_sha256", "score_sha256"):
        bad = deepcopy(record)
        bad["wiring"]["checks"]["disabled"][k] = "4" * 64
        with pytest.raises(ValueError):
            audit.verify(bad, 1)
    with pytest.raises(ValueError):
        audit.verify(record | {"body_after": "0" * 64}, 1)
    with pytest.raises(ValueError):
        audit.verify(record, 2)


def test_registered_worker_has_unchanged_fit_and_held_loop():
    assert (
        runner.reduction_sources()["original_worker"] == runner.CLOCK["inputs"][str(runner.TRAINER)]
    )
    assert "v6_reply_reduction.py" in runner.files(scale.base())


def test_a_changed_legacy_reduction_is_always_exploratory():
    from scripts import v6_reply_lora_report as report

    for study in ("small", "large"):
        status = report.disposition(study, {"passed": True}, 10, False)
        assert status["exploratory"]
        assert not status["passed"] and not status["promote"]
        assert not status["legacy_wiring_exact"]
