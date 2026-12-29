from copy import deepcopy

import numpy as np
import pytest
import torch
from test_run_v6_thinking_reft import sample
from test_v6_reply_batch_audit import grid

from scripts import v6_thinking_reft_report as report

job = report.job
gpu = report.worker
audit = gpu.native.audit


@pytest.fixture
def run(tmp_path, monkeypatch):
    receipt = sample(tmp_path, monkeypatch)
    manifest = job.manifest(receipt)
    cfg = gpu.settings(job.CFG, manifest)
    train, dev = [gpu.language(tmp_path, manifest, p, cfg) for p in gpu.PARTS]
    out = tmp_path / "out"
    out.mkdir()
    anchor = torch.arange(1024, dtype=torch.float32) / 100
    edit = gpu.PromptEdit("context", 16, cfg["pad"], anchor, 2, cfg["seed"])
    before = audit.model_hash(edit)
    record = {
        "arms": {},
        "positions": {},
        "interaction_rms": {},
        "crosses": 10,
        "alignment": {"train": gpu.alignment(train), "val": gpu.alignment(dev)},
        "trainable": {"write": 2048, "read": 2048, "codes": 10},
        "anchor": audit.hash_tensors([("train_mean", anchor)]),
        "wiring": {"before": before, "pairs": 6, "steps": 8, "initial": 2.3, "final": 1.1},
        "zero": {"greedy_identical": True, "max_logp_error": 0.0},
        "frozen": report.REFERENCE,
    }
    for idx, arm in enumerate(gpu.ARMS):
        with torch.no_grad():
            edit.write.fill_(idx + 0.5)
        torch.save(edit.state_dict(), out / (arm + ".pt"))
        record["arms"][arm] = {
            "trained": audit.model_hash(edit),
            "training": [2.0] * 12,
            "positions": {
                "greedy": 0,
                "teacher": 3168,
                "teacher_positions": 9504,
                "cached": 0,
                "greedy_positions": 0,
                "bypass": 0,
            },
            "swaps": [
                int(gpu.native.base.exchange(66, i, cfg["seed"]).sum()) if arm == "exchange" else 0
                for i in range(1, 13)
            ],
        }
    for name in gpu.OUTPUTS:
        _, values = grid()
        values["generated"][:, :, 1] = 4
        if name == "zero":
            values["logp"][2, 2] += 0.00005
        np.savez(out / (name + ".npz"), **values)
        record["positions"][name] = {
            "greedy": 10,
            "teacher": 45,
            "greedy_positions": 30,
            "teacher_positions": 135,
            "cached": 10,
            "bypass": 55 if name == "zero" else 0,
        }
        record["interaction_rms"][name] = (
            None if name == "zero" else 0.01 if name == "context" else 0.0
        )
    record["outputs"] = {p.name: job.ps.digest(p) for p in out.iterdir()}
    return out, record, receipt


def test_verifies_all_stages_without_a_model(run):
    out, record, receipt = run
    old = deepcopy(record)
    witness = report.verify(out, record, receipt)
    assert witness["unequal_to_first"] == 1 and witness["comparisons"] == 16
    assert old == record


@pytest.mark.parametrize(
    "issue",
    [
        "orders",
        "more",
        "digest",
        "swaps",
        "before",
        "final",
        "step",
        "count",
        "alignment",
        "latent",
        "cached",
        "bypass",
        "position",
        "prefill",
        "extra",
        "nan",
        "effects",
        "loss",
        "post",
        "parity",
        "greedy",
        "model",
        "wrong_shape",
        "anchor",
        "weights",
        "missing",
        "eos",
        "sequence",
        "wrong_disabled_order",
    ],
)
def test_reject_forged_alignment_or_intervention(run, issue):
    root, r, s = run
    arm = r["arms"]["context"]
    if issue == "orders":
        r["alignment"]["train"]["pairs"] += 1
    if issue == "more":
        r["outputs"]["bonus.pt"] = "a" * 64
    if issue == "digest":
        r["outputs"]["context.pt"] = "b" * 64
    if issue == "swaps":
        r["arms"]["exchange"]["swaps"][4] += 1
    if issue == "before":
        r["wiring"]["before"] = "a" * 64
    if issue == "final":
        r["wiring"]["final"] = r["wiring"]["initial"]
    if issue == "step":
        r["wiring"]["steps"] += 1
    if issue == "count":
        r["trainable"]["codes"] += 1
    if issue == "alignment":
        r["alignment"]["val"]["text_and_targets"] = "0" * 64
    if issue == "latent":
        r["anchor"] = "c" * 64
    if issue == "cached":
        r["positions"]["context_at_mean"]["cached"] += 1
    if issue == "bypass":
        r["positions"]["zero"]["bypass"] -= 1
    if issue == "position":
        arm["positions"]["teacher_positions"] -= 1
    if issue == "prefill":
        r["positions"]["context"]["greedy_positions"] += 1
    if issue == "extra":
        r["arms"]["oracle"] = arm
    if issue == "nan":
        arm["training"][0] = float("nan")
    if issue == "effects":
        r["interaction_rms"]["shift"] = float("inf")
    if issue == "loss":
        arm["training"].pop()
    if issue == "post":
        arm["trained"] = r["wiring"]["before"]
    if issue == "parity":
        r["zero"]["max_logp_error"] = 0.000011
    if issue == "greedy":
        r["zero"]["greedy_identical"] = False
    if issue == "model":
        r["frozen"] = "9" * 64
    if issue in {"wrong_shape", "anchor", "weights", "missing"}:
        path = root / "context.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if issue == "wrong_shape":
            saved["write"] = saved["write"].double()
        if issue == "weights":
            saved["write"][0, 0] += 0.1
        if issue == "anchor":
            saved["anchor"][0] += 1
        if issue == "missing":
            del saved["codes"]
        torch.save(saved, path)
        r["outputs"][path.name] = job.ps.digest(path)
    if issue in {"eos", "sequence", "wrong_disabled_order"}:
        path = root / "zero.npz"
        values = dict(np.load(path))
        if issue == "sequence":
            values["generated"][1, 0, 0] = 56
        if issue == "eos":
            values["generated"][0, 1, 1] = 21
        if issue == "wrong_disabled_order":
            values["logp"][0, 0] -= 2.0
        np.savez(path, **values)
        r["outputs"][path.name] = job.ps.digest(path)
    with pytest.raises(ValueError):
        report.verify(root, r, s)


def test_never_rewrites_a_lock(tmp_path, monkeypatch):
    path = tmp_path / "locked"
    path.touch()
    monkeypatch.setattr(job, "PRED", path)
    with pytest.raises(FileExistsError):
        report.freeze("x")
