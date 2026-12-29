import numpy as np
import pytest
import torch

from scripts import v6_tone_report as report


def fake_panel():
    targets = np.array(
        [[[3, 7, 28, -1], [5, 28, -1, -1], [6, 28, -1, -1], [4, 7, 1, 28]]] * 2, dtype=np.int64
    )
    generated = np.broadcast_to(targets[:, :1], targets.shape).copy()
    scores = np.where(targets[:, None] == -1, 0, -1).astype(np.float32).repeat(4, axis=1)
    return {"token_logp": scores, "generated": generated}, targets


def test_column_unpermutation_restores_only_the_answer_axis():
    output, targets = fake_panel()
    columns = np.array([[3, 1, 2, 0], [2, 0, 1, 3]])
    rows = np.arange(2)[:, None]
    scores = (
        output["token_logp"]
        + np.arange(4)[None, None, :, None]
        + np.arange(4)[None, :, None, None] * 10
    )
    scrambled = scores.transpose(0, 2, 1, 3)[rows, columns].transpose(0, 2, 1, 3)
    fixed, answers = report.canonical({"context": scrambled}, targets[rows, columns], columns)
    np.testing.assert_array_equal(answers, targets)
    np.testing.assert_array_equal(fixed["context"], scores)


def test_stopped_generation_and_unfinished_cap():
    pack, target = fake_panel()
    assert report.panel(pack, target, "zero", [28, 27], 29) == 6
    assert report.panel(pack, target, "context", [28, 27], 29) == 24
    pack["generated"][0, 2] = [1, 2, 3, 4]
    assert report.panel(pack, target, "context", [28, 27], 29) == 25
    pack["generated"][0, 2] = [27, -1, -1, -1]
    assert report.panel(pack, target, "context", [28, 27], 29) == 22


@pytest.mark.parametrize(
    "bad",
    [
        "nan",
        "shape",
        "extra",
        "padding",
        "positive",
        "wrong_zero",
        "early",
        "partial",
        "post",
        "low",
        "outside",
        "dtype",
        "gap",
        "empty",
        "mixed_zero",
    ],
)
def test_reject_invalid_prediction_payloads(bad):
    pack, target = fake_panel()
    lp = pack["token_logp"]
    ids = pack["generated"]
    if bad == "nan":
        lp[1, 1, 3, 0] = np.nan
    if bad == "shape":
        pack["generated"] = ids.transpose(0, 2, 1)[:, :, :2]
    if bad == "extra":
        pack["local"] = np.array([1])
    if bad == "padding":
        lp[:, :, 1, 2] = -2
    if bad == "positive":
        lp[0, :, 3, 1] = 0.02
    if bad == "wrong_zero":
        lp[0, 2, 1, 0] = -4
    if bad == "early":
        ids[0, :, 0] = 27
    if bad == "partial":
        ids[1, :, 2] = 4
    if bad == "post":
        ids[0, :, 3] = 3
    if bad == "low":
        ids[1, :, 0] = -3
    if bad == "outside":
        ids[0, :, 0] = 29
    if bad == "dtype":
        pack["token_logp"] = lp.astype(np.float64)
    if bad == "gap":
        ids[1, :, 1] = -1
    if bad == "empty":
        ids[0] = -1
    if bad == "mixed_zero":
        ids[1, 2, 0] = 2
    with pytest.raises(ValueError):
        report.panel(pack, target, "zero", [28, 27], 29)


def test_record_requires_identical_cpu_initial_and_new_state(tmp_path):
    cfg = report.CFG["intervention"]
    arm = "context"
    init = report.worker.ToneReadout(cfg["width"], cfg["rank"], cfg["size"], cfg["initial_seed"])
    first = report.worker.audit.model_hash(init)
    with torch.no_grad():
        init.B.fill_(0.12)
    last = report.worker.audit.model_hash(init)
    checkpoint = tmp_path / "context.pt"
    torch.save(init.state_dict(), checkpoint)
    meta = {
        "initial": first,
        "final": last,
        "replay": True,
        "weight": 1.25,
        "loss": [3.0] * 12,
        "peak_grad": 0.5,
        "seconds": 5.25,
        "steps": 816,
        "seen": 3252,
    }
    report.checkpoint(checkpoint, meta, arm, first, 271)
    for key, other in (
        ("initial", last),
        ("final", first),
        ("final", "0" * 64),
        ("loss", [float("nan")] * 12),
        ("seen", 2000),
        ("loss", [1]),
        ("steps", 270),
        ("weight", 0),
        ("seconds", float("inf")),
        ("replay", False),
    ):
        with pytest.raises(ValueError):
            report.checkpoint(checkpoint, meta | {key: other}, arm, first, 271)


def test_cache_bytes_include_positions_and_all_four_answer_lengths():
    cap, width, size = 192, 1024, 4096
    tokens, queries = 389, 2
    row = {
        "cache_bytes": (2 * (width + size) + 20) * tokens + cap * 8 * 4 * queries,
        "queries": queries,
        "tokens": tokens,
        "seconds": 2,
        "max_error": 1e-5,
    }
    report.cache_check(row, tokens, queries, cap)
    for key, other in (
        ("tokens", 388),
        ("queries", 3),
        ("seconds", 0),
        ("max_error", 1.1e-4),
        ("cache_bytes", 0),
    ):
        with pytest.raises(ValueError):
            report.cache_check(row | {key: other}, tokens, queries, cap)


def test_scoring_cannot_reconstruct_labels_without_a_committed_seal(monkeypatch, tmp_path):
    monkeypatch.setattr(report.job, "PRED", tmp_path / "missing.json")
    monkeypatch.setattr(report, "alignment", lambda *args: pytest.fail("unblinded"))
    with pytest.raises((ValueError, FileNotFoundError)):
        report.score()
