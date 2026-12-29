from copy import deepcopy
from itertools import product

import numpy as np
import pytest
import torch

from scripts import v6_speech_prompt_report as report


def packet():
    rows = np.repeat(np.arange(3), 5)
    truth = np.tile(np.arange(5), 3)
    names = [*report.READERS, *(k + "_closed" for k in report.READERS)]
    return {
        "rows": rows,
        "permuted": report.aligned.permutation(rows),
        **{k: np.roll(truth, i + 1) for i, k in enumerate(names)},
    }, truth


def test_assignment_covers_each_open_and_closed_reader_and_fixed_donor():
    p, t = packet()
    routes = report.routes(p, t)
    offsets = p["rows"] * 5
    for reader in report.READERS:
        for key in (reader, reader + "_closed"):
            source, indices = routes[key]
            assert source == "transfer"
            assert np.array_equal(indices, offsets + p[key])
    actual = p["wf_gated"]
    for name in ("initial", "shared", "pooled", "uniform", "reverse", "text", "zero"):
        key, index = routes[name]
        assert key == name and np.array_equal(index, offsets + actual)
    assert np.array_equal(routes["oracle"][1], offsets + t)
    assert np.array_equal(routes["permuted"][1], offsets + actual[p["permuted"]])


@pytest.mark.parametrize(
    "defect", ["extra", "missing", "self", "shuffle", "negative", "high", "float"]
)
def test_bad_routes_rejected(defect):
    p, t = packet()
    if defect == "extra":
        p["private"] = p["rows"]
    if defect == "missing":
        del p["wf_gated"]
    if defect == "self":
        p["permuted"] = np.arange(len(t))
    if defect == "shuffle":
        p["permuted"] = np.roll(np.arange(len(t)), 6)
    if defect == "negative":
        t[0] = -1
    if defect == "high":
        p["wf_gated"][0] = 5
    if defect == "float":
        p["mv_small"] = t.astype(float)
    with pytest.raises(ValueError):
        report.routes(p, t)


def predictions():
    return {
        "generated": np.arange(15 * 3).reshape(15, 3).astype(np.int32),
        "lengths": np.tile(np.array([2, 1, 3], np.int32), 5),
        "logp": np.array([[-1, -2, -3, -4, -5]] * 15, dtype=np.float32),
    }


def test_exact_and_tolerance_grid_replay():
    prior = predictions()
    current = deepcopy(prior)
    current["logp"][0, 0] -= 1e-6
    rows = np.repeat(np.arange(3), 5)
    assert report.reproduce(current, prior, rows, rows)["identical"] == 15
    old = np.roll(np.arange(15), 5)
    assert (
        report.reproduce(current, {k: v[old] for k, v in prior.items()}, rows, (rows + 1) % 3)[
            "identical"
        ]
        == 15
    )


@pytest.mark.parametrize(
    "defect",
    [
        "generated",
        "lengths",
        "logp",
        "tie",
        "mismatch",
        "collapsed",
        "badtype",
        "extra",
        "nan",
        "missing",
    ],
)
def test_grid_comparison_requires_same_outcomes(defect):
    prior = predictions()
    current = deepcopy(prior)
    rows = np.repeat(np.arange(3), 5)
    other = rows.copy()
    if defect == "generated":
        current["generated"][-1, -1] -= 1
    if defect == "lengths":
        current["lengths"][2] -= 1
    if defect == "logp":
        current["logp"][0, 0] -= 0.01
    if defect == "tie":
        prior["logp"][1, 1] = -1
        current["logp"][1, 1] = -1.000006
    if defect == "mismatch":
        other[0] = 2
    if defect == "collapsed":
        other[:] = 0
    if defect == "badtype":
        other = other.astype(float)
    if defect == "extra":
        prior["extra"] = rows
    if defect == "nan":
        current["logp"][2, 1] = np.nan
    if defect == "missing":
        prior["lengths"] = prior["lengths"][:-1]
    with pytest.raises(ValueError):
        report.reproduce(current, prior, rows, other)


def consistent_scores():
    def counts(n):
        return {
            "unique": {"empty": 0, "at_limit": 0},
            "script": {k: {"both": n, "free": n} for k in ("a", "b", "c")},
        }

    controls = report.COMPARISONS
    arms = {k: counts(10) for k in controls}
    arms[report.PRIMARY] = counts(14)
    effects = {
        k: {
            "primary": {
                metric: {"delta": 0.06, "interval": [0.01, 0.11]} for metric in ("both", "free")
            }
        }
        for k in controls
    }
    return arms, effects


def test_exploratory_pass_cannot_promote():
    outcome = report.gate(*consistent_scores())
    assert outcome["passed"] and outcome["larger"]
    assert outcome["specificity"] and outcome["initialization"]
    assert not outcome["confirmatory"] and not outcome["promote"]


@pytest.mark.parametrize(
    ("arm", "metric"),
    list(product(["initial", "permuted", "legacy", "reverse", "text", "zero"], ["both", "free"])),
)
def test_both_decoding_and_ranking_must_clear_every_control(arm, metric):
    scores, effects = consistent_scores()
    effects[arm]["primary"][metric]["delta"] = 0.04999
    assert not report.gate(scores, effects)["passed"]


@pytest.mark.parametrize(
    "reason", ["interval", "scripts", "at_limit", "empty", "scale", "initialization", "specificity"]
)
def test_gate_distinguishes_practical_uncertainty_and_control_claims(reason):
    scores, effects = consistent_scores()
    if reason == "interval":
        effects["legacy"]["primary"]["both"]["interval"][0] = 0
    if reason == "scripts":
        for k in ("b", "c"):
            scores["legacy"]["script"][k]["free"] = 14
    if reason in ("at_limit", "empty"):
        scores[report.PRIMARY]["unique"][reason] = 1
    control = {"scale": "mv_speech", "initialization": "pooled", "specificity": "shared"}
    if reason in control:
        effects[control[reason]]["primary"]["free"]["delta"] = 0
    outcome = report.gate(scores, effects)
    assert outcome["passed"] == (reason in control)
    assert outcome["larger"] == (reason in ("initialization", "specificity"))
    if reason in ("initialization", "specificity"):
        assert outcome[reason] is False


def fixture(root):
    cfg = {
        "beta": 4,
        "nll_weight": 0.25,
        "epochs": 2,
        "parameters": 20,
        "shared": 4,
        "examples": {"train": [5, 10]},
        "seed": 20,
    }
    source = torch.randn((5, 8, 4), generator=torch.Generator().manual_seed(108))
    layer = report.gpu.SpeechPrompt(source, "transfer")
    first = report.gpu.table_hash(layer)
    with torch.no_grad():
        layer.delta.fill_(0.22)
    torch.save(layer.export(), root / "transfer.pt")
    np.save(root / "transfer_slots.npy", layer.values().detach().numpy())
    matrix = np.array([[-3, -2, -3, -2], [-1, -3, -1, -3], [-1, -3, -1, -3]], np.float32)
    np.save(root / "transfer_dev.npy", matrix)
    record = {
        "basis": report.gpu.audit.hash_tensors([("source", source)]),
        "dev_pairs": 1,
        "wiring": {"before": first},
        "arms": {
            "transfer": {
                "initial": first,
                "selected": report.gpu.table_hash(layer),
                "slots": report.gpu.audit.hash_tensors([("slots", layer.values())]),
                "parameters": 20,
                "swaps": [0, 0],
                "epoch": 1,
                "greedy_identical": True,
                "validation": report.prior.cost(matrix, 4, 0.25).tolist(),
                "replay_error": 0.0,
                "training": [1.0, 0.5],
            }
        },
    }
    return record, cfg


def test_uses_first_best_including_base(tmp_path):
    record, cfg = fixture(tmp_path)
    report.check_fit(tmp_path, record, cfg, "transfer")


@pytest.mark.parametrize(
    "fault",
    [
        "epoch",
        "swap",
        "anchor",
        "init",
        "trained",
        "objective",
        "replay",
        "names",
        "unexpected",
        "fallback",
    ],
)
def test_fit_rechecks_choice_and_ancestry(tmp_path, fault):
    record, cfg = fixture(tmp_path)
    item = record["arms"]["transfer"]
    if fault == "epoch":
        item["epoch"] = 2
    if fault == "swap":
        item["swaps"] = [0, 1]
    if fault == "anchor":
        record["basis"] = "f" * 64
    if fault == "init":
        item["initial"] = "a" * 64
    if fault == "trained":
        item["selected"] = "b" * 64
    if fault == "objective":
        item["validation"][0] = 0
    if fault == "replay":
        item["replay_error"] = 1.1e-5
    if fault == "names":
        item["parameters"] = 9
    if fault == "unexpected":
        item["training"][0] = np.nan
    if fault == "fallback":
        file = tmp_path / "transfer_dev.npy"
        matrix = np.load(file, allow_pickle=False)
        matrix[:] = matrix[1]
        np.save(file, matrix)
        item["epoch"] = 0
        item["validation"] = report.prior.cost(matrix, 4, 0.25).tolist()
    with pytest.raises(ValueError):
        report.check_fit(tmp_path, record, cfg, "transfer")


def test_templates_reconstruct_under_prior_numbering(tmp_path):
    from shutil import copyfile

    ancestor = report.ancestor()
    original = report.centroid_job.folder(ancestor["job"]) / "grid.npz"
    path = tmp_path / "initial.npz"
    copyfile(original, path)
    record = {"outputs": {"initial.npz": ancestor["outputs"]["grid.npz"]}}
    result = report.replay_grid(tmp_path, record, ancestor)
    assert result == {"identical": 15, "error": 0.0, "rows": [0, 1, 2]}


def test_waits_on_incomplete_donor_set():
    p, t = packet()
    p["permuted"] = p["permuted"][::-1]
    with pytest.raises(ValueError):
        report.routes(p, t)


@pytest.mark.parametrize("fault", ["shape", "type", "hash", "finite", "values"])
def test_verify_materialized_prompt_against_learned_correction(tmp_path, fault):
    record, cfg = fixture(tmp_path)
    slot_path = tmp_path / "transfer_slots.npy"
    slots = np.load(slot_path, allow_pickle=False)
    if fault == "shape":
        slots = slots[:, :1]
    if fault == "type":
        slots = slots.astype(np.float64)
    if fault == "finite":
        slots[0, 0, 0] = np.nan
    if fault == "values":
        slots[0, 0, 0] += 0.01
        record["arms"]["transfer"]["slots"] = report.gpu.audit.hash_tensors(
            [("slots", torch.from_numpy(slots))]
        )
    if fault == "hash":
        record["arms"]["transfer"]["slots"] = "f" * 64
    np.save(slot_path, slots)
    with pytest.raises(ValueError):
        report.check_fit(tmp_path, record, cfg, "transfer")
