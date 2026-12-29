from copy import deepcopy

import numpy as np
import pytest
from test_v6_action_seed_gpu import arrange

from scripts import v6_action_seed_score as score


def fixture():
    refs = [
        "steady progress",
        "amazing news",
        "how disappointing",
        "sorry I missed you",
        "how exciting",
    ]
    groups = [0, 0, 0, 1, 1, 1, 1]
    actors = [0, 0, 0, 1, 1, 2, 2]
    cues = [0, 1, 2, 0, 1, 0, 1]
    correct = [0, 1, 2, 3, 4, 3, 4]
    clips = [
        {
            "script_id": str(g),
            "speaker": a,
            "delivery": score.data.CFG["labels"][c],
            "split": "val",
            "target_reply": refs[i],
        }
        for g, a, c, i in zip(groups, actors, cues, correct, strict=True)
    ]
    panel = {
        "clips": clips,
        "pairs": [(0, 1), (0, 2), (3, 4), (5, 6)],
        "expressive_pairs": [(1, 2)],
    }
    ids = np.array(groups, np.int64)
    truth = np.array(cues, np.int64)
    packet = {
        "rows": ids,
        "oracle": truth,
        "donors": score.data.roll(ids),
        "gated": truth.copy(),
        "wide": np.zeros_like(ids),
    }
    words = np.array([refs[:3] + ["", "?!" + " hi"], refs[3:] + ["foo", "bar", "baz"]])
    model = np.full((5, 5), -3.0, np.float32)
    model[cues, correct] = -0.3
    cut = np.zeros_like(words, dtype=bool)
    return panel, packet, (words, cut, model)


def test_lexical_likelihood_and_unique_language_answers_are_separate():
    panel, packet, grid = fixture()
    result = score.metrics(panel, packet, grid)
    for label, n in (("primary", 4), ("expressive", 1)):
        for k in ("pairs", "both", "free", "direction", "free_direction"):
            assert result["routes"]["gated"][label][k] == n
        assert result["routes"]["swapped_gated"][label]["free"] == 0
        assert result["routes"]["swapped_gated"][label]["both"] == 0
        assert result["routes"]["wide"][label]["same"] == n
    assert result["routes"]["gated"]["clips"]["top"] == 7
    assert result["routes"]["gated"]["clips"]["nearest"] == 7
    assert result["routes"]["gated"]["clips"]["exact"] == 7
    assert result["routes"]["gated"]["scripts"]["0"]["both"] == 2
    assert result["routes"]["gated"]["scripts"]["1"]["both"] == 2
    assert result["routes"]["gated"]["clips"]["recognized"] == 7
    assert result["routes"]["wide"]["clips"]["recognized"] == 3
    assert result["language"]["targets"] == 5 and result["language"]["pairs"] == 4
    assert result["language"]["both"] == 4 and result["language"]["free"] == 4
    assert result["grid"] == {"empty": 1, "truncated": 0, "responses": 10}


def test_group_swap_scores_each_side_even_when_anchor_repeats():
    p, r, g = fixture()
    g[0][0, 2] = g[0][0, 0]
    g[1][0, 2] = True
    g[2][2, 0] = g[2][2, 2] + 0.2
    hit = score.metrics(p, r, g)
    a = hit["routes"]["gated"]
    assert a["primary"]["free"] == 3 and a["primary"]["same"] == 1
    assert a["primary"]["both"] == 3 and a["primary"]["direction"] == 4
    assert a["clips"]["truncated"] == 1 and a["clips"]["nearest"] == 6
    assert hit["grid"]["truncated"] == 1


def test_no_breaking_exact_ties_or_margin_ties():
    p, r, g = fixture()
    g[0][:] = "same"
    g[2][:] = -1.0
    g[2][1, 1] += 0.0000001
    rows = score.metrics(p, r, g)["routes"]["gated"]
    assert rows["primary"]["both"] == 0 and rows["primary"]["direction"] == 0
    assert rows["primary"]["free"] == 0 and rows["primary"]["free_direction"] == 0
    assert rows["primary"]["same"] == 4 and rows["clips"]["top"] == 0


@pytest.mark.parametrize(
    "issue",
    [
        "actor",
        "pair",
        "extra",
        "aliased",
        "oracle",
        "gated",
        "donors",
        "wide",
        "counts",
        "split",
        "cross",
        "nonfinite",
        "length",
        "duplicate",
    ],
)
def test_damaged_prompt_or_recording_join_fails(issue):
    p, r, g = fixture()
    if issue == "actor":
        p["clips"][0]["speaker"] = 5
    if issue == "pair":
        p["pairs"][-1] = (0, 0)
    if issue == "extra":
        r["voice"] = r["wide"]
    if issue == "aliased":
        p["clips"][1]["target_reply"] = p["clips"][0]["target_reply"]
    if issue == "oracle":
        r["oracle"][0] = 3
    if issue == "gated":
        r["gated"][1] = -1
    if issue == "donors":
        r["donors"] = np.arange(7)
    if issue == "wide":
        r["wide"] = r["wide"].astype(float)
    if issue == "counts":
        r["rows"] = r["rows"][:-1]
    if issue == "split":
        p["clips"][1]["split"] = "test"
    if issue == "cross":
        p["pairs"][0] = (0, 4)
    if issue == "nonfinite":
        g[2][2, 0] = np.nan
    if issue == "length":
        g = (g[0], g[1][:1], g[2])
    if issue == "duplicate":
        p["pairs"].append(p["pairs"][1])
    with pytest.raises(ValueError):
        score.metrics(p, r, g)


def gate_fixture():
    p, r, g = fixture()
    g[0][0, 3] = "okay"
    rows = score.metrics(p, r, g)
    win = rows["routes"]["gated"]
    lose = rows["routes"]["wide"]
    trial = {name: deepcopy(rows) for name in score.worker.OUTPUTS}
    for arm in trial:
        if arm != "action":
            trial[arm]["routes"]["gated"] = deepcopy(lose)
    assert win["primary"]["free"] > lose["primary"]["free"]
    return trial


@pytest.mark.parametrize(
    "issue",
    ["empty", "truncated", "same_both", "same_free", "script", "exchange", "swapped", "permuted"],
)
def test_decision_requires_both_measures_against_every_control(issue):
    t = gate_fixture()
    assert score.gate(t)["passed"]
    item = t["action"]
    if issue in ("empty", "truncated"):
        item["grid"][issue] = 1
    if issue.startswith("same"):
        k = issue.split("_")[-1]
        t["gaussian"]["routes"]["gated"]["primary"][k] = item["routes"]["gated"]["primary"][k]
    if issue == "script":
        t["rotated"]["routes"]["gated"]["scripts"]["1"]["free"] = 3
    if issue == "exchange":
        t[issue]["routes"]["gated"] = item["routes"]["gated"]
    if issue in ("swapped", "permuted"):
        item["routes"][issue + "_gated"] = item["routes"]["gated"]
    assert not score.gate(t)["passed"]


@pytest.fixture(scope="module")
def completed(tmp_path_factory):
    root = tmp_path_factory.mktemp("seed")
    model, c, s = arrange(root)
    out = root / "finished"
    out.mkdir()
    record = score.worker.experiment(model, c, s, root, out)
    record["outputs"] = {p.name: score.ps.digest(p) for p in out.iterdir()}
    return out, record, c, s


def test_restore_all_validation_artifacts(completed):
    score.audit(*completed)


@pytest.mark.parametrize(
    "issue",
    [
        "hash",
        "missing",
        "extra",
        "swaps",
        "epoch",
        "start",
        "loss",
        "replay",
        "greedy",
        "width",
        "rms",
        "reset",
        "cross",
        "finite",
    ],
)
def test_detect_modified_receipts(issue, completed):
    root, r, c, s = deepcopy(completed)
    arm = r["arms"]["action"]
    if issue == "hash":
        r["outputs"]["rotated.pt"] = "changed"
    if issue == "missing":
        del r["outputs"]["zero.npz"]
    if issue == "extra":
        r["outputs"]["held.npz"] = "fake"
    if issue == "swaps":
        arm["swaps"][0] = 1
    if issue == "epoch":
        arm["epoch"] = 70
    if issue == "start":
        r["arms"]["exchange"]["initial"] = "changed"
    if issue == "loss":
        arm["validation"][1] += 0.1
    if issue == "replay":
        arm["replay_error"] = 0.1
    if issue == "greedy":
        arm["greedy_identical"] = False
    if issue == "width":
        arm["parameters"] += 1
    if issue == "rms":
        arm["rms"] += 1.0
    if issue == "reset":
        r["wiring"]["reset"] = False
    if issue == "cross":
        r["crosses"] = 9
    if issue == "finite":
        arm["training"][0] = float("inf")
    with pytest.raises(ValueError):
        score.audit(root, r, c, s)


@pytest.mark.parametrize(
    "issue",
    [
        "positive",
        "nans",
        "ordinary",
        "partial",
        "too_long",
        "zero",
        "dropped",
        "wrong_width",
        "dtype",
    ],
)
def test_altered_output_arrays_rejected(issue):
    ids = np.full((2, 5, 4), 3, np.int32)
    ids[:, :, 1:] = 0
    n = np.ones((2, 5), np.int32)
    p = np.full((5, 9), -2.0, np.float32)
    a = {"generated": ids, "lengths": n, "logp": p}
    cfg = {"pad": 0, "stops": [3, 0], "max_new_tokens": 4, "examples": {"val": [9, 16]}}
    score.validate_grid(a, cfg, True)
    if issue == "positive":
        p[4, 3] = 1.0
    if issue == "nans":
        p[0, 0] = np.nan
    if issue == "ordinary":
        ids[0, 2, 0] = 7
    if issue == "partial":
        n[0, 2] = 2
    if issue == "too_long":
        n[1, 0] = 5
    if issue == "zero":
        p[1, 7] = -0.25
    if issue == "dropped":
        del a["logp"]
    if issue == "wrong_width":
        a["logp"] = p[:, :8]
    if issue == "dtype":
        a["generated"] = ids.astype(float)
    with pytest.raises(ValueError):
        score.validate_grid(a, cfg, True)
