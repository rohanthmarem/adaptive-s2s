import math

import numpy as np
import pytest

from scripts import v6_adaptation_score as score


def test_actor_bootstrap_weights_domains_equally_and_within_domain_by_clip():
    strata = score.Resampling(
        ["cremad"] * 4 + ["ravdess"] * 2, ["a", "a", "a", "b", "a", "b"], draws=400
    )
    r = strata.summarize(np.array([1.0, 1, 1, 0, 0, 0]))
    assert r["mean"] == 0.375
    assert r["by_domain"] == {"cremad": 0.75, "ravdess": 0.0}
    assert r["actors"] == 4
    assert r["n"] == 6
    assert r["ci"] == [0.0, 0.5]
    assert r["empty"] == 0


def test_missing_ratings_keep_denominators_outside_eligible_strata():
    strata = score.Resampling(
        ["cremad", "cremad", "ravdess"], ["a", "b", "a"], draws=100
    )
    r = strata.summarize(np.array([np.nan, 0.5, np.nan]))
    assert r["mean"] == 0.5 and r["n"] == r["actors"] == 1
    assert r["by_domain"] == {"cremad": 0.5}
    assert r["ci"] == [0.5, 0.5]
    assert 0 < r["empty"] < 50
    for bad in [np.array([np.nan] * 3), np.array([1, np.inf, 2]), np.array([1, 2])]:
        with pytest.raises(ValueError):
            strata.summarize(bad)


def test_seed_mean_pairs_utterances_before_resampling():
    a, b = (
        {"loss": np.array([1.0, 2.0, np.nan])},
        {"loss": np.array([2.0, 1.0, np.nan])},
    )
    x = score.aggregate([a, b])
    np.testing.assert_allclose(x["loss"], [1.5, 1.5, np.nan])
    np.testing.assert_allclose(score.difference(x, a)["loss"], [0.5, -0.5, np.nan])
    bad = {"loss": np.array([2.0, np.nan, 1.0])}
    with pytest.raises(ValueError):
        score.aggregate([a, bad])
    with pytest.raises(ValueError):
        score.difference(a, bad)
    with pytest.raises(ValueError):
        score.difference(a, {"other": b["loss"]})


def test_membership_rejects_a_nonpaired_or_tied_late_selection():
    spec = {
        "selected": 1,
        "grid": [{"epoch": 0, "loss": 1.5}, {"epoch": 1, "loss": 1.0}],
    }
    score.verify_epoch(spec, 1)
    for row in [
        spec | {"selected": 0},
        spec | {"grid": [spec["grid"][1]] * 2},
        spec | {"grid": [{"epoch": 0, "loss": 1.0}, {"epoch": 1, "loss": 1.0}]},
        spec | {"grid": [spec["grid"][0], {"epoch": 1, "loss": math.nan}]},
    ]:
        with pytest.raises(ValueError):
            score.verify_epoch(row, 1)


def test_primary_smoothed_reference_never_masquerades_as_listener_votes():
    from scripts.v6_rav_ratings_score import Votes

    rows = [
        {
            "id": "c",
            "speaker": "a",
            "split": "test",
            "corpus": "cremad",
            "label_idx": 0,
            "soft_target": [0.25, 0, 0, 0, 0.75, 0, 0, 0],
        },
        {
            "id": "r",
            "speaker": "b",
            "split": "test",
            "corpus": "ravdess",
            "label_idx": 0,
            "soft_target": [0.93] + [0.01] * 7,
        },
    ]
    votes = {
        "validity": Votes([[1] * 6 + [2] * 2 + [None] * 2]),
        "Time1": Votes([[None]]),
        "Time2": Votes([[0]]),
    }
    raw = np.zeros((2, 8))
    live = np.zeros((2, 8))
    live[0, 4] = live[1, 1] = 2.0
    result = score.measures(rows, votes, raw, live)
    a = math.log(math.exp(2) + 7)
    np.testing.assert_allclose(result["legacy_ce"], [a - 1.5, a - 0.02])
    np.testing.assert_allclose(result["listener_ce"], [a - 1.5, a - 1.5])
    np.testing.assert_allclose(result["majority"], [1, 1])
    np.testing.assert_allclose(result["neutral_fp"], [0, np.nan])
    np.testing.assert_allclose(result["actor"], [0, 0])
    np.testing.assert_allclose(result["actor_raw"], [1, 1])
    np.testing.assert_allclose(result["Time1_ce"], [np.nan, np.nan])
    np.testing.assert_allclose(result["Time2_ce"], [np.nan, a])
    with pytest.raises(ValueError):
        score.measures(rows, votes, raw, live[:1])
    rows[1]["soft_target"] = [0.01, 0.93] + [0.01] * 6
    with pytest.raises(ValueError):
        score.measures(rows, votes, raw, live)


def test_readout_and_body_runs_cannot_drop_or_substitute_a_seed():
    arms = score.arms()
    assert len(arms) == 21
    assert len(set(arms)) == len(arms)
    assert len(set(score.contrasts())) == len(score.contrasts())
    keys = set(score.families())
    assert (
        ("wide.all", "continued.all") in score.contrasts()
        and ("wide.all", "wide.readout") in score.contrasts()
        and ("wide.all", "wide") in score.contrasts()
    )
    assert all(a in keys and b in keys for a, b in score.contrasts())
    assert list(score.families()["wide.all"]) == ["wide.all.32677", "wide.all.51701"]
    data = {k: np.ones((2, 8)) for k in score.columns()}
    score.verify_shapes(data, 2)
    without_seed = dict(data)
    without_seed.pop("wide.all.51701.actor")
    with pytest.raises(ValueError):
        score.verify_shapes(without_seed, 2)
    with pytest.raises(ValueError):
        score.verify_shapes(data | {"wide.readout.32677.live": np.ones((2, 7))}, 2)
    with pytest.raises(ValueError):
        score.verify_shapes(
            data | {"joint.all.32677.live": np.zeros((2, 8)) + np.inf}, 2
        )


def test_selected_weights_require_the_correct_trial_and_unmodified_model(
    tmp_path, monkeypatch
):
    import json
    from pathlib import Path

    from scripts.v6_cache import digest

    root = tmp_path / ("f" * 32)
    root.mkdir()
    monkeypatch.setattr(score, "ROOT", tmp_path)
    monkeypatch.setattr(score, "FOLDER", tmp_path)
    files = {
        score.PLAN.name: digest(score.PLAN),
        "v6_adaptation_gpu.py": digest(Path("scripts/v6_adaptation_gpu.py")),
        "streaming_affect.py": digest(Path("src/adaptive_s2s/streaming_affect.py")),
    }
    parents = {}
    for arm in score.NAMES:
        p = tmp_path / score.SPEC["initial"].format(model=arm)
        p.write_text(arm)
        parents[arm] = {"lock": digest(p), "weights": arm}
        files[arm + ".pt"] = arm
    submitted = {
        "code": digest(Path("scripts/run_v6_adaptation.py")),
        "files": files,
        "job": root.name,
        "parents": parents,
        "counts": {"train": 5778, "validation": 1328},
    }
    request = root / "request.json"
    request.write_text(json.dumps(submitted))
    outputs = {"job": root.name, "request": digest(request), "runs": {}}
    released = {}
    for key in score.arms():
        if "." not in key:
            continue
        p = root / "release" / key / "encoder.pt"
        p.parent.mkdir(parents=True)
        p.write_text(key)
        outputs["runs"][key] = {
            "grid": [{"epoch": n, "loss": float(n)} for n in range(9)],
            "selected": 0,
            "permutations": key.split(".")[-1],
        }
        released[key] = outputs["runs"][key] | {
            "deployed": digest(p),
            "replay_max_abs": 0.0,
        }
    receipt = root / "receipt.json"
    receipt.write_text(json.dumps(outputs))
    lock = outputs | {
        "runs": released,
        "plan": digest(score.PLAN),
        "counts": submitted["counts"],
        "receipt": digest(receipt),
        "sources": files,
        "parents": parents,
        "runner": submitted["code"],
    }
    monkeypatch.setattr(score.ratings, "committed", lambda _: lock)
    path = score.pinned("wide", "all", 32677)
    assert path.read_text() == "wide.all.32677"
    with pytest.raises(ValueError):
        score.pinned("continued", "all", 51702)
    path.write_text("continued.all.32677")
    with pytest.raises(ValueError):
        score.pinned("wide", "all", 32677)
    lock["runs"]["wide.readout.51701"]["selected"] = 1
    with pytest.raises(ValueError):
        score.pinned("continued", "all", 32677)


def test_bootstrap_matches_independent_slow_resample():
    domain = np.asarray(["cremad"] * 5 + ["ravdess"] * 5)
    actor = np.array(list("aabbcaabcc"))
    data = np.array([0.5, 0.2, 0.4, 0.1, 0.3, 0.6, 0.5, 0.6, 0.9, 0.4])
    n = 100
    rng = np.random.default_rng(score.ANALYSIS["seed"])
    per_domain = []
    for name in ("cremad", "ravdess"):
        rows = domain == name
        per_domain.append(
            [
                np.concatenate([data[rows & (actor == a)] for a in group]).mean()
                for group in rng.choice(list("abc"), size=(n, 3))
            ]
        )
    measured = score.Resampling(domain, actor, draws=n).summarize(data)
    np.testing.assert_allclose(
        measured["ci"], np.quantile(np.mean(per_domain, axis=0), [0.025, 0.975])
    )


def test_report_preserves_both_seeds_and_each_rating_population(tmp_path, monkeypatch):
    import json

    rows = [
        {
            "id": "c",
            "speaker": "a",
            "split": "test",
            "corpus": "cremad",
            "label_idx": 0,
            "soft_target": [0.25, 0, 0, 0, 0.75, 0, 0, 0],
        },
        {
            "id": "r",
            "speaker": "b",
            "split": "test",
            "corpus": "ravdess",
            "label_idx": 0,
            "soft_target": [0.93] + [0.01] * 7,
        },
    ]
    listener = score.listeners
    votes = {
        "validity": listener.Votes([[1] * 6 + [0] * 2 + [None] * 2]),
        "Time1": listener.Votes([[0]]),
        "Time2": listener.Votes([[1]]),
    }
    samples = {k: np.zeros((2, 8)) for k in score.columns()}
    x = samples["wide.all.32677.live"]
    x[0, 4] = x[1, 1] = 2.0
    config = json.loads(score.CONFIG.read_bytes())
    monkeypatch.setattr(score, "FORECAST", score.CONFIG)
    monkeypatch.setattr(score, "REPORT", tmp_path / "report.json")
    monkeypatch.setattr(score.ratings, "LOCK", score.CONFIG)
    monkeypatch.setattr(score.ratings, "META", score.CONFIG)
    monkeypatch.setattr(score.ratings, "committed", lambda path: config)
    monkeypatch.setattr(listener, "held", lambda: rows)
    monkeypatch.setattr(
        listener, "judgments", lambda items: (votes, {"validity": 0, "retest": 0})
    )
    monkeypatch.setattr(score, "read", lambda items: samples)
    score.report()
    receipt = json.loads(score.REPORT.read_bytes())
    primary = receipt["paired"]["wide.all-continued.all"]
    assert primary["majority"]["mean"] == 0.5
    assert receipt["replications"][0]["majority"]["mean"] == 1
    assert receipt["replications"][1]["majority"]["mean"] == 0
    assert primary["legacy_ce"]["mean"] > primary["listener_ce"]["mean"]
    assert len(receipt["trials"]) == 16
    assert receipt["arms"]["wide.all"]["Time1_ce"]["n"] == 1
    assert receipt["arms"]["wide.all"]["neutral_fp"]["actors"] == 1
    assert len(receipt["arms"]) == 13
    monkeypatch.setattr(
        listener, "judgments", lambda items: (votes, {"validity": 1, "retest": 0})
    )
    with pytest.raises(ValueError):
        score.report()
