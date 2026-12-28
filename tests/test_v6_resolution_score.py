import numpy as np
import pytest

from scripts import v6_resolution_score as score


def example():
    return [
        (a, t, y, variant)
        for a in range(1, 7)
        for t in (1, 2, 20)
        for y in range(5)
        for variant in (["", "b"] if a == 1 and y == 2 else [""])
    ]


def test_matched_words_all_takes_no_improvisation():
    data = example()
    l, r = score.same_line(data)
    assert len(l) == len(r) == 6 * 2 * 10 + 2 * 4
    assert len(set(zip(l, r, strict=True))) == len(l)
    for i, j in zip(l, r, strict=True):
        assert (
            i < j and data[i][:2] == data[j][:2] and data[i][1] != 20 and data[i][2] != data[j][2]
        )


def test_chance_assignment_and_both_exact():
    rows = example()
    y = np.array([r[2] for r in rows])
    good = np.eye(5)[y]
    tie = np.full_like(good, 0.2)
    metrics, per_actor = score.summarize(rows, np.stack([good, tie]))
    assert metrics["WA"] == pytest.approx((1 + (y == 0).mean()) / 2)
    assert metrics["same_words"]["both_correct"] == 0.5
    assert metrics["same_words"]["assignment"] == 0.75
    assert len(per_actor) == 6
    assert metrics["actor_macro_WA"] == pytest.approx(float(per_actor.mean()))
    assert metrics["actor_macro_WA"] != metrics["WA"]
    assert score.summarize(rows, good[None])[0]["WF1"] == 1.0


def test_paired_uncertainty_resamples_actors_once_per_draw():
    a = np.full(6, 0.8)
    b = np.full(6, 0.75)
    weights = np.random.default_rng(23).integers(0, 6, size=(250, 6))
    r = score.compare(a, b, weights)
    assert r["delta_pp"] == pytest.approx(5)
    assert r["interval_pp"] == pytest.approx([5, 5])
    assert r["p"] == pytest.approx(2 / 64)
    assert r["actors_won"] == 6
    assert score.compare(a, a, weights)["p"] == 1
    assert score.compare(b, a, weights)["delta_pp"] == pytest.approx(-5)
    with pytest.raises(ValueError):
        score.compare(a, b[:-1], weights)


def test_all_barriers_are_required():
    baseline = {"interval_pp": [0.1, 7.0], "delta_pp": 7.2, "p": 0.03125}
    names = ("guided_medium232", "wide", "continued", "mean", "shuffled")
    rows = {k: baseline.copy() for k in names}
    assert score.passes(rows)
    for key, value in (("interval_pp", [0, 3]), ("delta_pp", 0.7)):
        for name in names:
            broken = {**rows, name: {**baseline, key: value}}
            assert not score.passes(broken)
    assert not score.passes({**rows, "wide": {**baseline, "p": 0.0625}})
    assert not score.passes({**rows, "wide": {**baseline, "delta_pp": 4.9}})
    assert not score.passes({**rows, "continued": {**baseline, "delta_pp": 1.999}})


def test_commit_replay_rejects_a_changed_feature_bank(monkeypatch, tmp_path):
    import json

    from scripts import run_v6_resolution as job
    from scripts import v6_language_fit as fit
    from scripts import v6_resolution_aesdd as speech
    from scripts import v6_resolution_bank as bank
    from scripts import v6_resolution_probe as probe
    from scripts.v6_cache import save

    rows = example()
    check = tmp_path / "panel.json"
    check.write_text('{"identities":"synthetic"}')
    monkeypatch.setattr(speech, "PANEL", check)
    monkeypatch.setattr(speech, "ROOT", tmp_path)
    monkeypatch.setattr(speech, "verified", lambda: rows)
    monkeypatch.setattr(job, "LOCK", check)
    monkeypatch.setattr(probe, "PRED", tmp_path / "predicted.json")
    monkeypatch.setattr(probe, "committed", lambda path: json.loads(path.read_bytes()))
    monkeypatch.setattr(bank, "experiment", lambda arm: {"arm": arm})
    monkeypatch.setattr(bank, "keys", lambda: list(range(len(rows))))
    monkeypatch.setattr(fit, "RECIPE", {**fit.RECIPE, "epochs": 1, "hidden": 12})
    original = job.design()["evaluation"]
    monkeypatch.setattr(probe, "recipe", lambda: {**original, "paired_seeds": [20261226]})
    for name in bank.arms():
        inputs = {
            "states": np.random.default_rng(23).normal(size=(len(rows), 5)).astype(np.float16),
            "lengths": np.ones(len(rows), dtype=np.int64),
            "parity": np.array([len(rows), len(rows), 0.0]),
        }
        save(bank.bank_path(name), bank.experiment(name), inputs)
        probe.run(name, 20)
    receipt = probe.ledger()
    probe.PRED.write_text(json.dumps(receipt))
    assert receipt["prediction_count"] == 18 * len(rows)
    result = score.score()
    assert not result["passed"]
    assert set(result["speaker"]["arms"]) == set(bank.arms())
    assert result["speaker"]["comparisons"]["mean"]["delta_pp"] == 0
    assert result["clip"]["comparisons"]["reversed"]["p"] == 1.0
    path = bank.bank_path("mean")
    path.write_bytes(path.read_bytes() + b"0")
    with pytest.raises(ValueError, match="stale"):
        score.score()
