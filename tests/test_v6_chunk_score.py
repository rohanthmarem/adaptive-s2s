import json

import numpy as np
import pytest

from scripts import v6_chunk_score as judge

SMALL = "guided_medium232.self"


def panel():
    cfg = json.loads(judge.study.job.PLAN.read_bytes())["listener"]
    return {
        control: {
            d: {"listener_ce": {"delta": -0.02, "ci": [-0.03, -0.01], "valid": 10000}}
            for d in ["equal_domain", *cfg["domains"]]
        }
        for control in cfg["controls"]
    }, cfg


def test_gain_is_lower_cross_entropy_with_material_margin_and_speaker_intervals():
    rows, cfg = panel()
    assert all(judge.criteria(rows, cfg).values())
    rows[SMALL]["equal_domain"]["listener_ce"]["delta"] = -0.01999
    assert not all(judge.criteria(rows, cfg).values())
    for label in cfg["gate"]["positive_lower_95_vs"]:
        rows, cfg = panel()
        rows[label]["equal_domain"]["listener_ce"]["ci"][1] = 0
        assert not all(judge.criteria(rows, cfg).values())
    rows, cfg = panel()
    rows["adapted.self"]["equal_domain"]["listener_ce"]["ci"][1] = 0
    assert all(judge.criteria(rows, cfg).values())


def test_two_strict_domain_wins_are_required_against_small():
    rows, cfg = panel()
    for i, domain in enumerate(cfg["domains"]):
        rows[SMALL][domain]["listener_ce"].update(delta=0, ci=[-0.01, 0.01])
        assert all(judge.criteria(rows, cfg).values()) == (i == 0)


def test_no_incomplete_resampling_nonfinite_results_or_control_substitution():
    for k, v in [
        ("valid", 9999),
        ("delta", np.inf),
        ("ci", [-0.1, np.nan]),
        ("ci", [-0.01, -0.03]),
    ]:
        rows, cfg = panel()
        rows["converted.self"]["equal_domain"]["listener_ce"][k] = v
        with pytest.raises(ValueError):
            judge.criteria(rows, cfg)
    rows, cfg = panel()
    rows["renamed"] = rows.pop("wide.self")
    with pytest.raises(ValueError):
        judge.criteria(rows, cfg)
    rows, cfg = panel()
    del rows[SMALL]["italian"]
    with pytest.raises(ValueError):
        judge.criteria(rows, cfg)


def test_new_score_prints_its_digest_before_git_commit(tmp_path, monkeypatch):
    import hashlib

    target = tmp_path / "fresh.json"
    monkeypatch.setattr(judge.study.bank, "OUT", target)
    monkeypatch.setattr(judge, "committed", lambda path: pytest.fail("Uncommitted read"))
    monkeypatch.setattr(judge, "sha", lambda path: pytest.fail("Uncommitted hash"))
    record = {"criteria": {"transfer": False}}
    assert judge.publish(record, False) == hashlib.sha256(target.read_bytes()).hexdigest()
    assert json.loads(target.read_bytes()) == record


def test_replay_still_checks_committed_output_before_hash(tmp_path, monkeypatch):
    target = tmp_path / "replay.json"
    monkeypatch.setattr(judge.study.bank, "OUT", target)
    monkeypatch.setattr(judge, "committed", lambda path: {"criteria": {"transfer": True}})
    with pytest.raises(ValueError, match="Different paired score"):
        judge.publish({"criteria": {"transfer": False}}, True)
