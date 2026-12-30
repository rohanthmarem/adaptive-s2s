import hashlib
import json
from copy import deepcopy

import numpy as np
import pytest

from scripts import run_v6_topic_binding as job
from scripts import v6_topic_binding_inputs as inputs
from scripts import v6_topic_binding_report as report


def blind_table():
    shape = (960, 192)
    ids = np.full(shape, -1, np.int64)
    ids[:, :8] = np.arange(8)
    prior = np.zeros(shape, bool)
    current = np.zeros(shape, bool)
    prior[:, 1:3] = True
    current[:, 5:7] = True
    return {
        "ids": ids, "prior": prior, "current": current,
        "cue": np.tile(np.arange(3, dtype=np.int64), 320),
    }


def margins():
    return {k: np.zeros((n, 960), np.float32) for k, n in job.ARMS.items()}


def test_source_and_upload_boundary_matches_frozen_protocol():
    plan = json.loads(inputs.PLAN.read_bytes())
    assert hashlib.sha256(inputs.PLAN.read_bytes()).hexdigest() == job.PROTOCOL
    assert plan["inference"]["weights"] == job.WEIGHTS
    assert plan["inference"]["seeds"] == list(job.SEEDS)
    assert plan["inference"]["tokens"] == list(job.TOKENS)
    assert plan["inference"]["budget_seconds"] == job.TIMEOUT
    assert len(job.PANELS) == 9 and job.ROWS == 960
    assert {name for name in job.FILES if name.endswith(".npz")} == {
        name + ".npz" for name in job.PANELS
    }
    assert {name for name in job.FILES if name.endswith(".pt")} == set(job.WEIGHTS)
    assert not any(
        word in name for name in job.FILES
        for word in ("train", "inputs", "score", "data", "evaluation", "report", "key")
    )
    files = dict.fromkeys(job.FILES, "a" * 64) | job.PINS | job.WEIGHTS
    header = job.header(files, "c" * 64)
    assert header["model"]["dtype"] == "float16"
    assert header["backbone"] == plan["inference"]["frozen"]
    for bad in (files | {"lookup.npz": "d" * 64}, files | {"grounded.pt": "0" * 64}):
        with pytest.raises(ValueError):
            job.header(bad, "c" * 64)


def test_tokens_only_allow_original_frame_and_tag_contract(tmp_path):
    name = job.PANELS[0]
    path = tmp_path / f"{name}.npz"
    valid = blind_table()
    np.savez(path, **valid)
    original = job.table(tmp_path, name)
    assert set(original) == {"ids", "cue", "prior", "current"}
    for change in (
        {"target": np.zeros(960, bool)},
        {"topic": np.zeros(960, np.int64)},
        {"ids": valid["ids"][:, :-1]},
        {"cue": np.zeros(960, np.int64)},
        {"cue": valid["cue"].astype(np.int32)},
        {"prior": valid["current"]},
        {"current": valid["current"].astype(np.int64)},
        {"current": np.zeros_like(valid["current"])},
    ):
        np.savez(path, **(valid | change))
        with pytest.raises(ValueError):
            job.table(tmp_path, name)
    for idx, value in (((0, 0), 248320), ((0, 2), -1), ((2, 22), 11)):
        data = blind_table()
        data["ids"][idx] = value
        np.savez(path, **data)
        with pytest.raises(ValueError):
            job.table(tmp_path, name)


def test_fresh_restores_must_agree_on_every_margin_and_tap_bitwise():
    first = margins()
    second = margins()
    digest = "a" * 64
    job.replay(first, second, digest, digest)
    second["p43_mean"][0, 20] = -0.0
    with pytest.raises(ValueError):
        job.replay(first, second, digest, digest)
    with pytest.raises(ValueError):
        job.replay(first, first, digest, "b" * 64)
    for change in (
        {"attention": np.full((3, 960), np.nan, np.float32)},
        {"attention": np.zeros((3, 959), np.float32)},
        {"reader": np.zeros((3, 960), np.float64)},
        {"extra": np.zeros((3, 960), np.float32)},
    ):
        with pytest.raises(ValueError):
            job.replay(first | change, first | change, digest, digest)


def test_prediction_archive_requires_exact_paired_support(tmp_path):
    path = tmp_path / "margins.npz"
    payload = {f"{p}_{k}": v for p in job.PANELS for k, v in margins().items()}
    np.savez(path, **payload)
    panels = job.read_margins(path)
    assert all(set(panels[p]) == set(job.ARMS) for p in job.PANELS)
    first = next(iter(payload))
    payload.pop(first)
    np.savez(path, **payload)
    with pytest.raises(ValueError):
        job.read_margins(path)


def test_required_second_pass_and_coverage_for_every_panel():
    table = job.summary(blind_table())
    support = dict.fromkeys(job.PANELS, table)
    run, source, output = "a" * 32, "b" * 64, "c" * 64
    record = {
        "job": run, "source": source, "study": job.STUDY, "frozen": job.p48.BASE,
        "transformers": job.p48.MODEL["transformers"], "torch": job.TORCH,
        "action_tokens": list(job.TOKENS), "seeds": list(job.SEEDS), "margins": output,
        "device": "Tesla T4", "peak_bytes": 4096, "seconds": 100.0,
        "tables": {
            k: table | {"exact": True, "seconds": 1, "replay_seconds": 1, "features_sha256": "0" * 64}
            for k in job.PANELS
        },
    }
    report.validate_record(record, run, source, output, support)
    for changes in (
        {"replay_seconds": 0}, {"exact": 1}, {"seconds": 90.0}, {"seconds": float("nan")},
        {"features_sha256": "bad"}, {"rows": 959}, {"cues": [320, 319, 321]},
    ):
        invalid = deepcopy(record)
        invalid["tables"][job.PANELS[-1]].update(changes)
        with pytest.raises(ValueError):
            report.validate_record(invalid, run, source, output, support)


def test_uncertain_selector_rows_remain_in_paired_decision_audit():
    full, changed = blind_table(), blind_table()
    changed["ids"][:900, 1] = 19
    first, second = margins(), margins()
    second["attention"][:, [0, 959]] = 1
    result = report._unchanged(full, changed, first, second, 60)
    assert result["rows"] == 60
    assert result["changed_ensemble"]["attention"] == 1
    with pytest.raises(ValueError):
        report._unchanged(full, changed, first, second, 59)


def test_original_grader_separates_reversal_from_always_following_the_cue():
    from scripts.v6_scope_inputs import _measure

    targets = np.zeros((8, 20, 2, 2), np.int8)
    one_rule = np.zeros_like(targets)
    for i in range(16):
        active, reverse, fixed = i // 8, (i // 4) % 2, (i // 2) % 2
        targets[:, i, active] = [reverse, 1 - reverse]
        targets[:, i, 1 - active] = fixed
        one_rule[:, i, :] = [reverse, 1 - reverse]
    ideal = _measure(targets, targets)
    ignored = _measure(one_rule, targets)
    for metric, n in {
        "strict4": 128, "checkerboard": 64, "joint8": 64, "reversal4": 64,
        "licensed": 256, "fixed": 256, "exception": 128,
    }.items():
        assert ideal[metric]["wins"] == ideal[metric]["n"] == n
    assert ignored["licensed"]["wins"] == 256
    assert ignored["fixed"]["wins"] == 128
    assert ignored["reversal4"]["wins"] == 64
    assert ignored["strict4"]["wins"] == ignored["joint8"]["wins"] == 0
    assert ignored["checkerboard"]["wins"] == 0


def test_earlier_replay_reports_actions_and_margin_drift_without_rerouting():
    saved = margins()
    new = margins()
    new["attention"][0, 0] = np.float32(1e-6)
    new["reader"][1, 1] = np.float32(-1e-6)
    difference = report.baseline(new, saved)
    assert difference["attention"]["changed_decisions"] == 1
    assert difference["attention"]["changed_ensemble"] == 1
    assert difference["reader"]["changed_decisions"] == 0
    assert not difference["reader"]["exact"]
    assert difference["p43_attention"]["exact"]


def test_strict_comparison_uses_matched_topic_pairs_and_signed_gains():
    a = [0, 3, 2, 1, 2, 1, 0, 4]
    b = [1, 1, 2, 0, 2, 1, 1, 1]
    paired = report.pair(a, b)
    assert paired["per_topic"] == [-1, 2, 0, 1, 0, 0, -1, 3]
    assert (paired["wins"], paired["losses"], paired["ties"]) == (3, 2, 3)
    assert paired["delta"] == 4 / 128
    for bad in (a[:-1], [True] * 8, [17] * 8, [-1] * 8):
        with pytest.raises(ValueError):
            report.pair(a, bad)


def test_offline_score_never_imports_grading_path_before_lock(monkeypatch):
    def blocked():
        raise ValueError("uncommitted")

    monkeypatch.setattr(report, "frozen", blocked)
    monkeypatch.setattr(report, "grade", lambda *_: pytest.fail("grade called before freeze"))
    with pytest.raises(ValueError, match="uncommitted"):
        report.score()


def test_worker_and_input_receipt_bind_independent_hashes(tmp_path, monkeypatch):
    import scripts.v6_prosem as pins

    folder = tmp_path / "audit"
    folder.mkdir()
    path = folder / "receipt.json"
    path.write_text('{"rows": 960}\n')
    monkeypatch.setattr(pins, "committed", lambda p: "0" * 64)
    with pytest.raises(ValueError, match="hash"):
        inputs.check_pin(path, "a" * 64)
