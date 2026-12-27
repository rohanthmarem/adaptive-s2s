from __future__ import annotations

import runpy
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import decode_live_asr_panel as panel
from decode_live_asr_gamma import design as d
from decode_live_asr_gamma import receipts
from decode_live_asr_gamma.recovery import policy as p
from decode_live_asr_gamma.recovery import run as r
from spoken_reasoning import write_json

FIXTURES = runpy.run_path(str(Path(__file__).resolve().parents[1] / "test_study.py"))
example = FIXTURES["example"]
utterance = FIXTURES["utterance"]


def test_recovery_limits_are_explicit():
    args = [7.4, 1, 800, 8, 2016 * 2**20 - 1, 3]
    assert p.stop_reason(*args) is None
    for which, bad, reason in [
        (0, 7.39, "headroom"),
        (1, 2, "pressure"),
        (1, 0, "pressure"),
        (2, 799, "headroom"),
        (3, 8.01, "swap_growth"),
        (4, 2016 * 2**20, "memory_cap"),
        (5, 2.99, "deadline"),
    ]:
        values = args.copy()
        values[which] = bad
        assert p.stop_reason(*values) == reason


def test_guard_counts_swap_from_the_lowest_observed_level():
    guard = p.Guard.__new__(p.Guard)
    used = iter([128, 102, 110, 111])
    guard.slot = SimpleNamespace(
        sample=lambda: SimpleNamespace(available=9.1, pressure=1, free=1100, used=next(used)),
        minimum_gb=20,
        minimum_swap_mib=2000,
    )
    guard.end = p.datetime.now(p.UTC) + timedelta(seconds=90)
    guard.low = float("inf")
    guard.growth = guard.max_level = 0
    assert [guard.observe() for _ in range(4)] == [None, None, None, "swap_growth"]
    assert guard.growth == 9


def amended(phase, block, arm):
    payload, guard = example(phase, block, arm)
    start, end = p.window(phase)
    guard.update(
        start=(start + timedelta(seconds=20)).isoformat(),
        end=end.isoformat(),
        min_available_gib=7.6,
        pressure=1,
        swap_growth_mib=8,
    )
    return payload, guard


def test_guarded_replication_cannot_be_reported_as_a_clean_first_run():
    _, guard = amended(d.HELD, 0, p.CHOSEN)
    r.check_guard(guard, 500)
    with pytest.raises(ValueError):
        receipts.original.check_guard(guard, 500)
    for change in [
        {"pressure": 2},
        {"swap_growth_mib": 8.1},
        {"stop": "headroom"},
        {"min_available_gib": 7.399},
        {"end": p.window(d.EXTERNAL)[1].isoformat()},
        {"status": -9},
        {"min_swap_free_mib": 799},
        {"supervisor_bytes": 2048 * 2**20},
    ]:
        with pytest.raises(ValueError):
            r.check_guard(guard | change, 500)


@pytest.fixture
def study(monkeypatch, tmp_path):
    root = tmp_path / "original"
    alternate = root / "recovery"
    for obj, key, value in [
        (d, "DIR", root),
        (p, "ROOT", alternate),
        (d, "SEAL", root / "implementation.json"),
        (p, "SEAL", alternate / "implementation.json"),
        (p, "INTERRUPTION", root / "confirmation/0_gamma_text.interrupted.json"),
        (panel, "DATA", root / "inputs.json"),
        (d.hcrc, "DATA", root / "external_inputs.json"),
        (d.exposure, "OUT", root / "exposure.json"),
    ]:
        monkeypatch.setattr(obj, key, value)
    rows = [utterance(i) for i in range(6)]
    sample = {"main_words": 16, "main_filled_pauses": 4, "main_short": 4, "brief_words": 2, "rows": rows}
    write_json(panel.DATA, {"panels": dict.fromkeys(panel.SETS, sample)})
    write_json(
        d.hcrc.DATA,
        {
            "main": {"words": 16, "primary_fillers": 4, "short": 4, "local_fillers": 0},
            "brief": {"words": 2},
            "rows": rows,
        },
    )
    for path in (p.SEAL, d.SEAL, p.INTERRUPTION, d.exposure.OUT):
        write_json(path, {"dummy": "test"})
    write_json(d.result(d.DEV), {"gates": {p.CHOSEN: {"paced_output_parity": True}}})
    for arm in d.CONTROLS:
        receipts.save(d.HELD, 0, arm, *example(d.HELD, 0, arm))

    def supervise(phase, block, arm, path, guard):
        payload, log = amended(phase, block, arm)
        write_json(path, payload)
        return log

    launcher = Mock(side_effect=supervise)
    monkeypatch.setattr(r.study, "supervise", launcher)
    return launcher


def test_original_controls_and_prior_failure_are_retained_and_never_repeated(study):
    guard = Mock(remaining=1300)
    original = p.INTERRUPTION.read_bytes()
    for phase in p.PHASES:
        r.qualify(phase)
        for block, arm in d.order(phase, p.CHOSEN):
            r.batch(phase, block, arm, guard)
            r.batch(phase, block, arm, guard)
        value = r.results(phase)
        write_json(r.result_path(phase), value)
        assert r.verify(phase)["selected"] == p.CHOSEN
        assert sum(run["original_control"] for run in value["runs"]) == (2 if phase == d.HELD else 0)
        assert value["systems"][p.CHOSEN]["all"]["paced_clips"] == 6
    assert study.call_count == 10
    assert [(c.args[0], c.args[1], c.args[2]) for c in study.call_args_list[:4]] == [
        (d.HELD, 0, p.CHOSEN),
        (d.HELD, 1, p.CHOSEN),
        (d.HELD, 1, "default"),
        (d.HELD, 1, "live"),
    ]
    assert p.INTERRUPTION.read_bytes() == original
    assert not (p.ROOT / "confirmation/0_live.jsonl").exists()
    one = p.path(d.HELD, 1, p.CHOSEN)
    one.write_text("\n".join(one.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError):
        r.verify(d.EXTERNAL)


def test_external_is_never_opened_for_a_failed_or_missing_comparison(study, monkeypatch):
    with pytest.raises(FileNotFoundError):
        r.qualify(d.EXTERNAL)
    monkeypatch.setattr(r, "verify", Mock(return_value={"selected": None}))
    with pytest.raises(ValueError):
        r.qualify(d.EXTERNAL)
    with pytest.raises(ValueError):
        r.qualify(d.DEV)
    study.assert_not_called()


def test_second_interruption_cannot_be_retried_even_without_a_single_score(study):
    guard = Mock(remaining=900)
    study.side_effect = None
    study.return_value = {"stop": "pressure", "status": -9}
    with pytest.raises(SystemExit):
        r.batch(d.HELD, 0, p.CHOSEN, guard)
    with pytest.raises(ValueError):
        r.batch(d.HELD, 0, p.CHOSEN, guard)
    assert study.call_count == 1
    assert not p.path(d.HELD, 0, p.CHOSEN).exists()
    assert p.INTERRUPTION.exists()
