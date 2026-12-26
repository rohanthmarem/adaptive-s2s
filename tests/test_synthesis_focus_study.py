import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from synthesis_focus_render import locked, render_draw
from synthesis_focus_score import alignment, detector_stats, observe, summarize
from synthesis_focus_study import ARMS, RATE, case, clip_id, corpus, draws, encode, target, write_json
from inkling_duplex.synthesis_focus import FocusResult, WordSpan


def test_frozen_corpus_balances_voice_and_speed_and_disambiguates_occurrences():
    rows = draws()
    assert len(rows) == 48 and len(corpus()) == 24
    assert len({clip_id(row, mode) for row in rows for mode in ARMS}) == 336
    assert sum(row["suite"] == "phase5" for row in rows) == 16
    for speaker in ("am_michael", "af_heart"):
        for speed in (0.94, 1, 1.05):
            assert sum((r["voice"], r["speed"]) == (speaker, speed) for r in rows) == 8
    for row in rows:
        assert target(row, "neutral") is None
        assert target(row, "level_a") == target(row, "accent_a")
        assert target(row, "length_b").index > target(row, "accent_a").index
    repeated = next(r for r in rows if r["text"].startswith("Move the chair"))
    assert (target(repeated, "accent_a").index, target(repeated, "accent_b").index) == (0, 4)


def test_scorer_never_guesses_which_duplicate_was_missed():
    expected = ["Move", "then", "move"]
    assert alignment(expected, [dict(text="Move,"), dict(text="then")]) == {1: 1}
    assert alignment(expected, [dict(text="Move,"), dict(text="then"), dict(text="move.")]) == {0: 0, 1: 1, 2: 2}
    assert alignment(expected, [dict(text="move then"), dict(text="move")]) == {2: 1}
    assert alignment(["we'll", "meet", "Friday"], [dict(text="We’ll"), dict(text="Friday!")]) == {0: 0, 2: 1}


def scores(identifier, a, b):
    def clip(values):
        return dict(asr=dict(scores=dict(a=values[0], b=values[1])))

    return dict(id=identifier, variants={
        "neutral": clip((90, 40)), "accent_a": clip(a), "accent_b": clip(b),
    })


def test_detector_contrast_cancels_word_bias_and_reports_ties_missing_and_losses():
    rows = [
        scores("aa", (120, 40), (90, 60)), scores("aa", (90, 40), (90, 40)),
        scores("bb", (90, 70), (110, 40)), scores("bb", (90, None), (90, 45)),
    ]
    observed = detector_stats(rows, "accent")
    assert observed["counts"] == dict(win=1, tie=1, loss=1, missing=1)
    assert observed["covered_half_tie_rate"] == 0.5
    assert observed["strict_rate"] == dict(n=4, sentences=2, rate=0.25, ci95=[0.0, 0.5])
    assert observed["primary_margin"]["n"] == 3
    assert observed["primary_margin"]["mean"] == 0.0


def test_waveform_trial_uses_one_frozen_capture_and_audits_timing_and_locality(tmp_path):
    row = case("pair", "test", "Move move.", "Move", "move") | dict(pair="test", voice="example", speed=0.94)
    signal = 0.13 * np.sin(2 * np.pi * 180 * np.arange(8400) / RATE)
    wave = np.concatenate((signal, np.zeros(1200), signal)).astype(np.float32)
    words = (WordSpan("Move", 0, 8400, 1400, 6200), WordSpan("move", 9600, 18000, 11000, 15800))
    calls = []

    def render(text, style):
        calls.append((text, style.speed))
        return FocusResult(wave, words, "neutral")

    model = SimpleNamespace(synthesize=lambda text, style: wave, render=render)
    (tmp_path / "clips").mkdir()
    for kind in ("original", "timed"):
        data = render_draw(tmp_path, 1, row, kind, model, model)
        write_json(tmp_path / kind / "test.json", data)
    assert calls == [(row["text"], row["speed"])]
    assert len(list((tmp_path / "clips").glob("*.wav"))) == len(ARMS)
    for arm, clip in data["clips"].items():
        times = [dict(text=w["text"], start=w["start"] / RATE, end=w["end"] / RATE) for w in clip["words"]]
        key = clip["pcm_sha256"]
        value = dict(pcm_sha256=key, text=row["text"], words=times)
        write_json(tmp_path / "asr" / (key + ".json"), value)
        for i, part in enumerate(times):
            part["focus_id"] = 160 if arm.endswith(("_a", "_b")[i]) else 90
        write_json(tmp_path / "detector" / (key + ".json"), value)
    record = observe(tmp_path, row, ARMS, True)
    result = summarize([record], "accent")
    assert result["exact_neutral"] == 1 and result["mapped"] == 1
    assert result["changed"] == 2 and result["outside"] == result["sibling_changed"] == 0
    assert result["max_boundary_jump"] == result["new_overrange"] == 0
    assert result["acoustics"]["rms_db"]["p50"] > 1
    assert result["acoustics"]["f0_p90_st"]["p50"] > 0.9
    assert result["wall_ms"]["dsp"]["n"] == 2
    assert result["recognition"]["delta_wer"] == 0
    assert result["detector"]["strict_rate"]["rate"] == 1
    assert encode(result)
    path = tmp_path / "clips" / (clip_id(row, "accent_b") + ".wav")
    path.write_bytes((tmp_path / "clips" / (clip_id(row, "accent_a") + ".wav")).read_bytes())
    with pytest.raises(ValueError, match="waveform changed"):
        observe(tmp_path, row, ARMS, True)


def test_changed_configuration_cannot_silently_mix_with_a_partial_measurement(tmp_path):
    path = tmp_path / "config.json"
    locked(path, {"threads": 1})
    locked(path, {"threads": 1})
    with pytest.raises(ValueError, match="metadata changed"):
        locked(path, {"threads": 4})


def test_export_requires_the_original_draw_order_hashes_and_checkpoint(tmp_path, monkeypatch):
    import csv
    import synthesis_focus_export as table

    row = draws()[0]
    monkeypatch.setattr(table, "draws", lambda: [row])
    monkeypatch.setattr(table, "frozen", lambda: "original")
    write_json(tmp_path / "config.json", {"protocol": "original"})
    clock = {"wall_ms": 8, "cpu_ms": 7}
    scores = {"a": 56, "b": None}
    asr = dict(words=7, errors=1, matched={"a": True, "b": False}, scores=scores)
    sample = dict(status="unaligned", asr=asr, onset_ms=40, dsp=clock)
    record = dict(
        pair=row["pair"], exact=True, mapped=False, original_onset_ms=40, original=clock,
        timed=clock, variants={k: sample for k in ARMS},
    )
    write_json(tmp_path / "measurements.json", [record])
    checkpoint = tmp_path / "first.json"
    write_json(checkpoint, [record])
    clips = {k: dict(id=clip_id(row, k), pcm_sha256="abc") for k in ARMS}
    write_json(tmp_path / "timed" / (row["pair"] + ".json"), {"clips": clips})
    write_json(tmp_path / "signals.json", list(clips.values()))
    dest = tmp_path / "evidence.csv"
    assert table.export(tmp_path, dest, checkpoint) == 7
    with dest.open() as stream:
        values = list(csv.DictReader(stream))
    assert [v["arm"] for v in values] == list(ARMS)
    assert all(x["score_a"] == "56" and x["score_b"] == "" for x in values)
    write_json(checkpoint, [record | dict(exact=False)])
    with pytest.raises(ValueError, match="Checkpoint"):
        table.export(tmp_path, dest, checkpoint)
    clips["neutral"]["pcm_sha256"] = "different"
    write_json(tmp_path / "signals.json", list(clips.values()))
    with pytest.raises(ValueError, match="manifest changed"):
        table.export(tmp_path, dest)
    write_json(tmp_path / "measurements.json", [record | dict(pair="wrong")])
    with pytest.raises(ValueError, match="draw order"):
        table.export(tmp_path, dest)


@pytest.mark.parametrize(("level", "available", "swap", "allowed"), [
    (1, 7.4, 900, True), (2, 7.4, 900, True), (2, 7.3, 900, False),
    (1, 9.2, 899, False), (4, 9.2, 1000, False),
])
def test_preflight_rejects_an_unsafe_launch(monkeypatch, level, available, swap, allowed):
    import synthesis_focus_guard as guard

    monkeypatch.setattr(guard.sys, "platform", "darwin")
    monkeypatch.setattr(guard, "pressure", lambda: level)
    monkeypatch.setattr(guard, "swap", lambda: (8000, swap))
    status = SimpleNamespace(stdout=f"  Memory: {available} GB available, free 44%")
    monkeypatch.setattr(guard.subprocess, "run", lambda *a, **k: status)
    if allowed:
        assert guard.preflight() == (8000, available)
    else:
        with pytest.raises(SystemExit):
            guard.preflight()


def test_guard_stops_on_process_growth_swap_or_critical_pressure():
    from synthesis_focus_guard import stop_reason

    assert stop_reason(2, 979, 16) is None
    assert stop_reason(2, 734, 16, 735) is None
    assert stop_reason(2, 735, 0, 735) == "memory"
    assert stop_reason(2, 980, 0) == "memory"
    assert stop_reason(1, 100, 16.1) == "swap"
    assert stop_reason(4, 100, 0) == "pressure"


@pytest.mark.parametrize(("stage", "compact", "available", "free", "cap"), [
    ("one-asr", True, 7.1, 900, 735),
    ("one-render", True, 7.09, 920, None),
    ("one-asr", True, 6.9, 920, None),
    ("checkpoint-score", True, 6.75, 900, 400),
    ("one-detector", True, 6.8, 920, 400),
    ("one-detector", True, 6.74, 920, None),
    ("one-detector", True, 7.1, 899, None),
    ("one-detector", False, 7.1, 920, None),
    ("one-detector", False, 7.4, 920, 980),
])
def test_only_small_compact_jobs_get_reduced_headroom(monkeypatch, stage, compact, available, free, cap):
    import synthesis_focus_guard as guard

    monkeypatch.setattr(guard.sys, "platform", "darwin")
    monkeypatch.setattr(guard, "pressure", lambda: 2)
    monkeypatch.setattr(guard, "swap", lambda: (8000, free))
    status = SimpleNamespace(stdout=f"Memory: {available} GB available")
    monkeypatch.setattr(guard.subprocess, "run", lambda *a, **k: status)
    if cap is None:
        with pytest.raises(SystemExit):
            guard.launch_limits(stage, compact)
    else:
        assert guard.launch_limits(stage, compact) == (8000, available, cap)
        assert guard.stop_reason(2, cap, 0, cap) == "memory"
