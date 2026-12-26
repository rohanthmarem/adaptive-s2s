import csv
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import synthesis_focus_native_run as run
import synthesis_focus_native_score as score
import synthesis_focus_native_study as study
from synthesis_focus_render import RATE, clip_id, onset, read, record_wave
from synthesis_focus_study import case, write_json


RULE = dict(
    target_median_pitch_delta_st=[1.25, 6.5], target_rms_delta_db=[0.5, 5.5],
    sibling_max_absolute_median_pitch_st=1, sibling_max_absolute_rms_db=1.25,
)
SPEC = dict(pitch_hz=[65, 450], quantile=0.8, voiced_frames_minimum=3, step_s=0.01, both_delta_st_ge=0.75)


def test_fresh_counterbalanced_holdout_has_no_reused_target_and_independent_calls():
    old = read(study.PROTOCOL)["design"]["sentences"]
    panels = [old, study.sentences("development"), study.sentences("held")]
    selected = [{r["words"][k].lower() for r in p for k in r["targets"].values()} for p in panels]
    assert sum(map(len, selected)) == len(set.union(*selected))
    assert len(study.plan("held")) == 48
    assert len(study.plan("development")) == 8
    counts = Counter((r["voice"], r["speed"]) for r in study.plan("held"))
    assert len(counts) == 6 and set(counts.values()) == {8}
    for panel, total in (("development", 88), ("held", 432)):
        schedule = [(engine, row, arm) for _, engine, batch in study.batches(panel) for row, arm in batch]
        assert len({clip_id(r, a) for _, r, a in schedule}) == len(schedule) == total
        for engine, row, arm in schedule:
            expected = arm.split("_")[0] if arm.startswith(("prior", "neutral")) else "native"
            assert engine == expected
            if expected != "neutral":
                assert study.request(row, arm).index == row["targets"][arm[-1]]
        assert {a for _, _, a in schedule} == set(study.arms(panel))
    repeats = [r for r in study.sentences("held") if r["suite"] == "repeated"]
    for row in repeats:
        a, b = (study.request(row, "native_" + side) for side in "ab")
        assert a.index != b.index and a.text.casefold() == b.text.casefold()


def test_selection_excludes_unsafe_settings_and_has_a_deterministic_tiebreak():
    good = dict(status="native", target_pitch=2, target_rms=1, sibling_pitch=0.1, sibling_rms=0, new_overrange=False)
    bad = good | dict(sibling_pitch=2)
    trials = dict(
        pitch=[bad, bad], brief=[good, bad], balanced=[good, bad], broad=[good, good | dict(new_overrange=True)],
    )
    assert score.choose(trials, RULE) == ("brief", {"pitch": 0, "brief": 1, "balanced": 1, "broad": 2})
    assert not score.qualified({"status": "unaligned"}, RULE)
    assert not score.qualified(good | dict(target_pitch=None), RULE)
    with pytest.raises(ValueError, match="peak"):
        score.choose(dict(broad=trials["broad"]), RULE)


def test_held_cannot_start_early_or_after_a_swapped_development_winner(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "CHOICE", tmp_path / "choice.json")
    monkeypatch.setattr(study, "REGISTERED", tmp_path / "protocol.json")
    monkeypatch.setattr(study, "STUDY", tmp_path)
    with pytest.raises(ValueError, match="before opening"):
        study.selected("test")
    write_json(study.REGISTERED, dict(design=dict(development=RULE)))
    dev = tmp_path / "development"
    values = dev / "development_values.json"
    miss = dict(status="unaligned", new_overrange=False)
    write_json(values, {"brief": [miss], "balanced": [miss]})
    write_json(dev / "signals.json", [])
    first = dict(
        protocol="test", selected="brief", eligible_requests=dict(brief=0, balanced=0),
        shape=study.asdict(study.OPTIONS["brief"]), values=study.digest(values),
        development_signals=study.digest(dev / "signals.json"),
    )
    write_json(study.CHOICE, first)
    assert study.selected("test") == study.OPTIONS["brief"]
    write_json(study.CHOICE, first | dict(selected="balanced"))
    with pytest.raises(ValueError, match="selection changed"):
        study.selected("test")


def test_native_warmup_uses_the_render_adapter_and_matches_baseline_calls(monkeypatch):
    session = SimpleNamespace(
        get_providers=lambda: ["CPUExecutionProvider"],
        get_session_options=lambda: SimpleNamespace(intra_op_num_threads=1),
        get_outputs=lambda: [SimpleNamespace(name=k) for k in ("audio", "focus_steps")],
    )
    engine = SimpleNamespace(tts=SimpleNamespace(_load=lambda: SimpleNamespace(sess=session)))
    calls = []
    monkeypatch.setattr(run, "KokoroOnnxVoice", lambda **kwargs: engine)
    monkeypatch.setattr(run, "NativeVoice", lambda voice: SimpleNamespace(synthesize=calls.append))
    run.load("native")
    assert calls == [run.WARM_PHRASES[0], *run.WARM_PHRASES]


def test_timing_independent_pitch_requires_both_words_and_counts_missing_as_failure():
    def sample(uid, a, b):
        return dict(id=uid, variants={
            "native_a": dict(clock_pitch=dict(a=a, b=5)), "native_b": dict(clock_pitch=dict(a=1, b=b)),
        })

    clips = [sample("x", 2, 6), sample("x", 7, 5), sample("y", 1, 4), sample("y", None, 6)]
    result = score.joint(clips, "native", "pitch", 0.75)
    assert result["covered_pairs"] == 3 and result["both_count"] == 1
    assert result["reversed_positive"] == 1 and result["both"]["rate"] == 0.25


def test_synthesis_resume_never_reuses_a_cached_request_for_its_counterpart(monkeypatch, tmp_path):
    row = case("demo", "contrast", "Buzz hum.", "Buzz", "hum") | dict(pair="demo", voice="voice", speed=0.94)
    scheduled = [(row, k) for k in ("sham_a", "sham_b", "native_a", "native_b", "level_a", "level_b")]
    monkeypatch.setattr(run, "batches", lambda _: [(0, "native", scheduled)])
    monkeypatch.setattr(run, "arms", lambda _: [name for _, name in scheduled])
    monkeypatch.setattr(run, "plan", lambda _: [row])
    monkeypatch.setattr(run, "verify_inputs", lambda: None)
    calls = []
    interrupted = False
    selected = study.OPTIONS["balanced"]

    def render(text, style, *, target, mode, shape):
        nonlocal interrupted
        assert style.speed == row["speed"] and shape == selected
        if not interrupted and mode == "native" and target.index == 1:
            interrupted = True
            raise RuntimeError("simulated stop")
        calls.append((mode, target.index))
        return SimpleNamespace(
            audio=tone(180.0), words=[], status=mode, calls=1, attenuation_db=0, frames=0,
        )

    monkeypatch.setattr(run, "load", lambda engine: (SimpleNamespace(), SimpleNamespace(render=render)))
    with pytest.raises(RuntimeError, match="simulated stop"):
        run.render(tmp_path, "held", selected)
    assert len(calls) == 3 and not (tmp_path / "signals.json").exists()
    run.render(tmp_path, "held", selected)
    run.render(tmp_path, "held", selected)
    assert calls == [(k, i) for k in ("sham", "native", "level") for i in (0, 1)]
    records = read(tmp_path / "signals.json")
    assert len({r["id"] for r in records}) == 6 and len({r["pcm_sha256"] for r in records}) == 1


def tone(hz, amplitude=0.12):
    samples = np.arange(RATE // 3)
    return (amplitude * np.sin(2 * np.pi * hz * samples / RATE) * np.hanning(len(samples))).astype(np.float32)


def test_separate_waveforms_score_with_independent_clocks_intensity_null_and_latency(tmp_path, monkeypatch):
    row = case("fake", "contrast", "Buzz hum.", "Buzz", "hum") | dict(pair="demo", voice="voice", speed=1.0)
    folder = tmp_path / "trials"
    (folder / "clips").mkdir(parents=True)
    thresholds = dict(
        minimum_mapped=0.9, minimum_strict_v6_lower_ci_exclusive=0.5,
        minimum_paired_advantage_over_intensity_lower_ci_exclusive=0,
        minimum_dual_pitch_lower_ci_exclusive=0.5, maximum_added_wer=0.01,
        new_8x_overrange=0, median_wall_delta_prior_lt_ms=0,
    )
    monkeypatch.setattr(score, "REGISTERED", tmp_path / "protocol.json")
    monkeypatch.setattr(score, "CHOICE", tmp_path / "choice.json")
    monkeypatch.setattr(score, "RESULTS", tmp_path)
    monkeypatch.setattr(score, "plan", lambda name: [row])
    write_json(score.REGISTERED, dict(design=dict(
        secondary=SPEC, latency=dict(comparisons=["prior", "neutral", "level", "sham"]), follow_up=thresholds,
    )))
    write_json(score.CHOICE, dict(selected="balanced"))
    write_json(folder / "signals.json", [])
    t = RATE // 3
    borders = [dict(text="Buzz", start=0, end=t), dict(text="hum", start=2 * t, end=3 * t)]
    for arm in study.arms("held"):
        mode = arm.split("_")[0]
        first = 215 if arm == "native_a" else 165
        second = 215 if arm == "native_b" else 165
        wave = np.concatenate((
            tone(first, 0.19 if arm == "level_a" else 0.12), np.zeros(t, np.float32),
            tone(second, 0.19 if arm == "level_b" else 0.12),
        ))
        key = clip_id(row, arm)
        sf.write(folder / "clips" / (key + ".wav"), wave, RATE, subtype="FLOAT")
        record = dict(
            pair=row["pair"], arm=arm, id=key, status=mode, calls=1, frames=0, attenuation_db=0,
            latency={"wall_ms": 60 if mode == "prior" else 40, "cpu_ms": 30},
            words=borders if arm != "neutral" else [], onset_ms=onset(wave), **record_wave(wave),
        )
        write_json(run.path(folder, row, arm), record)
        words = [dict(text=w["text"], start=w["start"] / RATE, end=w["end"] / RATE) for w in borders]
        pcm = record["pcm_sha256"]
        write_json(folder / "asr" / (pcm + ".json"), dict(pcm_sha256=pcm, text=row["text"], words=words))
        words[0]["focus_id"], words[1]["focus_id"] = first, second
        write_json(folder / "detector" / (pcm + ".json"), dict(pcm_sha256=pcm, words=words))
    summary = score.score(folder, dict(protocol="test"))
    assert all(summary["checks"].values())
    assert summary["results"]["native"]["pitch"]["both_count"] == 1
    assert summary["results"]["level"]["pitch"]["both_count"] == 0
    assert summary["results"]["sham"]["v6"]["counts"] == {"tie": 1}
    assert summary["paired_native_minus_ms"]["prior"]["wall_ms"]["p50"] == -20
    with (tmp_path / "focus_native.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 9
