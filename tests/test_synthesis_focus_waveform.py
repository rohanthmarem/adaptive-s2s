import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import synthesis_focus_waveform as wave
import synthesis_focus_waveform_guard as guard
import synthesis_focus_waveform_study as study


def track(hz, origin=0.005):
    return wave.Contour(origin + wave.STEP * np.arange(len(hz)), np.asarray(hz, float))


def test_full_signal_frequency_recovers_semitones_and_rejects_gain():
    t = np.arange(wave.RATE // 2) / wave.RATE
    base = wave.Signal.measure(0.1 * np.sin(2 * np.pi * 150 * t))
    raised = wave.Signal.measure(0.1 * np.sin(2 * np.pi * 150 * 2 ** (3 / 12) * t))
    louder = wave.Signal.measure(2 * base.samples)
    interval = [(1200, 10800)]
    pitch, = wave.movement(base, raised, interval)
    gain, = wave.movement(base, louder, interval)
    assert pitch["pitch_st"] == pytest.approx(3, abs=0.03)
    assert gain["pitch_st"] == pytest.approx(0, abs=0.005)
    assert gain["rms_db"] == pytest.approx(6.0206, abs=0.001)


def test_compare_same_voiced_frames_excludes_silence_and_truncated_audio():
    a = track([100, 0, 100, 200, 100])
    b = track([100, 110, 0, 100], origin=0.007)
    t, st = wave.paired_pitch(a, b)
    np.testing.assert_allclose(t, [0.005, 0.035])
    np.testing.assert_allclose(st, [0, -12])
    assert a.q80(0.008, 0.029) is None


def test_exact_half_hop_ties_choose_consistent_unique_frames():
    t, st = wave.paired_pitch(track([100] * 6, 0.01), track([100, 200, 100, 200, 100, 200], 0.005))
    assert len(t) == 5
    np.testing.assert_allclose(st, [12, 0, 12, 0, 12])


def test_waveform_only_event_rejects_isolated_peaks_voicing_gaps_and_tied_runs():
    baseline = track([100] * 10)
    values = [200, 0, 110, 110, 110, 100, 100, 110, 110, 100]
    event = wave.sustained(baseline, track(values))
    assert event["run_frames"] == 3
    assert event["run_center_s"] == pytest.approx(0.035)
    values[-1] = 110
    tied = wave.sustained(baseline, track(values))
    assert tied["run_tied"] and tied["run_center_s"] is None
    assert wave.sustained(baseline, baseline)["run_center_s"] is None


@pytest.mark.parametrize(("deltas", "outcome"), [
    ([], "no_source_clock"), ([None, 3, 4], "no_target_voicing"), ([1, None, 0], "no_foil_voicing"),
    ([0.74999, -1, 0], "below_threshold"), ([0.75, 0, 0], "target"), ([1, 3, 2], "foil"),
    ([3, 2, 4], "other"), ([3, 1, 3 + 1e-7], "tie"), ([2, 2, 2], "tie"),
])
def test_rank_every_measurable_word_and_distinguish_abstentions(deltas, outcome):
    assert wave.classify([dict(pitch_st=x) for x in deltas], 0, 1)["outcome"] == outcome


def test_energy_and_pitch_can_identify_different_words():
    words = [dict(pitch_st=p, rms_db=v, frames=4, voiced_ms=0) for p, v in zip([0, 3, 1], [2, 0, 0])]
    left = wave.requested(words, 0, 1)
    right = wave.requested(words, 1, 0)
    assert left["winner"] == right["winner"] == 1
    assert left["energy_winner"] == right["energy_winner"] == 0
    assert left["outcome"] == "foil" and right["outcome"] == "target"
    assert left["relative_db"] == 2 and right["largest_other_st"] == 1


def test_neutral_clock_depends_on_both_identical_shams_and_ordered_occurrences():
    spans = [dict(start=i, end=i+10, vowel_start=i+2, vowel_end=i+8, text="key") for i in (0, 20)]
    control = dict(words=spans, samples=30, pcm_sha256="same")
    states = dict(neutral=control | dict(words=[]), sham_a=control, sham_b=control)
    assert wave.neutral_intervals(states, ["key", "key"]) == [(0, 10), (20, 30)]
    with pytest.raises(ValueError, match="differs"):
        wave.neutral_intervals(states | dict(sham_b=control | dict(pcm_sha256="different")), ["key", "key"])
    with pytest.raises(ValueError, match="disagree"):
        wave.neutral_intervals(states | dict(sham_a=control | dict(words=[])), ["key", "key"])
    with pytest.raises(ValueError, match="differ"):
        wave.neutral_intervals(states, ["key", "tea"])
    with pytest.raises(ValueError, match="interval"):
        wave.intervals(control | dict(words=spans[::-1]), ["key", "key"])


def test_wrong_occurrence_and_asr_dropout_do_not_steer_the_locator(monkeypatch, tmp_path):
    row = dict(
        id="one", pair="one-x", suite="repeated", voice="x", speed=1.0,
        words=["key", "key"], targets={"a": 0, "b": 1},
    )
    spans = [dict(start=i, end=i+2400, vowel_start=i+240, vowel_end=i+2160, text="key") for i in (0, 2400)]
    baseline = np.ones(4800, np.float32)
    base = dict(samples=len(baseline), pcm_sha256="baseline", words=spans)
    rendered = ("neutral", "native_a", "native_b", "sham_a", "sham_b")
    previous = {}
    items = {}
    for arm in rendered:
        item = base | dict(id=arm, arm=arm, status=arm.partition("_")[0])
        if arm == "neutral":
            item["words"] = []
        if arm.startswith("native"):
            item["pcm_sha256"] = arm
        items[arm] = item
        previous[arm] = item | dict(praat_a_st="", praat_b_st="")
    (tmp_path / "asr").mkdir()
    for key in ("baseline", "native_a", "native_b"):
        study.write_json(tmp_path / "asr" / (key + ".json"), {"pcm_sha256": key, "words": [dict(text="key")]})

    def measure(samples):
        f0 = track([100] * 10 + [samples[0] * 100] * 10)
        return wave.Signal(samples, f0, f0)

    monkeypatch.setattr(study, "arms", lambda panel: rendered)
    monkeypatch.setattr(study, "clip", lambda folder, row, arm: items[arm])
    monkeypatch.setattr(study, "waveform", lambda folder, item: baseline * (1 if item["pcm_sha256"] == "baseline" else 2))
    monkeypatch.setattr(wave.Signal, "measure", measure)
    pair = study.measure_pair(tmp_path, "held", row, previous, {})
    assert pair["native_a"]["outcome"] == "foil"
    assert pair["native_b"]["outcome"] == "target"
    assert pair["native_b"]["winner"] == 1 and pair["native_b"]["repeated"]
    assert not study.localized(pair, "native")
    summary = study.summarize([pair], "native", True)
    assert summary["dropout"] == dict(missing_target=2, missing_either=2, localized_despite_missing_target=1)
    assert summary["clock_replay"]["whisper"] == dict(both=0, measured=0)
    assert summary["clock_replay"]["fixed"] == dict(both=0, measured=1)
    previous["native_b"]["praat_a_st"] = "1.0"
    with pytest.raises(ValueError, match="reproduce"):
        study.measure_pair(tmp_path, "held", row, previous, {})


def test_clock_comparison_requires_both_targets_and_reports_missing():
    pair = dict(native_a=dict(fixed_a=5.75, fixed_b=10), native_b=dict(fixed_a=5, fixed_b=10.75))
    assert study.contrast(pair, "native", "fixed")
    pair["native_b"]["fixed_b"] = 10.74
    assert not study.contrast(pair, "native", "fixed")
    pair["native_a"]["fixed_a"] = None
    assert study.contrast(pair, "native", "fixed") is None


def test_development_control_gate_and_protocol_lock(monkeypatch, tmp_path):
    spec = dict(gate=dict(sham_false_localizations=0, pitch_only_required_pairs=4, pitch_only_total_pairs=8))
    data = dict(
        specification=study.sha(study.encode(spec).encode()),
        results=dict(sham=dict(both=dict(n=8), outcomes={"below_threshold": 16}), pitch=dict(both=dict(count=4, n=8))),
    )
    monkeypatch.setattr(study, "DEVELOPMENT", tmp_path / "dev.json")
    monkeypatch.setattr(study, "PROTOCOL", tmp_path / "frozen.json")
    monkeypatch.setattr(study, "specification", lambda: spec)
    study.write_json(study.DEVELOPMENT, data)
    study.run("freeze")
    assert study.read(study.PROTOCOL)["development_check"] == study.digest(study.DEVELOPMENT)
    with pytest.raises(ValueError, match="match the final"):
        study.freeze(spec | dict(changed=True))
    data["results"]["pitch"]["both"]["count"] = 3
    study.write_json(study.DEVELOPMENT, data)
    with pytest.raises(ValueError, match="controls"):
        study.run("evaluate")
    data["results"]["pitch"]["both"]["count"] = 5
    study.write_json(study.DEVELOPMENT, data)
    with pytest.raises(ValueError, match="changed"):
        study.run("evaluate")


@pytest.mark.parametrize(("override", "peak", "failure"), [
    ({}, 199, None),
    ({"immediate": 400}, 0, "headroom"),
    ({"backed": 4.499}, 0, "headroom"),
    ({"used": 100.1}, 0, "swap"),
    ({"outs": 3}, 0, "swap"),
    ({"free": 349.9}, 0, "pressure"),
    ({"level": 4}, 0, "pressure"),
    ({}, 200, "memory"),
])
def test_offline_measurement_limits(override, peak, failure):
    first = dict(immediate=401, backed=4.5, used=100, free=350, level=2, outs=2)
    assert guard.check(first, first | override, 100, peak, launch=True) == failure
