import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from benchmark_synthesis_contour import SPEAKERS, TEXTS, VOICES, blocks, schedule, suite_steps
from check_synthesis_contour import acoustics, ctc_input, matched, recognize, validated
from inkling_duplex.speech import OUTPUT_RATE
from replay_synthesis_contour import ARMS, Delivery, cases
from summarize_synthesis_contour import (
    compare_voices, contrasts, controls, listening_gain, nearest_voices, offset_control, paired_timing, shuffled_recognition,
    unmatched_peak,
)


def test_suite_interleaves_each_render_once_and_runs_analysis_after_synthesis(tmp_path):
    steps = list(suite_steps(tmp_path))
    coverage = {}
    for script, backend, *args in steps[:-7]:
        assert script == "benchmark_synthesis_contour.py"
        config = dict(zip(args[::2], args[1::2], strict=True))
        seen = coverage.setdefault((config["--split"], backend), [])
        seen.extend(range(int(config["--start"]), int(config["--stop"])))
    for split in TEXTS:
        expected = list(range(len(blocks(split))))
        assert coverage[split, "contour"] == coverage[split, "reference"] == expected
    assert [step[1] for step in steps[-7:-1]] == ["peaks", "ctc", "whisper", "ctc_shifted", "replay", "misses"]
    assert steps[-1][0] == "summarize_synthesis_contour.py"


@pytest.mark.parametrize("split", TEXTS)
def test_crossover_balances_each_text_and_voice_and_matches_reference_speed(split):
    records = blocks(split)
    assert records == blocks(split)
    voices = SPEAKERS[split]
    assert len(set().union(*SPEAKERS.values())) == 12
    for key, categories in (("text", TEXTS[split]), ("voice", voices)):
        for name in categories:
            swaps = [r["swap"] for r in records if r[key] == name]
            assert len(swaps) == 2 * sum(swaps)
    cases = {}
    for backend in ("reference", "contour"):
        for _, block, arm, style in schedule(split, backend):
            case = cases.setdefault((backend, block["key"]), {})
            assert arm not in case
            case[arm] = style
    for record in records:
        source, target = (cases[b, record["key"]] for b in ("reference", "contour"))
        assert len(source) == 5 and len(target) == 8
        for direction in ("h", "u"):
            assert source["hold_" + direction] == target["hold_" + direction]
            assert target["hold_" + direction].speed == 1
            assert source["speed_" + direction] == target["both_" + direction]
            assert source["speed_" + direction].speed == target["speed_" + direction].speed


def tone(frequency, gain=0.3):
    return (gain * np.sin(2 * np.pi * frequency * np.arange(OUTPUT_RATE) / OUTPUT_RATE)).astype(np.float32)


@pytest.mark.parametrize("hz", [85, 120, 217, 290, 420])
def test_pitch_from_waveforms_checks_real_changes_independently_of_gain_and_silence(hz):
    fixed = acoustics(tone(hz), 0, OUTPUT_RATE)
    up = acoustics(tone(hz * 2 ** (1 / 12), 0.15), 0, OUTPUT_RATE)
    assert np.median(fixed["f0"]) == pytest.approx(hz, abs=0.1)
    assert up["rms_db"] - fixed["rms_db"] == pytest.approx(-6.02, abs=0.04)
    change = matched(fixed, up)
    assert change["opening_st"] == pytest.approx(1, abs=0.03)
    assert change["end_st"] == pytest.approx(1, abs=0.03)
    assert fixed["clipped"] == 0 and acoustics(tone(hz, 1.1), 0, OUTPUT_RATE)["clipped"] > 0
    assert fixed["peak_4x"] == pytest.approx(0.3, abs=0.001)
    with pytest.raises(ValueError, match="speech"):
        acoustics(np.zeros(OUTPUT_RATE, np.float32), 0, OUTPUT_RATE)


def test_joint_pitch_comparison_uses_untrimmed_frame_positions():
    t = np.arange(2 * OUTPUT_RATE) / OUTPUT_RATE
    chirp = (0.2 * np.sin(2 * np.pi * (98 * t + 37 * t**2))).astype(np.float32)
    left = acoustics(chirp, 0, len(chirp))
    right = acoustics(chirp[1024:-512], 1024, len(chirp))
    result = matched(left, right)
    assert abs(result["opening_st"]) < 0.003 and abs(result["end_st"]) < 0.003
    with pytest.raises(ValueError, match="aligned"):
        matched(left, acoustics(chirp[:-2000], 0, len(chirp) - 2000))


def test_trim_audit_uses_only_the_nonoverlapping_samples_at_each_edge():
    a = 4, np.array([0.001, 0.55, 0.89, 0.1])
    b = 5, np.array([0.54, 0.91, 0.07, 0.0001])
    assert unmatched_peak(a, b) == pytest.approx(-60)
    assert unmatched_peak(b, a) == pytest.approx(-60)
    assert unmatched_peak(a, a) is None


def test_word_error_scoring_keeps_real_recognition_errors():
    scores = recognize("Where is the next train?", "where's the next Train.")
    assert scores["words"] == 5 and scores["errors"] == 2
    assert recognize("Which one?", "which one!")["errors"] == 0
    amounts = recognize("Forty or fourteen?", "40 or 14")
    assert amounts["errors"] == 2 and amounts["number_normalized_errors"] == 0
    assert recognize("Fifty, not fifteen.", "15 not 50")["number_normalized_errors"] == 2


def test_recognition_offset_control_keeps_every_sample_and_changes_only_padding():
    original = ctc_input(tone(197))
    shifted = ctc_input(tone(197), shifted=True)
    assert len(shifted) == len(original) + 160
    assert not np.any(shifted[:160])
    np.testing.assert_array_equal(shifted[160:], original)


def test_recognition_offset_control_does_not_replace_a_worse_transcript():
    def row(key, original, shifted):
        return dict(
            key=key, ctc_transcript=original, ctc_shifted_transcript=shifted, ctc_words=1,
            ctc_errors=int(original != "right"), ctc_shifted_errors=int(shifted != "right"),
        )

    reference = {k: row(k, "right", "right") for k in (1, 2)}
    group = [row(1, "ride", "right"), row(2, "ride", "ride")]
    audit = offset_control(group, reference)
    assert audit["same_transcript"] == 1 and audit["worse_at_both_offsets"] == 1
    assert audit["errors"] == 1 and audit["words"] == 2
    assert sum(r["ctc_errors"] for r in group) == 2


def test_listening_copies_share_headroom_even_when_sample_peaks_hide_overload():
    t = np.arange(2400)
    loud = (1.16 * np.sin(0.5 * np.pi * t + 0.25 * np.pi) * np.hanning(len(t))).astype(np.float32)
    quiet = loud * 0.25
    assert np.max(np.abs(loud)) < 1
    assert listening_gain([quiet]) == 1
    assert listening_gain([quiet, loud, quiet]) == pytest.approx(0.98 / 1.16, abs=0.001)


def test_partial_or_stale_benchmark_cannot_be_summarized(tmp_path):
    (tmp_path / "contour").mkdir()
    (tmp_path / "contour/renders.jsonl").write_text(json.dumps({"file": "invalid.wav"}) + "\n")
    with pytest.raises(ValueError):
        validated(tmp_path, "main")


def test_shuffling_reuses_pairs_with_balanced_random_assignment():
    records = []
    for block in blocks("main"):
        for mode in ("hold", "speed", "both"):
            for suffix, change in (("h", -1), ("u", 1)):
                records.append(dict(**block, arm=f"{mode}_{suffix}", opening_pitch_st=90 + change, end_pitch_st=90))
    result = contrasts(records)
    for mode in ("hold", "speed", "both"):
        assert result[mode + "_opening"]["paired"]["mean"] == 2
        assert result[mode + "_opening"]["shuffled"]["mean"] == 0
        assert result[mode + "_end"]["paired"]["mean"] == 0


def test_shuffled_recognition_reassigns_existing_clips_without_growing_the_sample():
    data = []
    for i, swap in enumerate((True, False)):
        for suffix, errors in (("h", i), ("u", i + 3)):
            data.append(dict(
                arm="hold_" + suffix, swap=swap, whisper_words=5, whisper_errors=errors,
                ctc_words=5, ctc_errors=errors + 1,
            ))
    result = shuffled_recognition(data)
    assert result["hold_h"]["whisper"] == {"words": 10, "errors": 4, "wer": 0.4}
    assert result["hold_u"]["ctc"] == {"words": 10, "errors": 6, "wer": 0.6}
    assert len(result) == 2


def test_neutral_guard_checks_raw_and_played_audio_and_exact_style_inputs():
    case = {}
    for backend in ("reference", "contour"):
        for j, _, arm, _ in schedule("main", backend):
            if j:
                break
            key = backend, arm
            case[key] = dict(
                arm=arm, file=arm, pcm_sha256="audio", raw_sha256="raw", raw_samples=2400, samples=1200,
                control=0 if backend == "contour" else None, native_peak=0.7, gain=1,
                input_sha256=dict(tokens="text", style="voice", speed="one"),
            )
    assert controls({"one": case})["stock_held_pcm_exact"] == 2
    for field in ("raw_sha256", "pcm_sha256"):
        fixed = case["contour", "fixed"]
        old = fixed[field]
        fixed[field] = "different"
        with pytest.raises(ValueError, match="mismatch"):
            controls({"one": case})
        fixed[field] = old
    case["contour", "both_u"]["input_sha256"]["style"] = "new"
    with pytest.raises(ValueError, match="Differing style"):
        controls({"one": case})


def test_speaker_proxy_never_enrolls_the_query_sentence():
    rows = [
        dict(text=text, index=i, voice=voice, arm="fixed", embedding=np.array([10 * j + i]))
        for i, text in enumerate(("one", "two")) for j, voice in enumerate(VOICES)
    ]
    rows[0]["embedding"] = np.array([9.8])
    compare_voices(rows, rows)
    assert rows[0]["nearest_neutral_voice"] == VOICES[1]
    assert rows[0]["same_text_voice"] == VOICES[0]
    alternative = dict(voice="a fifth voice", arm="fixed", embedding=np.array([9.81]), text="different")
    styled = dict(alternative, arm="hold_h", voice="decoy", embedding=np.array([9.8]))
    assert next(nearest_voices(rows, rows + [alternative, styled]))[0] == alternative["voice"]


def test_timing_includes_pressure_holds_and_keeps_the_two_directions_together():
    groups = {}
    for index in range(4):
        case = {}
        for j, arm in enumerate(("speed_h", "speed_u", "both_h", "both_u")):
            start = 4 * index + j
            case["contour", arm] = dict(
                text=str(index // 2), started=start, stopped=start + 0.6, backend="contour", file=arm,
                wall_ms=600 if start == 2 else 100, cpu_ms=100,
            )
        groups[index] = case
    stats = paired_timing(groups, [(2.05, 2.55), (17, 18)])
    assert len(stats["holds_included"]) == 1
    assert stats["holds_included"][0]["pause_ms"] == pytest.approx(500)
    assert stats["wall_ms"]["paired_difference"]["max"] == 500
    assert stats["cpu_ms"]["paired_ratio"]["n"] == 8
    assert stats["cpu_ms"]["resampled_text_median_ratio_95"] == [1, 1]
    for case in groups.values():
        for arm in ("speed_h", "speed_u"):
            case["reference", arm] = case["contour", arm] | {"backend": "reference", "cpu_ms": 80}
    stock = paired_timing(groups, [], baseline="reference")
    assert stock["cpu_ms"]["paired_ratio"]["median"] == 1.25
    assert stock["cpu_ms"]["total_ratio"] == 1.25


@pytest.mark.parametrize("source", ("replay", "misses"))
def test_preview_replay_balances_order_and_forwards_the_original_delivery_and_cancellation(source):
    grouped = {}
    for trace, repeat, arm, style in cases(source):
        grouped.setdefault((trace["id"], repeat), {})[arm] = style
    first = [next(iter(order)) for order in grouped.values()]
    assert {first.count(arm) for arm in ARMS} == {len(grouped) // 3}
    for group in grouped.values():
        assert set(group) == set(ARMS)
        assert group["confirmed"] == group["preview"]
        assert group["speed_only"].speed == group["preview"].speed
        assert group["speed_only"].instruct != group["preview"].instruct

    class Voice:
        def synthesize(self, text, style):
            return text, style

        def cancel(self):
            self.cancelled = True

    speaker = Voice()
    delivery = Delivery(speaker, group["preview"])
    assert delivery.synthesize("Hello", group["speed_only"]) == ("Hello", group["preview"])
    delivery.cancel()
    assert speaker.cancelled
