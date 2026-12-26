import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import pytest
from rapidfuzz.distance import Levenshtein

from adaptive_s2s.textutil import tokens

STUDY = Path(__file__).resolve().parents[1] / "experiments/synthesis/contour"


@pytest.fixture(scope="module")
def study():
    report = json.loads(STUDY.with_suffix(".json").read_text())
    with STUDY.with_suffix(".csv").open() as stream:
        rows = list(csv.DictReader(stream))
    return report, rows


@pytest.fixture(scope="module", params=["main", "short", "transfer", "audit"])
def split(study, request):
    report, rows = study
    name = request.param
    texts = report["texts"][name]
    summary = report[name]
    cases = defaultdict(dict)
    for row in rows:
        if not row["key"].startswith(name + "-"):
            continue
        assert row["text"] == texts[int(row["index"])]
        assert row["arm"] not in cases[row["key"]]
        cases[row["key"]][row["arm"]] = row
    assert len(cases) == summary["blocks"] == len(texts) * 4
    assert all(set(case) == set(summary["arms"]) for case in cases.values())
    return summary, cases, report["peaks"][name]


def test_saved_study_counts_existing_audio_once_and_checks_both_offsets(study):
    report, rows = study
    assert len(set().union(*report["voices"].values())) == 12
    assert report["human_ratings"] == 0
    assert report["recognizers"]["ctc_shifted"] == report["recognizers"]["ctc"] | {"leading_silence_ms": 10}
    assert len(rows) == sum(len(texts) * 4 * 7 for texts in report["texts"].values())
    assert report["pooled"]["distinct_pcm"] == len({r["pcm_sha256"] for r in rows})
    assert report["pooled"]["renders"] == sum(report[name]["renders"] for name in report["texts"])


def test_pooled_timing_matches_original_speed_only_calls(study):
    report, rows = study
    both = [r for r in rows if r["arm"].startswith("both_")]
    for clock in ("wall_ms", "cpu_ms"):
        ratios = [float(r[clock]) / float(r["reference_" + clock]) for r in both]
        stock = report["pooled"]["directive_vs_original_speed_only"][clock]
        assert stock["paired_ratio"]["median"] == pytest.approx(statistics.median(ratios), abs=1e-6)
        total = sum(float(r[clock]) for r in both) / sum(float(r["reference_" + clock]) for r in both)
        assert stock["total_ratio"] == pytest.approx(total, abs=1e-6)


def test_saved_control_hashes_and_peak_audit_match_the_observations(split):
    summary, cases, peaks = split
    checks = summary["controls"]
    for field in ("stock_held_pcm_exact", "stock_held_inputs_exact", "stock_held_raw_exact", "stock_speed_input_changed"):
        assert checks[field] == 2 * len(cases)
    assert checks["negative_pcm_exact"] == len(cases)
    assert checks["neutral_and_speed_exact"] == 4 * len(cases)
    assert checks["active_total"] == checks["active_pcm_changed"] == peaks["active"]["clips"]
    assert checks["active_total"] + checks["bypassed_short_exact"] == 4 * len(cases)
    assert peaks["active"]["peak_16x"]["overrange"] == 0
    for case in cases.values():
        fixed = case["fixed"]
        assert fixed["negative_arm"].startswith("negative_")
        assert fixed["pcm_sha256"] == fixed["reference_pcm_sha256"] == fixed["negative_pcm_sha256"]
        for suffix in ("h", "u"):
            assert case["hold_" + suffix]["reference_pcm_sha256"] == fixed["pcm_sha256"]
            speed = case["speed_" + suffix]
            assert speed["pcm_sha256"] == speed["reference_pcm_sha256"]
            for choice, base in (("hold_" + suffix, "fixed"), ("both_" + suffix, "speed_" + suffix)):
                active, neutral = case[choice], case[base]
                assert active["engine_speed"] == neutral["engine_speed"]
                assert active["raw_samples"] == neutral["raw_samples"] == active["reference_raw_samples"]
                assert active["reference_pcm_sha256"] == neutral["pcm_sha256"]
                if float(active["control"]):
                    assert float(active["peak"]) < 1
                else:
                    assert active["pcm_sha256"] == neutral["pcm_sha256"]


def test_matched_opening_difference_and_warm_ratios_follow_the_observed_pairs(split):
    summary, cases, _ = split
    paired, shuffled = [], []
    ratios = {"wall_ms": [], "cpu_ms": []}
    for case in cases.values():
        for clock, values in ratios.items():
            for suffix in ("h", "u"):
                values.append(float(case["both_" + suffix][clock]) / float(case["speed_" + suffix][clock]))
        direct, gentle = case["hold_u"], case["hold_h"]
        if direct["opening_pitch_st"] and gentle["opening_pitch_st"]:
            effect = float(direct["opening_pitch_st"]) - float(gentle["opening_pitch_st"])
            paired.append(effect)
            shuffled.append(-effect if direct["swap"] == "True" else effect)
    contrast = summary["direct_minus_gentle_st"]["hold_opening"]
    assert statistics.mean(paired) == pytest.approx(contrast["paired"]["mean"], abs=2e-6)
    assert statistics.mean(shuffled) == pytest.approx(contrast["shuffled"]["mean"], abs=2e-6)
    for clock, values in ratios.items():
        timing = summary["directive_vs_same_graph_speed_only"][clock]
        assert timing["paired_ratio"]["median"] == pytest.approx(statistics.median(values), abs=1e-6)


def test_speaker_and_word_scores_recompute_from_all_transcripts(split):
    summary, cases, _ = split
    for arm, result in summary["arms"].items():
        group = [case[arm] for case in cases.values()]
        assert result["nearest_voice"] == sum(r["nearest_neutral_voice"] == r["voice"] for r in group)
        assert result["nearest_pooled"] == sum(r["pooled_voice"] == r["voice"] for r in group)
        assert result["retained_pooled"] == sum(
            r["pooled_voice"] == cases[r["key"]][result["compared_to"]]["pooled_voice"] for r in group
        )
        assert result["ctc_shifted"]["same_transcript"] == sum(
            tokens(r["ctc_transcript"]) == tokens(r["ctc_shifted_transcript"]) for r in group
        )
        for model in ("whisper", "ctc", "ctc_shifted"):
            words = sum(len(tokens(r["text"])) for r in group)
            errors = sum(Levenshtein.distance(tokens(r["text"]), tokens(r[model + "_transcript"])) for r in group)
            assert errors == result[model]["errors"]
            assert errors / words == pytest.approx(result[model]["wer"], abs=1e-6)
            if arm == "fixed" or model == "ctc_shifted":
                continue
            opposite = arm[:-1] + ("h" if arm.endswith("_u") else "u")
            shuffled = [case[opposite if case[arm]["swap"] == "True" else arm] for case in cases.values()]
            assigned = summary["shuffled_recognition"][arm][model]
            assert sum(int(r[model + "_errors"]) for r in shuffled) == assigned["errors"]


def test_saved_streaming_comparison_only_counts_confirmed_audio(study):
    report, _ = study
    for source in ("replay", "misses"):
        result = report["streaming"][source]
        matched = result["preview"]["relative_to"]["confirmed"]
        assert result["config"]["cpu_threads"] == 1
        assert result["config"]["graph"] == report["backends"]["contour"]["manifest"]["graph_sha256"]
        assert matched["identical_pcm"] == matched["phrases"] == result["preview"]["delivered"]
        assert result["preview"]["pairs"] == result["confirmed"]["pairs"] == result["speed_only"]["pairs"]
        pairs = defaultdict(dict)
        for row in result["observations"]:
            assert row["first_ms"] >= row["first_confirmed_ms"]
            pairs[row["id"], row["speed"]][row["arm"]] = row
        assert len(pairs) == result["preview"]["pairs"]
        change = []
        delays = []
        for pair in pairs.values():
            assert pair["preview"]["pcm_sha256"] == pair["confirmed"]["pcm_sha256"]
            change.append(pair["preview"]["pcm_sha256"][0] != pair["speed_only"]["pcm_sha256"][0])
            delays.append(pair["preview"]["first_ms"] - pair["confirmed"]["first_ms"])
        assert sum(change) == result["first_changed_vs_speed_only"]
        assert statistics.median(delays) == pytest.approx(matched["first_ms"]["p50"], abs=0.00051)
