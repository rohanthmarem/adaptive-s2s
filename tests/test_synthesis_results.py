import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import pytest


RESULTS = Path(__file__).resolve().parents[1] / "experiments/synthesis"


def check_pair(records, control, changes):
    assert records.keys() == control.keys()
    pairs = [(r, control[key]) for key, r in records.items()]
    by_text = defaultdict(list)
    for row, reference in pairs:
        by_text[row["spoken_digest_16"]].append(float(row["first_ms"]) - float(reference["first_ms"]))
    assert changes["unique_spoken_replies"] == len(by_text)
    medians = [median(deltas) for deltas in by_text.values()]
    assert changes["median_over_text_medians_ms"] == pytest.approx(median(medians), abs=0.001)
    assert changes["earlier_text_medians"] == sum(delta < 0 for delta in medians)
    assert changes["first_earlier"] == sum(float(r["first_ms"]) < float(c["first_ms"]) for r, c in pairs)
    for metric in ("first_ms", "first_after_confirm_ms", "onset_ms", "last_played_ms", "gap_ms"):
        delta = median(float(r[metric]) - float(c[metric]) for r, c in pairs)
        assert changes[metric]["p50"] == pytest.approx(delta, abs=0.001)
    for metric in ("cpu_ms", "synthesized_ms"):
        ratio = sum(float(r[metric]) for r, _ in pairs) / sum(float(c[metric]) for _, c in pairs)
        assert changes[metric + "_ratio"] == pytest.approx(ratio, abs=0.00001)
    delivered = sum(int(r["phrases"]) for r, _ in pairs)
    for metric, column in (("same_samples", "samples"), ("identical_pcm", "pcm_digest_16")):
        if changes[metric] == delivered:
            assert all(r[column] == c[column] for r, c in pairs)


def test_recorded_first_audio_and_playback_totals_use_paired_turns():
    report = json.loads((RESULTS / "m5.json").read_text())
    raw = (RESULTS / "turns.csv").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == report["turns_sha256"]
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in csv.DictReader(raw.decode().splitlines()):
        arm = grouped[row["study"]][row["arm"]]
        key = tuple(row[k] for k in ("case", "id", "round", "speed", "spoken_digest_16"))
        assert key not in arm
        arm[key] = row
        duration = 1000 * int(row["samples"]) / report["sample_rate_hz"]
        start = float(row["first_ms"])
        end = float(row["last_played_ms"])
        assert 0 <= float(row["first_after_confirm_ms"]) <= start <= float(row["onset_ms"]) <= end
        assert end == pytest.approx(start + float(row["gap_ms"]) + duration, abs=0.004)
    assert grouped.keys() == report["studies"].keys()
    for study, spec in report["studies"].items():
        arms = grouped[study]
        assert arms.keys() == spec["arms"].keys()
        audit = report["pcm_audit"]["studies"][study]
        assert audit["recordings"] == sum(len(rows) for rows in arms.values())
        assert audit["played_phrases"] == sum(m["delivered"] for m in spec["arms"].values())
        assert audit["phrase_frames"] == sum(int(r["samples"]) for records in arms.values() for r in records.values())
        for arm, metrics in spec["arms"].items():
            rows = arms[arm].values()
            assert len(rows) == spec["traces"] * spec["rounds"]
            assert sum(int(r["phrases"]) for r in rows) == metrics["delivered"]
            assert sum(int(r["discarded"]) for r in rows) == metrics["discarded_renders"]
            samples = sum(int(r["samples"]) for r in rows)
            seconds = sum(float(r["synthesized_ms"]) for r in rows) / 1000
            assert metrics["synthesis_rtf"] == pytest.approx(seconds * report["sample_rate_hz"] / samples, abs=0.00001)
            for control, changes in metrics.get("versus", {}).items():
                check_pair(arms[arm], arms[control], changes)
