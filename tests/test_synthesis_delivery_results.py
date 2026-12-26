import base64
import csv
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from benchmark_synthesis_delivery import OUTPUT_RATE, STUDY, digest, locked_choice, rows
from check_synthesis_contour import waveform
from evaluate_synthesis_delivery import align, peak16, stage_records
from synthesis_study import PRIOR, PRIOR_MISSES, STRENGTHS, matched_arm, source_profile

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not os.environ.get("SYNTHESIS_DELIVERY_DIR"), reason="Choose the local delivery study"),
]


def test_holdout_keeps_frozen_selection_and_same_encoded_speed_style_and_length():
    profile, selection = locked_choice(STUDY)
    path = STUDY / "holdout"
    report = json.loads((path / "summary.json").read_text())
    assert report["config"]["selection_sha256"] == selection and report["config"]["profile"] == profile
    assert report["table_sha256"] == digest(path / "observations.csv")
    recordings, _ = stage_records("holdout")
    assert len(recordings) == 864
    for (key, arm), row in recordings.items():
        if not arm.startswith(("old_", "hold_", "both_")):
            assert row["control"] == 0
            continue
        align(recordings[key, matched_arm(arm)], row)
        baseline = recordings[key, "old_" + arm[-1]]["control"]
        factor = 1 if arm.startswith("old_") else STRENGTHS[source_profile(profile, row["phonemes"])]
        assert row["control"] == pytest.approx(baseline * factor)
    with (path / "observations.csv").open() as stream:
        all_rows = list(csv.DictReader(stream))
    for split in ("all", "unseen", "returning"):
        for arm in ("old", "hold", "both"):
            subset = [r for r in all_rows if (split == "all" or r["split"] == split) and r["arm"].startswith(arm + "_")]
            totals = report[split][arm]
            assert totals["new_whisper_errors"] == sum(int(r["whisper_new_edits"]) for r in subset)
            assert totals["ctc_worse_at_both_offsets"] == sum(
                min(int(r["ctc_new_edits"]), int(r["ctc_shifted_new_edits"])) > 0 for r in subset
            )
            assert totals["clips"] == len(subset)


def test_safety_records_cover_all_original_and_holdout_clips_and_every_native_correction():
    folder = STUDY / "levels"
    data = rows(folder / "observations.jsonl")
    summary = json.loads((folder / "summary.json").read_text())
    assert len(data) == len({(r["key"], r["arm"]) for r in data}) == 784 + 864 + 150
    assert Counter(r["stage"] for r in data) == {"prior": 784, "holdout": 864, "fresh": 150}
    checked = {r["protected"]: r for r in rows(folder / "contour/renders.jsonl")}
    for row in data:
        assert max(row["sample_after"], row["peak16_after"], row["peak32_after"]) < 1
        assert row["residual"] < 2e-7
        if row["changed"]:
            assert row["verified_native"] and row["gain_db"] < 0
            assert row["protected"] == checked[row["protected"]]["pcm_sha256"]
        else:
            assert row["original"] == row["protected"]
    assert summary["all"]["changed"] == sum(r["changed"] for r in data)
    assert summary["prior_bypassed"]["peak16_before"]["overrange"] == 21


def test_every_blinded_clip_matches_full_length_audio_and_shared_gain():
    profile, _ = locked_choice(STUDY)
    html = (STUDY / "listen.html").read_text()
    key = json.loads((STUDY / "listen-key.json").read_text())
    items = json.loads(html.split("const pairs = ", 1)[1].splitlines()[0])
    assert len(items) == len(key["trials"]) == 16
    assert Counter(t["candidate"] for t in key["trials"].values()) == {"A": 8, "B": 8}
    assert all(t["case"] not in html for t in key["trials"].values())
    earlier, _ = stage_records("development")
    later, _ = stage_records("holdout")
    for item in items:
        match = key["trials"][item["id"]]
        case = match["case"]
        for side in ("A", "B"):
            arm = match[side]
            if case in PRIOR_MISSES:
                base = PRIOR if arm == "old_h" else STUDY / "development"
                target = source_profile(profile, earlier[case, "fixed"]["phonemes"])
                clip = earlier[case, arm if arm == "old_h" else target + "_h"]
            else:
                base, clip = STUDY / "holdout", later[case, arm]
            expected = waveform(base, clip) * match["common_gain"]
            raw = base64.b64decode(item[side]["wav"], validate=True)
            pcm, rate = sf.read(io.BytesIO(raw), dtype="float32")
            assert rate == OUTPUT_RATE and peak16(pcm) < 1
            np.testing.assert_allclose(pcm, expected, atol=1 / 32768)
