import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_policy_check import Evaluation
from benchmark_policy_check_pairs import adjacent, all_pairs


def sample(utterances):
    rows = [
        {
            "meeting": speaker[0],
            "speaker": speaker,
            "team": speaker[0],
            "text": text,
            "start": start,
            "end": start + 10,
            "voice": {"score": score} if score is not None else {},
        }
        for speaker, text, start, _, score in utterances
    ]
    y = np.array([x[-2] for x in utterances])
    voice = np.array([x[-1] or 0 for x in utterances])
    return Evaluation(rows, y, np.zeros(len(y)), voice, 0.5, 0.5)


def test_same_speaker_rank_includes_every_cross_label_pair_and_averages_strata_equally():
    data = [
        ("a1", "yeah", 1, 1, 1),
        ("a1", "yeah", 20, 0, 0),
        ("a1", "yeah", 40, 0, 1),
        ("b2", "really", 1, 1, 0),
        ("b2", "really", 20, 0, 1),
        ("a2", "yeah", 50, 1, 1),
    ]
    result = all_pairs(sample(data), draws=500)
    assert result["comparisons"] == 3 and result["units"] == 5
    assert result["right_only"] == result["wrong_only"] == 1
    assert result["stratum_mean"] == 0.375
    assert result["comparison_mean"] == 0.5
    assert result["min_leave_one_phrase_out"] == 0
    assert all_pairs(sample(data[::-1]), draws=50)["stratum_mean"] == 0.375
    assert all_pairs(sample(data[:1])) == {"strata": 0}
    failed = sample(data)
    failed.words[0] = 1
    with pytest.raises(ValueError, match="Unmatched"):
        all_pairs(failed)


def test_recent_speech_placebo_uses_only_preceding_clear_same_speaker_and_length_units():
    ev = sample(
        [
            ("a1", "right", 30, 1, 1),
            ("a2", "yes", 20, 0, 1),
            ("a1", "no", 1, 0, 0),
            ("a1", "two words", 19, 1, 1),
            ("a1", "okay", 69, 0, 0),
            ("a1", "uh", 55, 1, None),
            ("a1", "okay", 75, 1, 1),
            ("a1", "okay", 590, 1, 0),
        ]
    )
    result = adjacent(ev)
    assert result["n"] == 2 and result["positive"] == 1
    assert result["aligned"]["ap"] == 1 and result["earlier"]["ap"] == 0.5
    assert result["aligned_vs_earlier"]["group_ci95"] is None


def test_donor_matching_can_also_hold_the_played_duration_within_twenty_percent():
    from benchmark_policy_check import shuffle_report

    ev = sample(
        [
            ("a1", "same", 10, 1, 1),
            ("a1", "also", 20, 0, 0),
            ("a1", "long", 40, 1, 1),
            ("a2", "same", 55, 0, 0),
            ("a1", "two words", 60, 0, 0),
        ]
    )
    for row, n in zip(ev.rows, (50, 52, 100, 52, 50), strict=True):
        row["voice"]["duration"] = np.log(n)
    assert shuffle_report(ev, draws=8)["n"] == 3
    matched = shuffle_report(ev, draws=8, match_duration=True)
    assert matched["n"] == 2 and matched["positive"] == 1
    assert matched["aligned"]["ap"] == 1 and matched["shuffled_mean"]["ap"] == 0.5
    ev.y[0] = 0
    assert shuffle_report(ev, draws=8, match_duration=True) == {"n": 2, "positive": 0}
