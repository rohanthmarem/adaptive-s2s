import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from policy_reply_pilot.rematch import endpoint, maximum, rebuild


def sample(key, label, prior=("east", "west"), **kwargs):
    return {
        "id": key, "text": "which way", "speaker": 1, "role": "g", "frames": 4000,
        "target": 0, "next_reply": label, "prior": prior, "partner": prior[1], "dialogue": 2,
        "group": 4, "overlap_frames": 0,
    } | kwargs


def test_rematch_uses_both_channels_instead_of_one_or_matching_the_missing_history():
    rows = [
        sample("a", 1), sample("b", 0, ("north", "west")),
        sample("c", 1, ("", "")), sample("d", 0, ("", "")),
    ]
    audit = maximum(rows, "next_reply")
    assert audit["original"]["pairs"] == 2
    assert audit["same_prior"]["unrestricted"]["pairs"] == 1
    assert audit["same_nonempty_partner_prior"]["clean_duration"]["pairs"] == 1
    assert audit["same_any_nonempty_prior"]["unrestricted"]["pairs"] == 0


def test_matching_before_exclusion_can_underestimate_eligible_pairs():
    rows = [
        sample("a", 1), sample("b", 0, overlap_frames=5), sample("c", 0, frames=5000),
        sample("d", 1, role="f"), sample("e", 1, speaker=2), sample("f", None),
    ]
    assert rebuild(rows, "target") == []
    assert rebuild(rows, "next_reply") == [(rows[0], rows[1])]
    assert maximum(rows, "next_reply")["same_both_nonempty_prior"]["clean_duration"]["pairs"] == 1
    rows[2]["frames"] += 1
    assert maximum(rows, "next_reply")["same_both_nonempty_prior"]["clean_duration"]["pairs"] == 0


def test_completed_turn_and_overlapping_turn_have_different_eligibility():
    assert endpoint("Mm-hmm.", False) == "endpoint"
    assert endpoint("Mm-hmm.", True) == "turn_ignored"
    assert endpoint("Go further north.", True) == "endpoint"
