import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from benchmark_policy_rank import compare, partitions, response_levels, speaker, stress


def pair(example, split, person, recording, start=0):
    return {
        "pair_id": example,
        "corpus": "sbc",
        "split": split,
        "speaker": person,
        "meeting": recording,
        "spans": [[start, start + 1], [start + 2, start + 3]],
    }


def test_speaker_recording_and_turn_partitions():
    training = pair("a", "train", "SBC044_s0", "first")
    same_voice = pair("b", "test", "SBC059_s0", "second")
    held = same_voice | {"speaker": "other"}
    assert speaker(training) == speaker(same_voice)
    assert partitions([training, held])["test"] == [held]
    for data in (
        [training, same_voice],
        [training, held | {"meeting": "first"}],
        [held, held],
        [held, held | {"pair_id": "third"}],
    ):
        with pytest.raises(ValueError):
            partitions(data)


def test_ranked_spans_are_never_inferred_from_hidden_conditions():
    scores = np.array([[[0.65, 0.1], [0.96, 0.2]], [[0.3, 0.7], [0.87, 0.8]]])
    q = SimpleNamespace(ranking_hesitation_high_thr=0.6447, ranking_urgency_high_thr=0.6827)
    tag, ranked = response_levels(scores, q)
    assert tag.tolist() == [[2, 2], [0, 1]]
    assert ranked.tolist() == [[1, 2], [0, 1]]
    examples = [pair("a", "test", "aa", "left"), pair("b", "test", "bb", "right")]
    result = compare(examples, tag, ranked, ["B", "tie"])
    assert result["n"] == 1
    assert result["tag_only"]["pair_accuracy_half_for_ties"] == 0.5
    assert result["ranked"]["pair_accuracy_half_for_ties"] == 1
    assert result["automatic_question_only"]["ranked"] == 1
    assert result["swapped"]["pair_accuracy_half_for_ties"] == 0
    assert result["missing"]["pair_accuracy_half_for_ties"] == 0.5
    assert compare(examples, tag, ranked, ["unclear", None]) == {"n": 0}


def test_stress_intervention_is_exactly_counted_once_per_transcript():
    results = stress([" That sounds fine.", "That sounds fine.", "Waiting.", ""])
    assert results["distinct_transcripts"] == 2
    assert results["without_history"]["automatic"] == 0
    assert results["artificial_proposal"]["by_action"] == {"clarify": 1}
