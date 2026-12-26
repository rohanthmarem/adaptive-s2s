from types import SimpleNamespace

import numpy as np
import pytest

from scripts.v6_voice_replay import decisions, summarize


def test_clarification_is_scored_only_where_evidence_reaches_the_model():
    def turn(good, hint, high):
        return SimpleNamespace(
            formatted="sample hesitation=high" if high else "sample evidence=noisy",
            spans=[SimpleNamespace(evidence="good" if good else "noisy", ranking_active=good)],
            style=SimpleNamespace(clarify_hint=hint),
            ranking_logits={"hesitation": 0.6},
        )

    observed = decisions(turn(True, True, True))
    assert observed["suffix"] and observed["style"]
    missing = decisions(turn(False, False, False))
    assert not missing["good"]
    assert not missing["suffix"]
    with pytest.raises(ValueError):
        decisions(turn(False, False, True))


def test_rank_does_not_count_abstention_or_failed_threshold_as_correct_action():
    data = [
        {"good": True, "suffix": True, "style": True, "hesitation": .6},
        {"good": True, "suffix": True, "style": False, "hesitation": .5},
        {"good": True, "suffix": True, "style": True, "hesitation": .4},
        {"good": False, "suffix": False, "style": False, "hesitation": .25},
    ]
    pairs = np.array([[0, 1], [2, 3]])
    record = summarize(pairs, data)
    assert record["rank"] == 1
    assert record["covered"] == 1
    assert record["suffix"]["both"] == 0
    assert record["style"]["both"] == 1
    assert record["suffix"]["firm_positive"] == 1
    with pytest.raises(ValueError):
        summarize(pairs, data[:-1])
