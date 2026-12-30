import pytest

from scripts import reasoning_readback_lock as lock
from scripts import reasoning_readback_prepare as refusal


def test_refusal_uses_committed_aggregates_only(monkeypatch):
    plan, _, history = lock.chain("prepare")
    monkeypatch.setattr(lock, "archive", lambda *_: pytest.fail("Archive access"))
    result = refusal.evaluate(plan, history)
    assert not result["pass"] and not result["audio_accessed"] and not result["selection"]
    assert result["predictions"] == 0
    assert result["minimum_speaker_upper_bound_pairs"] == 25
    assert result["minimum_worst_unusable_fraction"] == 0.5
    assert result["unusable_fraction_limit"] == 0.3
    assert result["full_intersections"] == 2
    assert result["documented_intersections"] == [0, 0]
    assert result["six_word_matches"] == 0
    assert set(result["stop"]) == {"speaker_capacity", "documented_list_support",
                                   "no_unexpected_full_intersection", "word_support"}


def test_boundary_is_inclusive_and_cannot_be_used_as_a_pass():
    plan = {"population": {"speakers": 2, "target_pairs_per_speaker": 50, "forced_train_lists": [],
                           "max_unusable_pair_fraction_each": 0.30, "train": {"pairs": 6},
                           "held": {"pairs": 4}}}
    data = {"metadata": {"speakers": 2, "rows_per_speaker": {"70": 1, "71": 1},
                         "pairwise_list_intersection": {}, "known_list_intersections": []},
            "lexical_coverage": {"words": {"six_match": 20}}}
    result = refusal.audit(plan, data)
    assert not result["pass"] and result["stop"] == []
    data["metadata"]["rows_per_speaker"] = {"69": 1, "70": 1}
    assert refusal.audit(plan, data)["stop"] == ["speaker_capacity"]


def test_changed_census_rejected():
    plan, _, history = lock.chain("prepare")
    history["census"]["archives"]["alignment"]["sha256"] = "0" * 64
    with pytest.raises(lock.Stop, match="schema_mismatch"):
        refusal.evaluate(plan, history)
