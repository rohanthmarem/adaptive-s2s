from dataclasses import replace

import numpy as np
import pytest

from scripts.ears_focus_guard import Sample
from scripts.ears_locator.__main__ import authorized
from scripts.ears_locator.analysis import asr_errors, choose, evaluation, rescue, retrieve, summary
from scripts.ears_locator.corpus import Trials, envelope, partitions
from scripts.ears_locator.guard import limits
from scripts.ears_locator.search import ARMS, N_TEXT, Pronounce, Search, Term, exact, features, select, timing


def phones(text):
    return tuple({"read": "riid", "reed": "riid", "bread": "bred"}.get(text, text))


def example(levels):
    return Search(("reed", "bread"), ((0., .3), (.3, .6)), np.arange(60) / 100, levels, phones)


def test_lexical_and_phone_controls_are_independent_of_waveform_level():
    loud = example(np.full(60, -10.))
    quiet = example(np.r_[np.full(30, -87.), np.full(30, -10.)])
    target = Term.build(("read",), phones)
    left, right = [features(target, x.bank[0]) for x in (loud, quiet)]
    assert left[:N_TEXT] == right[:N_TEXT] and left[N_TEXT:] != right[N_TEXT:]
    assert left[3] == 1. and left[0] < 1.
    assert exact(loud.words, ("read",)) is None
    assert exact(loud.words, ("reed", "bread")) == (0, 2, 1.)
    rule = {"intercept": -4., "coefficients": [0., 0., 0., 8.]}
    models = dict.fromkeys(("text", "duration", "checked"), rule)
    proposals = [x.proposals(("read",), models) for x in (loud, quiet)]
    assert proposals[0]["text"] == proposals[1]["text"]
    assert proposals[0]["duration"] == proposals[1]["duration"]
    assert proposals[0]["checked"] != proposals[1]["checked"]
    assert select(proposals[1], {"checked": .9})["checked"] is None
    assert example(np.full(60, -120.)).proposals(("read",), models)["checked"] is None
    assert not any(loud.proposals((), models).values())


def test_search_retains_real_spans_with_gaps_and_rejects_overlaps():
    query = Search(("ice", "cream"), ((0., .18), (.20, .5)), np.arange(50) / 100, np.ones(50), phones)
    assert [seg.times for seg in query.bank] == [(0., .18), (0., .5), (.2, .5)]
    with pytest.raises(ValueError):
        Search(("ice", "cream"), ((.1, .3), (.2, .4)), [.2], [1.], phones)


def test_time_overlap_and_center_gate_do_not_reward_wrong_occurrences():
    times = [(0., .2), (.9, 1.3)]
    hit = timing((.88, 1.24), times)
    assert hit["hit"] and hit["center_ms"] == pytest.approx(40)
    assert not timing((.48, .7), times)["hit"]
    assert not timing((.1, .101), times)["hit"]
    assert not timing((.90, 1.8), times)["hit"]


def test_abstentions_and_incorrect_intervals_remain_in_denominators():
    rows = [{"kind": k} for k in ("present", "present", "present", "near", "random", "homophone")]
    good, bad = timing((.3, .5), [(.3, .49)]), timing((.4, .9), [(0., .2)])
    metrics = summary(rows, [good, bad, None, {"hit": False}, None, {"hit": False}], True)
    assert metrics["precision"] == .25 and metrics["recall"] == 1 / 3
    assert metrics["wrong_location"] == 1 and metrics["missed"] == 1
    assert metrics["near_fpr"] == 1 and metrics["random_fpr"] == 0
    assert metrics["center_ms"]["n"] == 2 and metrics["edges_ms"]["n"] == 4


def test_absent_and_confusing_terms_use_fit_vocabulary_only():
    vocabulary = tuple("abcdefghijklmnopqrstuvwxyz")
    trials = Trials([{"words": vocabulary}], phones)
    row = {"id": "dummy", "words": ["k", "t", "p", "new"],
           "reference": [(0., .2), (.2, .4), (.4, .6), (.6, .9)]}
    generated = list(trials.queries(row))
    assert generated == list(trials.queries(row))
    assert len(generated) == 15
    assert len({q for _, q, _ in generated}) == len(generated)
    for kind, q, references in generated:
        assert bool(references) == (kind == "present")
        if not references:
            assert (set(q) - set(row["words"])) <= set(vocabulary)
            assert set(q) - set(row["words"])


def test_thresholds_use_calibration_precision_and_negative_types():
    rows = []
    for i in range(130):
        kind = ("present", "near", "random")[i % 3]
        hit = kind == "present"
        candidate = {"hit": hit, "score": .8 if hit else .6}
        if hit:
            candidate.update(timing((0., .2), [(0., .2)]))
        rows.append({"team": i % 5, "query_ms": .25, "words": 1, "kind": kind,
                     "candidates": dict.fromkeys(ARMS[:-1], candidate)})
    chosen = choose(rows, "checked")
    assert chosen["qualified"] and chosen["cut"] == .61
    result = evaluation(rows, [.1, .2], {"checked": .61})
    assert result["metrics"]["all"]["checked"]["precision"] == 1.
    assert result["metrics"]["all"]["current"]["precision"] < .5
    assert result["pairs"]["checked_minus_text"]["cluster_ci95"] == [0., 0.]
    assert rescue(rows)["cut"] > 1.
    for row in rows:
        row["candidates"]["current"] = None
    assert rescue(rows)["cut"] == .61
    decision = select({"current": None, "checked": (0, 1, .7)}, {"checked": .6, "rescue": .8})
    assert decision["expand"] and not decision["rescue"]


def test_train_only_speaker_disjoint_fixed_split():
    roster = [{"split": "train", "meeting": i, "team": i, "speakers": {"a": str(i)}} for i in range(21)]
    rows = [dict(kind="ami", split="train", id=i, pcm=i, meeting=i, team=i) for i in range(21)]
    groups = partitions(rows + [{"kind": "ami", "split": "validation"}], roster)
    assert list(map(len, groups.values())) == [10, 4, 7]
    a, b = [groups[k][0]["meeting"] for k in ("fit", "verify")]
    roster[a]["speakers"] = roster[b]["speakers"]
    with pytest.raises(ValueError, match="speaker"):
        partitions(rows, roster)


def test_680_mib_guard_stops_before_system_contention():
    current = Sample(8., 800., 1000., 8, 1)
    assert limits(current, current, 992., 679.) is None
    assert limits(current, current, 992., 680.) == "worker_memory"
    assert limits(current, current, 991.9) == "swap"
    for change in ({"level": 2}, {"available_gib": 7.99}, {"free_swap_mib": 799}, {"swapouts": 9}):
        assert limits(replace(current, **change), current, 1000.)


def test_synthetic_cache_retrieval_includes_homophone_and_asr_miss():
    times, levels = envelope(np.full(16000, .125, dtype=np.float32))
    assert np.allclose(levels, 20 * np.log10(.125))
    assert times[0] == .03 and times[-1] == .97
    reference = {"id": "x", "team": 3, "words": ["read"], "reference": [(0., .3)]}
    cache = {"words": ["reed"], "spans": [(0., .3)], "times": times, "levels": levels}
    examples = [(reference, cache), (reference, cache | {"words": [], "spans": []})]
    trials = Trials([{"words": ["reed", "cat", "dog"]}], phones)
    model = {"intercept": -2., "coefficients": [0., 0., 0., 5.]}
    results, setup = retrieve(examples, trials, dict.fromkeys(("text", "duration", "checked"), model))
    assert asr_errors(examples) == dict(words=2, empty_turns=1, replace=1, delete=1, word_error_rate=1.)
    assert len(results) == 6 and len(setup) == 2
    assert results[0]["candidates"]["phones"]["hit"] and not results[0]["candidates"]["exact"]
    assert results[1]["kind"] == "homophone" and results[1]["nearest_reference"] == 1.
    assert not any(results[3]["candidates"].values())
    assert not choose(results, "checked")["qualified"]
    report = evaluation(results, setup, dict.fromkeys(("text", "duration", "checked", "phones"), .8))
    checked = report["metrics"]["all"]["checked"]
    assert checked["homophone_n"] == 2 and checked["homophone_accepted"] == 1
    assert checked["recall"] == .5 and checked["closest_absent_fpr"] == .5


def test_local_english_dictionary_splits_ipa_phones_and_normalizes_stress():
    pytest.importorskip("espeakng_loader")
    pronounce = Pronounce()
    assert pronounce("see") == pronounce("sea") and len(pronounce("see")) == 2
    assert len(pronounce("five")) == 3
    with pytest.raises(ValueError):
        pronounce("five ducks")


def test_requires_guard_for_measured_stages(monkeypatch):
    monkeypatch.delenv("LOCATOR_SUPERVISOR", raising=False)
    with pytest.raises(SystemExit, match="guarded worker"):
        authorized()
