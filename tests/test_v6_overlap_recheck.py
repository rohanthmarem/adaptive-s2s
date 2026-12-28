import copy

import numpy as np
import pytest

from scripts import v6_overlap_recheck as testbed


def speech(kind="speech", first="what", second="what about", clock=(0.12, 0.09)):
    reference = ["what", "about"] if kind == "speech" else ["yeah", "okay"]
    rows = [testbed.pass_result(first, reference[:1], clock[0])]
    if second is not None:
        rows.append(testbed.pass_result(second, reference, clock[1]))
    return testbed.trial(kind, rows, " ".join(reference))


def test_recheck_uses_the_actual_floor_controller_without_overriding_early_yield():
    first = speech()
    assert first["check"] == 1
    assert first["echo_check"] == 0
    assert first["yield_s"] == pytest.approx(0.472)
    assert first["supported"]
    assert speech(first="yeah", second="no plans")["check"] == 2
    assert not speech(first="", second="no plans")["supported"]
    second = speech(first="", clock=(0.91, 0.06))
    assert second["check"] == 2 and second["echo_check"] == 0
    assert second["yield_s"] == pytest.approx(1.322)
    assert second["supported"]
    assert speech(first="yeah")["yield_s"] == pytest.approx(0.762)
    assert speech(first="", second=None)["yield_s"] is None
    assert speech(kind="ack", first="yeah", second="okay")["check"] == 0


def test_prefixes_follow_voice_grid_and_exclude_future_samples_and_words():
    audio = np.arange(19000, dtype=np.float32)
    seq = [
        (9000, 10330, "id", "what"),
        (14632, 15009, "id", "about"),
        (17000, 19800, "id", "later"),
    ]
    frames = list(testbed.windows(audio, seq))
    assert len(frames) == 2
    np.testing.assert_array_equal(frames[0][0], audio[:10432])
    np.testing.assert_array_equal(frames[1][0], audio[:15552])
    assert frames[0][1] == ["what"]
    assert frames[1][1] == ["what", "about", "later"]
    assert len(list(testbed.windows(audio, seq[:2]))) == 1
    assert len(list(testbed.windows(audio, [(9000, 19752, "id", "long")]))) == 2
    with pytest.raises(ValueError):
        list(testbed.windows(audio[:15551], seq))
    with pytest.raises(ValueError):
        list(testbed.windows(audio, [(9000, 14631, "id", "tiny")]))


def test_score_keeps_short_acknowledgments_all_misses_and_echoes():
    rows = [
        speech(),
        speech(first="", clock=(0.91, 0.06)),
        speech(first="yeah", second=None),
        speech("ack", "yeah", None),
        speech("ack", "well", "okay"),
        speech("ack", "", "okay"),
    ]
    result = testbed.aggregate(rows, 3)
    assert result["speech"] == {
        "n": 3,
        "eligible_for_second": 2,
        "cut_first": 1,
        "cut_second_only": 1,
        "never_cut": 1,
        "echo_cut": 0,
        "supported_cut": 2,
        "cut_by_one_second": 1,
        "yield_median_ms": pytest.approx(897.0),
        "yield_p95_ms": pytest.approx(1322.0),
    }
    assert result["ack"]["cut_first"] == result["ack"]["echo_cut"] == 1
    assert result["ack"]["supported_cut"] == 0
    assert result["ack"]["never_cut"] == 2
    assert result["first"]["n"] == 6
    assert result["second"]["n"] == 4
    all_short = [speech("ack", "", None), speech("speech", "", None)]
    short = testbed.aggregate(all_short, 1)
    assert short["second"]["n"] == 0 and short["speech"]["yield_median_ms"] is None
    assert result["first"]["p95_ms"] == pytest.approx(910.0)
    for invalid in (rows[:-1], rows * 2, []):
        with pytest.raises(ValueError):
            testbed.aggregate(invalid, 3)
    clone = copy.deepcopy(rows)
    clone[0]["kind"] = "unknown"
    with pytest.raises(ValueError):
        testbed.aggregate(clone, 3)


@pytest.mark.parametrize("bad", [float("nan"), -0.5, float("inf")])
def test_invalid_evidence_stops_at_ingest(bad):
    with pytest.raises(ValueError):
        testbed.pass_result("no", ["really"], bad)
    with pytest.raises(ValueError):
        testbed.trial("speech", [], "reference")
    with pytest.raises(ValueError):
        testbed.trial("speech", [testbed.pass_result("no", ["really"], 0.1)] * 3, "reference")


def test_content_support_requires_a_heard_non_acknowledgment():
    assert not testbed.pass_result("yeah completely invented", ["yeah", "please"], 0.1)["support"]
    assert not testbed.pass_result("moving forward", ["moving", "backwards"], 0.1)["support"]
    assert testbed.pass_result("Yeah, please.", ["please"], 0.1)["support"]
    assert not testbed.pass_result("Please please please", ["please"], 0.1)["support"]
    assert not testbed.pass_result("I'm sorry", ["I'm", "sitting"], 0.1)["support"]


def test_frozen_comparison_checks_order_timing_and_eligibility_before_contrasts():
    data = [
        speech("ack", "okay", None),
        speech(first="", second="what"),
        speech(),
        speech("ack", "yes", "okay"),
    ]

    def mock(mode):
        return {
            "mode": mode,
            "program": {"test": "ok"},
            "selection": "c" * 64,
            "rows": copy.deepcopy(data),
            "result": testbed.aggregate(data, 2),
        }

    captures = {mode: mock(mode) for mode in testbed.FALLBACKS}
    report = testbed.comparison(captures, "c" * 64, {"test": "ok"}, 2)
    assert report["versus_whisper"]["single"]["speech"]["gained"] == 0
    assert report["versus_whisper"]["single"]["speech"]["lost"] == 0
    sample = captures["single"]
    sample["rows"][1] = speech(first="", second="yeah")
    with pytest.raises(ValueError):
        testbed.comparison(captures, "c" * 64, {"test": "ok"}, 2)
    sample["result"] = testbed.aggregate(sample["rows"], 2)
    assert (
        testbed.comparison(captures, "c" * 64, {"test": "ok"}, 2)["versus_whisper"]["single"][
            "speech"
        ]["lost"]
        == 1
    )
    for field, value in (("selection", "b" * 64), ("mode", "whisper"), ("program", {})):
        changed = copy.deepcopy(captures)
        changed["single"][field] = value
        with pytest.raises(ValueError):
            testbed.comparison(changed, "c" * 64, {"test": "ok"}, 2)
    for field, value in (
        ("yield_s", 99.0),
        ("check", 2),
        ("supported", 1),
        ("echo_check", 3),
        ("cost", [0.01]),
    ):
        changed = copy.deepcopy(captures)
        changed["single"]["rows"][2][field] = value
        with pytest.raises(ValueError):
            testbed.comparison(changed, "c" * 64, {"test": "ok"}, 2)
    sample["rows"].reverse()
    with pytest.raises(ValueError):
        testbed.comparison(captures, "c" * 64, {"test": "ok"}, 2)
