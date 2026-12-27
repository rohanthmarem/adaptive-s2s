import pytest

from scripts import v6_recorded_score as scoring


def sample(arm="audio"):
    refs = ("Who arrived?", "Did someone arrive?")

    def construct(i):
        record = {
            "speaker": "MALE",
            "predicate": "arrive",
            "script": "누구 도착했나요",
            "act": ("wh", "yn")[i],
            "reference": refs[i],
            "transcript": "누구 도착했나요",
            "outputs": {},
        }
        for k in scoring.ARMS:
            idx = i if k == arm else (1 - i if k == "swapped" else 0)
            record["outputs"][k] = {"generated": refs[idx], "spoken": refs[idx], "limited": False}
        return record

    return [construct(i) for i in range(2)]


def test_both_readings_must_prefer_their_own_reference():
    rows = sample()
    assert scoring.paired(*rows, "audio", "spoken") == 1
    assert scoring.paired(*rows, "swapped", "spoken") == 0
    assert scoring.paired(*rows, "text", "spoken") == 0
    assert scoring.paired(*rows, "zero", "spoken") == 0
    rows[1]["outputs"]["audio"]["spoken"] = ""
    assert scoring.paired(*rows, "audio", "spoken") == 0
    assert scoring.paired(*rows, "audio", "generated") == 1
    rows[1]["reference"] = rows[0]["reference"]
    assert scoring.paired(*rows, "audio", "generated") == 0


def test_cluster_paired_summary_does_not_average_reader_percentages(monkeypatch):
    trials = scoring.outcomes(sample())
    assert len(trials) == 1 and trials[0]["same"] and trials[0]["wh_yn"]
    control = scoring.outcomes(sample())[0]
    control["predicate"] = "run"
    control["spoken"]["audio"] = 0
    control["spoken"]["text"] = 1
    monkeypatch.setitem(scoring.SPEC, "draws", 100)
    info = scoring.rates([*trials, *trials, control])
    assert info["n"] == 3
    assert info["spoken"]["audio_minus"]["text"] == {
        "wins": 2,
        "losses": 1,
        "delta": pytest.approx(1 / 3),
        "ci": [-1, 1],
        "clusters": 2,
    }
    assert scoring.rates([]) == {"n": 0}


def test_punctuation_and_word_boundaries_are_separate():
    rows = sample()
    rows[0]["transcript"] = "누구도착했나요"
    assert scoring.origin(rows)["cer"] == 0
    assert not scoring.outcomes(rows)[0]["same"]
    assert scoring.edits(["a", "b", "c"], ["a", "c"]) == 1
    assert scoring.edits("가나다", "나드") == 2
    assert scoring.edits("", "가") == 1
    assert scoring.edits("가", "") == 1
    assert scoring.audio_stats(rows, "audio")["output_wer"] == 0
    rows[0]["outputs"]["audio"]["spoken"] = "Who"
    assert scoring.audio_stats(rows, "audio")["word_edits"] == 1


def test_incomplete_pair_or_text_inconsistency_is_invalid():
    rows = sample()
    with pytest.raises(ValueError):
        scoring.outcomes(rows[:1])
    with pytest.raises(ValueError):
        scoring.score(rows)
    rows[1]["outputs"]["text"]["generated"] = "something else"
    with pytest.raises(ValueError):
        scoring.outcomes(rows)


def test_missing_utterances_are_retained_as_failures():
    item = {"limited": True, "text": "incomplete"}
    assert scoring.readback(item, {}, {}) == ("", "")
    item["limited"] = False
    with pytest.raises(ValueError):
        scoring.readback(item, {}, {})
    k = scoring.ps.sha("incomplete")
    assert scoring.readback(item, {k: object()}, {k: {"text": "yes"}}) == ("incomplete", "yes")
