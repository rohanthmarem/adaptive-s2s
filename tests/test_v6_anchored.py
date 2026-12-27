import json

import pytest


def test_schedule_uses_each_branch_once_per_clip_and_preserves_ablations():
    from scripts import v6_anchored as a

    p = a.PLAN
    schedule = a.schedule()
    assert schedule == a.schedule()
    assert len(schedule) == p["recordings"] * len(p["branches"])
    assert len({(row["item"], row["name"]) for row in schedule}) == 500
    assert [x["ordinal"] for x in schedule] == list(range(500))
    for i in range(0, len(schedule), 10):
        block = schedule[i : i + 10]
        assert len({r["item"] for r in block}) == 1
        assert {r["name"] for r in block} == set(p["branches"])
    assert a.role("text") == ("text", None, False)
    assert a.role("continued_anchored") == ("blend", "continued", False)
    assert a.role("wide_anchored_shuffled") == ("blend", "wide_shuffled", False)
    assert a.role("anchored_zero") == ("blend", "paired", True)
    assert a.role("anchored_shuffled") == ("blend", "shuffled", False)
    with pytest.raises(ValueError):
        a.role("wide_anchored_zero")


def test_eligibility_verifies_the_full_vocabulary_span_and_duration():
    import numpy as np

    from scripts import v6_anchored as a

    start, pad, end = a.MARKERS
    words = np.array([[3, 8, 12, a.PAD]], dtype=np.int64)
    audio = np.array([[3, start, pad, pad, end, 8, 12, a.PAD]], dtype=np.int64)
    a.check_prompts(words, audio, [2])
    other = words.copy()
    other[0, 1] = 55
    with pytest.raises(ValueError):
        a.check_prompts(other, audio, [2])
    with pytest.raises(ValueError):
        a.check_prompts(words, audio, [1])
    for at, v in ((0, a.PAD), (3, 13), (4, a.PAD), (2, start)):
        changed = audio.copy()
        changed[:, at] = v
        with pytest.raises(ValueError):
            a.check_prompts(words, changed, [2])
    with pytest.raises(ValueError):
        a.check_prompts(audio, words, [2])


def test_missing_responses_are_permanent_and_earlier_receipts_cannot_change(tmp_path):
    from scripts import v6_anchored as a

    origin = {"plan": "f1", "stops": [28]}
    one, two, three = a.schedule()[:3]

    def answer(r):
        return {
            "tokens": [19, 28],
            "first": 0.05,
            "elapsed": 0.08,
            "changes": [1, 1] if a.role(r["name"])[0] == "blend" else None,
        }

    a.run_pending(tmp_path, origin, [one, two, three], answer, seconds=0)
    assert not list(tmp_path.glob("*.request.json"))

    def broken(r):
        if r == two:
            raise ValueError("Interrupted")
        return answer(r)

    with pytest.raises(ValueError, match="Interrupted"):
        a.run_pending(tmp_path, origin, [one, two, three], broken)
    called = []

    def last(r):
        called.append(r)
        return answer(r)

    with pytest.raises(ValueError):
        a.run_pending(tmp_path, {"plan": "f2"}, [one, two, three], last)
    a.run_pending(tmp_path, origin, [one, two, three], last)
    assert called == [three]
    rows = a.read_records(tmp_path, origin, [one, two, three])
    assert [x["failed"] for x in rows] == [False, True, False]
    with pytest.raises(ValueError):
        a.read_records(tmp_path, origin, [one, three, two])
    target = next(tmp_path.glob("*.answer.json"))
    data = json.loads(target.read_bytes())
    data["tokens"] = [-1]
    target.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        a.read_records(tmp_path, origin, [one, two, three])


def test_no_timing_or_stage_confusion(tmp_path):
    from scripts import v6_anchored as a

    args = {"tokens": [11, 12], "first": 0.01, "elapsed": 0.25, "changes": [0, 1]}
    a.validate(args, True, [12])
    a.validate(args | {"tokens": [11, a.PAD]}, True, [12, a.PAD])
    for changes in (
        {"tokens": [12, 16]},
        {"tokens": [16]},
        {"tokens": [a.PAD, 12]},
        {"first": 0.26},
        {"changes": [3, 0]},
        {"changes": None},
        {"tokens": [12] * 41},
        {"tokens": [11, 12.0]},
        {"tokens": [248320, 12]},
        {"elapsed": float("nan")},
    ):
        with pytest.raises(ValueError):
            a.validate(args | changes, True, [12])
    with pytest.raises(ValueError):
        a.validate(args, False, [12])


def test_content_does_not_reward_fragments_or_unrelated_words():
    from scripts import v6_anchored_score as s

    row = {"script_id": "cremad_TSI", "speaker": "example"}
    got = s.metrics(row, "Check your footing, that sounds slippery!", False, "OK", set())
    assert got["topic"] and not got["symbol"]
    assert not s.metrics(row, "Check your footing", True, "OK", set())["topic"]
    assert not s.metrics(row, "I just slipped away.", False, "OK", set())["topic"]
    result = s.metrics(row, "Good luck! 🙂", False, "good luck", set())
    assert result["symbol"] and result["same_text"]
    assert s.metrics(row, "", False, "", set())["empty_or_limit"]
    assert s.metrics(row, "a b c d e f g", False, "", {tuple("bcdefg")})["overlap"]


def test_reverse_audio_changes_the_target_preference_and_ties_never_count():
    from scripts import v6_anchored_score as s

    items = [
        {"speaker": "x", "script_id": "s", "target_reply": "Okay, thanks."},
        {"speaker": "x", "script_id": "s", "target_reply": "Careful there!"},
    ]
    p = {"clips": items, "pairs": [(0, 1)]}
    normal = [i["target_reply"] for i in items]
    hit = s.pairs(p, normal)[0]
    assert hit["both"] and hit["direction"] and not hit["reverse"]
    assert s.pairs(p, normal[::-1])[0]["reverse"]
    repeat = s.pairs(p, [normal[1]] * 2)[0]
    assert repeat["same"] and not any(repeat[k] for k in ("both", "reverse", "direction"))
    with pytest.raises(ValueError):
        s.pairs(p, [normal[1]])


def test_actor_resampling_preserves_within_actor_repeats():
    from scripts import v6_anchored_score as s

    rows = [
        {"speaker": speaker, "topic": outcome}
        for speaker, outcome in (("s", 1), ("s", 1), ("t", 0))
    ]
    baseline = [row | {"topic": 0} for row in rows]
    item = s.compare(rows, baseline, ["topic"], draws=400)["topic"]
    assert item["delta"] == pytest.approx(2 / 3)
    assert item["interval"] == [0, 1]
    assert item["actors"] == 2
    with pytest.raises(ValueError):
        s.compare(rows, list(reversed(baseline)), ["topic"], draws=50)


def test_shuffled_journal_joins_by_clip_and_keeps_a_failed_attempt():
    from scripts import v6_anchored as a
    from scripts import v6_anchored_score as s

    panel = {
        "clips": [
            {
                "speaker": str(i // 4),
                "script_id": "cremad_MTI",
                "target_reply": "tomorrow" if i % 2 == 0 else "cold weather",
            }
            for i in range(50)
        ],
        "choices": {"cremad_MTI": []},
        "pairs": [(i, i + 1) for i in range(0, 50, 2)],
    }

    def make(row):
        failed = row["name"] == "wide" and row["item"] == 0
        same = row["name"] in ("text", "anchored_zero")
        token = 1 if same else row["item"] % 2 + 1
        res = {
            "tokens": [token, 100],
            "first": 0.03,
            "elapsed": 0.04,
            "changes": [2, 1] if a.role(row["name"])[0] == "blend" else None,
        }
        return row | {"failed": True} if failed else row | res | {"failed": False}

    records = list(map(make, a.schedule()))

    def resolve(rows):
        return s.outputs(rows, [100], lambda ids: {1: "tomorrow", 2: "cold weather"}[ids[0]])

    table = resolve(records)
    measures, tests = s.summarize(panel, table, set())
    assert measures["text"]["pairs"]["same"] == 25
    assert measures["wide"]["timing"] is None
    assert measures["wide"]["clips"]["topic"] == 49
    assert measures["wide"]["clips"]["empty_or_limit"] == 1
    assert measures["anchored"]["departures"] == [100, 50]
    assert tests["anchored_minus_text"]["pairs"]["both"]["delta"] == 1.0
    with pytest.raises(ValueError):
        resolve(records[:-1])
    with pytest.raises(ValueError):
        resolve(records + [records[0]])
