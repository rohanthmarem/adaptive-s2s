import copy
import secrets
from collections import Counter

import pytest

from scripts import v6_style_handoff as blind
from scripts.reasoning_direct_store import sha
from scripts.reasoning_styletalk_release import Row


def group(i, n=2):
    return [
        Row(
            str(i),
            f"common {i}",
            f"current {i}",
            f"option {i}.{r}",
            f"valid/q{i}_{r}.wav",
            f"valid/r{i}_{r}.wav",
        )
        for r in range(n)
    ]


def split():
    train = {"0": group(0)}
    sizes = (1, 2, 2, 2, 3)
    held = {str(i): group(i, n) for i, n in enumerate(sizes, 1)}
    return train, held


def metadata(rows):
    return {
        x.question_path: {
            "rate": 16000,
            "channels": 1,
            "width": 2,
            "frames": 1601,
            "sha256": sha(x.question_path.encode()),
        }
        for items in rows.values()
        for x in items
    }


def inventory():
    train, held = split()
    return train, held, metadata(train), metadata(held)


def test_current_media_has_only_registered_relative_names():
    assert blind.media_path("valid/part/01.wav") == "valid/part/01.wav"
    for bad in [
        "../q.wav",
        "./valid/q.wav",
        "/file.wav",
        "folder\\q.wav",
        "folder//q.wav",
        "y:q.wav",
        "q.mp3",
        "\x00q.wav",
        "a/res_audio/foo.wav",
        "responses/q.wav",
        "res/foo.wav",
    ]:
        with pytest.raises(ValueError):
            blind.media_path(bad)


def test_singles_are_counted_and_mappings_stay_separate():
    args = inventory()
    audit = blind.inspect(*args)
    assert audit.effective == 3
    assert not any(audit.blocked.values())
    assert audit.counts["1"]["kept"] == 1
    export = blind.handout(args[1], args[3], audit)
    assert len(export.requests) == 10 and len(export.private) == 5
    assert set(export.by_key) == {v["key"] for v in export.requests}
    assert Counter(len(x["options"]) for x in export.requests) == {1: 1, 2: 6, 3: 3}
    for x in export.requests:
        assert set(x) == {"key", "history", "current", "group", "options"}
        assert len(x["key"]) == len(x["group"]) == 64 and x["group"] != x["key"]
        assert x["options"] == sorted(x["options"], key=lambda k: sha(k.encode()))
    more = blind.handout(args[1], args[3], audit)
    assert not set(export.by_key).intersection(more.by_key)
    assert {v["group"] for v in more.requests}.isdisjoint({v["group"] for v in export.requests})
    assert all(k not in str(export.requests) for k in args[3])


def test_repeated_current_audio_blocks_the_whole_connected_component_and_both_owners():
    train, held, prior, current = inventory()
    base = held["2"][0]
    held["3"] = [
        Row(row.group, base.history, row.current, row.reply, row.question_path, row.answer_path)
        for row in held["3"]
    ]
    before = blind.inspect(train, held, prior, current)
    assert before.effective == pytest.approx(9 / 5)
    current[base.question_path]["sha256"] = current[held["5"][2].question_path]["sha256"]
    after = blind.inspect(train, held, prior, current)
    assert {k for k, v in after.blocked.items() if v} == {"2", "3", "5"}
    assert after.effective == 1
    export = blind.handout(held, current, after)
    assert len(export.private) == 5 and len(export.requests) == 3


@pytest.mark.parametrize(
    "case",
    [
        "identity",
        "cross_role",
        "repeated_reply",
        "missing",
        "insufficient",
        "malformed",
        "silent",
        "archive_name",
        "train_role",
        "prior_use",
    ],
)
def test_no_partial_pairs_even_for_one_bad_member(case):
    train, held, prior, current = inventory()
    row = held["3"][1]
    path = row.question_path
    if case == "identity":
        current[path]["sha256"] = next(iter(prior.values()))["sha256"]
    if case == "cross_role":
        held["3"][0] = Row(
            "3", row.history, row.current, held["3"][0].reply, held["3"][0].question_path, path
        )
    if case == "repeated_reply":
        held["3"][1] = Row("3", row.history, row.current, held["3"][0].reply, path, row.answer_path)
    if case == "missing":
        del current[path]
    if case == "insufficient":
        current[path]["frames"] = 1279
    if case == "malformed":
        current[path]["width"] = 1
    if case == "silent":
        current[path]["sha256"] = sha(bytes(current[path]["frames"] * 2))
    if case == "archive_name":
        held["3"][1] = Row("3", row.history, row.current, row.reply, "res/01.wav", row.answer_path)
    if case == "train_role":
        held["3"][1] = Row(
            "3", row.history, row.current, row.reply, path, train["0"][1].question_path
        )
    older = {current[path]["sha256"]} if case == "prior_use" else set()
    result = blind.inspect(train, held, prior, current, older)
    assert result.blocked["3"] and result.effective == 2
    queries = blind.handout(held, current, result)
    assert not any(v["current"] == row.current for v in queries.requests)


def test_incomplete_train_archive_and_key_collisions_fail_closed(monkeypatch):
    args = inventory()
    for prior in [{}, copy.deepcopy(args[2])]:
        if prior:
            next(iter(prior.values()))["sha256"] = "missing"
        with pytest.raises(ValueError):
            blind.inspect(args[0], args[1], prior, args[3])
    monkeypatch.setattr(secrets, "token_hex", lambda _: "f" * 64)
    with pytest.raises(ValueError):
        blind.handout(args[1], args[3], blind.inspect(*args))
