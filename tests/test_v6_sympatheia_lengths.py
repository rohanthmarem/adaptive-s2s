from dataclasses import replace
from itertools import combinations

import pytest

from scripts import v6_sympatheia_lengths as census
from scripts import v6_sympatheia_source as source


def example(n=5):
    groups = []
    for idx in range(n):
        query = f"Example {idx}"
        answers = tuple(
            source.Answer(name, j, "sample" + str(idx * 4 + j), (101, 200 + idx * 4 + j))
            for j, name in enumerate(source.LABELS)
        )
        groups.append(source.Group(query, answers, (12, 17, 52 + idx)))
    return tuple(groups)


def fake(train, dev):
    return {
        k: {"input_groups": a, "groups_within_prompt_and_joint_reply_cap": b}
        for k, (a, b) in zip(("train", "dev"), (train, dev), strict=True)
    }


@pytest.mark.parametrize(
    "t,d,k", [(76, 75, 192), (75, 75, 192), (74, 75, 256), (75, 74, 256), (74, 74, 256)]
)
def test_cap_chosen_from_both_splits(t, d, k):
    audit = fake((100, {"192": t, "256": 96}), (100, {"192": d, "256": 95}))
    assert census.choose(audit) == k


@pytest.mark.parametrize(
    "n,m,d,extra",
    [(85, 5, 66, 85), (100, 74, 35, 74), (100, 76, 34, 94), (100, 75, 74, 65), (102, 80, 75, 180)],
)
def test_stop_if_even_largest_rejected_or_counts_impossible(n, m, d, extra):
    audit = fake((n, {"192": m, "256": extra}), (100, {"192": d, "256": d}))
    with pytest.raises(ValueError):
        census.choose(audit)


def test_first_difference_includes_termination():
    assert census.first((1, 2), (1, 3)) == 1
    assert census.first((1, 2, 4), (1, 2)) == 2
    assert census.first((13,), (1, 2)) == 0
    with pytest.raises(ValueError):
        census.first((4,), (4,))


def test_aggregate_counts_without_tokens():
    groups = example()
    table = census.counts(groups, 224, 3)
    assert table["targets"] == 20 and table["pairs"] == 30
    assert table["prompt_tokens"] == 15 and table["target_tokens"] == 60
    assert table["scored_positions_full_cross"] == 240
    assert table["prefix_positions_full_cross"] == 400
    assert table["by_code"] == dict.fromkeys(source.LABELS, 5)
    assert table["longer"] == dict.fromkeys(source.LABELS, 0)
    assert table["equal_length_pairs"] == 30
    assert table["fork_position_0_based"]["min"] == 1
    assert "sample" not in str(table) and "Example" not in str(table)


def test_length_asymmetry_counted_once_per_contrast():
    group = example(1)[0]
    group = replace(
        group, answers=tuple(replace(a, ids=a.ids + (7,) * i) for i, a in enumerate(group.answers))
    )
    report = census.counts([group], 224, 6)
    assert report["longer"] == dict(zip(source.LABELS, range(4), strict=True))
    assert report["equal_length_pairs"] == 0
    assert sum(report["longer"].values()) == len(list(combinations(range(4), 2)))


@pytest.mark.parametrize(
    "issue",
    [
        "empty",
        "missing",
        "order",
        "label",
        "same",
        "answer",
        "prompt",
        "duplicate",
        "short",
        "empty_prompt",
        "forbidden",
    ],
)
def test_invalid_groups_are_not_silently_dropped(issue):
    groups = example()
    g = groups[0]
    a = g.answers
    if issue == "empty":
        with pytest.raises(ValueError):
            census.counts([], 224, 3)
        return
    if issue == "missing":
        g = replace(g, answers=a[:3])
    if issue == "order":
        g = replace(g, answers=tuple(reversed(a)))
    if issue == "label":
        g = replace(g, answers=(replace(a[0], code_id=1), *a[1:]))
    if issue == "same":
        g = replace(g, answers=(replace(a[0], ids=a[1].ids), *a[1:]))
    if issue == "answer":
        g = replace(g, answers=(replace(a[0], ids=(1, 2, 3)), *a[1:]))
    if issue == "prompt":
        g = replace(g, prompt_ids=(1,) * 225)
    if issue == "duplicate":
        g = groups[1]
    if issue == "short":
        g = replace(g, answers=(replace(a[0], ids=()), *a[1:]))
    if issue == "empty_prompt":
        g = replace(g, prompt_ids=())
    if issue == "forbidden":
        g = replace(g, prompt_ids=(248076, 17))
    with pytest.raises(ValueError):
        census.counts([g, *groups[1:]], 224, 3)


def test_complete_roundtrip_does_not_allow_normalized_replies():
    def encode(t):
        return [ord(x) for x in t]

    def decode(ids):
        return "".join(chr(x) for x in ids)

    assert census.verified_ids("an Example", encode, decode) == tuple(encode("an Example"))
    with pytest.raises(ValueError):
        census.verified_ids("an Example", encode, lambda x: decode(x).lower())


def test_provenance_checked():
    meta = census.source_info()
    assert meta["source"]["revision"] == source.REVISION
