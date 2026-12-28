from collections import Counter
from itertools import combinations, product

import numpy as np
import pytest

from scripts import v6_surrey as panel

CODES = ("a", "d", "f", "h", "n", "sa", "su")
LINES = (
    "Green lights before midnight.",
    "Bring my hat into the kitchen.",
    "Where is everybody today?",
)


def fixtures():
    return [
        {
            "file": f"{speaker}_{code}{index:02d}.wav",
            "emotion": panel.PLAN["classes"][code],
            "transcription": LINES[index - 1]
            if index < 4
            else LINES[index - 16]
            if code == "n" and 16 <= index <= 18
            else f"other line {code} {index}",
        }
        for speaker, code in product(("DC", "JE", "JK", "KL"), CODES)
        for index in range(1, 31 if code == "n" else 16)
    ]


def test_manifest_sorts_rows_and_checks_crossed_design():
    rows = fixtures()
    rows[1]["transcription"] = "bring MY hat, to the kitchen"
    ids, stats = panel.inventory(rows[::-1])
    assert ids == [
        panel.Key(x, y, n)
        for x, y in product(range(4), range(7))
        for n in range(1, 31 if y == 4 else 16)
    ]
    assert stats["shared"] == 84 and stats["actors"] == 4
    assert stats["prompts"] == [28, 28, 28]
    assert stats["clips"] == 480 and stats["class_counts"] == [60, 60, 60, 60, 120, 60, 60]
    assert stats == panel.inventory(rows)[1]
    assert "kitchen" not in str(stats).casefold()


@pytest.mark.parametrize(
    "field,value",
    [
        ("file", "bad"),
        ("file", "DC_h00.wav"),
        ("file", "DC_a16.wav"),
        ("file", "JK_a01.wav"),
        ("file", "KL_h01.wav"),
        ("file", "DC_su01.wav"),
        ("emotion", "happy"),
        ("transcription", None),
        ("transcription", ""),
    ],
)
def test_manifest_rejects_bad_items(field, value):
    rows = fixtures()
    rows[0][field] = value
    with pytest.raises(ValueError):
        panel.inventory(rows)


def test_lexical_recheck_rejects_defective_prompt_group_or_duplicate_script_outside_it():
    rows = fixtures()
    for row in rows:
        if row["file"].startswith(("DC_", "JE_")) and row["file"].endswith("01.wav"):
            row["transcription"] = LINES[2]
    with pytest.raises(ValueError):
        panel.inventory(rows)
    rows = fixtures()
    rows[12]["transcription"] = LINES[0]
    with pytest.raises(ValueError):
        panel.inventory(rows)


def test_reject_missing_wrong_set():
    with pytest.raises(ValueError):
        panel.inventory(fixtures()[:-1])
    with pytest.raises(ValueError):
        panel.inventory(fixtures() + fixtures()[:1])


@pytest.mark.parametrize(
    "regime,counts",
    [
        ("clip", (384, 48, 48)),
        ("speaker", (240, 120, 120)),
        ("matched", (192, 96, 120)),
        ("unseen", (192, 96, 120)),
    ],
)
def test_fold_contract(regime, counts):
    ids = panel.inventory(fixtures())[0]
    evaluations = Counter()
    for repeat in range(3):
        exposures = Counter()
        for train, dev, test in panel.cuts(ids, regime, repeat):
            groups = [set(v.tolist()) for v in (train, dev, test)]
            assert tuple(map(len, groups)) == counts
            assert all(not a & b for a, b in combinations(groups, 2))
            assert all({ids[i].label for i in g} == set(range(7)) for g in groups[:2])
            exposures.update(test)
            speakers = [{ids[i].actor for i in g} for g in groups]
            if regime != "clip":
                assert all(not a & b for a, b in combinations(speakers, 2))
                evaluations[(ids[test[0]].actor, ids[dev[0]].actor)] += 1
                ordinals = {ids[i].ordinal for i in np.concatenate((train, dev))}
                assert (
                    ordinals
                    == set(range(1, 31))
                    - {
                        "unseen": {1, 2, 3, 16, 17, 18},
                        "matched": {6, 7, 8, 21, 22, 23},
                        "speaker": set(),
                    }[regime]
                )
        assert exposures == Counter(range(480))
    if regime != "clip":
        assert evaluations == Counter((a, b) for a in range(4) for b in range(4) if a != b)


def test_guard_unregistered_cuts():
    ids = panel.inventory(fixtures())[0]
    for args in [("unknown", 1), ("unseen", 3), ("clip", -1)]:
        with pytest.raises(ValueError):
            list(panel.cuts(ids, *args))


def test_block_joins_actor_and_script():
    ids = panel.inventory(fixtures())[0]
    blocks = panel.blocks(ids)
    assert blocks.shape == (12, 7)
    assert len(np.unique(blocks)) == 84
    for block in blocks:
        assert len({(ids[i].actor, ids[i].ordinal) for i in block}) == 1
        assert [ids[i].label for i in block] == list(range(7))
    with pytest.raises(ValueError):
        panel.blocks(ids[1:])


def test_neutral_reprise_integrity():
    rows = fixtures()
    for row in rows:
        if row["file"].endswith("n18.wav"):
            row["transcription"] = LINES[0]
    with pytest.raises(ValueError):
        panel.inventory(rows)
