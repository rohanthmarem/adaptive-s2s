import itertools
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from scripts import v6_scope_worlds as worlds


def test_traces_are_assigned_from_the_entire_space_of_compatible_events():
    for stress in (3, 4):
        valid = worlds.possibilities(stress)
        assert len(set(valid)) == 4
        for v in valid:
            assert (0, 0) in v
            assert ((1, 0) if stress == 3 else (0, 1)) not in v
        for r, o, neg in itertools.product((0, 1), repeat=3):
            result = worlds.implication(stress, (r, o), neg)
            if r == o == 0:
                expected = 2 if neg else 0
            elif r + o == 1 and r == (stress == 3):
                expected = 0 if neg else 2
            else:
                expected = 1
            assert result == expected
    with pytest.raises(ValueError):
        worlds.possibilities(1)


def test_balanced_pairs_and_new_vocabulary():
    seen = []
    for part, n in (("train", 384), ("dev", 48)):
        groups = worlds.examples(part)
        assert len(groups) == n
        assert len({g[0].first for g in groups}) == n
        assert groups == worlds.examples(part)
        words = set()
        for group in groups:
            assert len(group) == 12
            assert Counter(x.label for x in group) == {0: 4, 1: 4, 2: 4}
            assert len({x.first for x in group}) == 1 and len({x.second for x in group}) == 6
            assert len({x.cue for x in group}) == 2
            assert [x.stress for x in group] == [3, 4] * 6
            assert (
                sum(x.label != y.label for x, y in zip(group[::2], group[1::2], strict=True)) == 4
            )
            for left, right in zip(group[::2], group[1::2], strict=True):
                assert left.second == right.second
                words.update(left.first + left.second)
                for q in (left, right):
                    assert len(q.cue) == len(q.first) == 5
                    assert abs(sum(q.cue)) < 1e-6
                    assert max(np.abs(q.cue)) <= 6
        assert not words & {"sam", "gave", "give", "apples", "oranges"}
        seen.append(words)
    assert seen[0] & seen[1] == {"only", "also", "didn't"}
    with pytest.raises(ValueError):
        worlds.examples("main")


def test_slots_follow_exactly_their_words_and_are_identical_between_counterfactuals():
    class Vocab:
        def encode(self, word, add_special_tokens=False):
            assert not add_special_tokens
            return list(word.encode())

        def decode(self, ids, **kwargs):
            return bytes(ids).decode()

    groups = worlds.examples("dev")[:2]
    cfg = {
        "audio_start_pad_end": [300, 301, 302],
        "pad": 303,
        "prefix": "one:",
        "separate": " two:",
        "finish": " answer:",
        "maximum": 130,
    }
    block = worlds.pack(groups, Vocab(), cfg)
    assert set(block) == {"ids", "cues", "labels"}
    assert block["labels"].shape == (2, 12)
    assert block["cues"].shape == (2, 12, 5)
    assert block["ids"].shape[:2] == (2, 12)
    np.testing.assert_array_equal(block["ids"][:, ::2], block["ids"][:, 1::2])
    item = groups[0][0]
    first = list(b"one:")
    for word in item.first:
        first.extend((" " + word).encode())
        first.extend((300, 301, 302))
    first.extend((" two: " + " ".join(item.second) + " answer:").encode())
    observed = block["ids"][0, 0]
    assert observed[observed != 303].tolist() == first
    with pytest.raises(ValueError):
        worlds.pack(groups, Vocab(), dict(cfg, maximum=10))
    with pytest.raises(ValueError):
        worlds.pack([groups[0][:-1]], Vocab(), cfg)
    altered = list(groups[0])
    altered[0] = replace(item, second=item.first)
    with pytest.raises(ValueError):
        worlds.pack([altered], Vocab(), cfg)
