import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import product

import numpy as np
import pytest

from scripts import v6_act_transfer_panel as public
from scripts import v6_act_transfer_panel_key as key
from scripts import v6_reasoning_acts_text as official


@pytest.fixture(autouse=True)
def substitute_glosses(monkeypatch):
    pairs = (("The bus is late", "The lake is calm"), ("Birds fly south", "The streets are busy"))
    monkeypatch.setattr(official, "PAIRS", (*official.PAIRS[:3], *pairs))
    return pairs


def test_commitments_and_blind_order(substitute_glosses, monkeypatch):
    plan = json.loads(public._PLAN.read_bytes())
    for name, expected in plan["pins"].items():
        assert official.sha(public._PLAN.parents[2] / name) == expected

    def invalid(*args):
        pytest.fail("Blind enumeration accessed the key")

    monkeypatch.setattr(key, "panel", invalid)
    monkeypatch.setattr(key, "recount", invalid)
    messages = public.public_prompts()
    hashes = public.prompt_hashes()
    assert public.__all__ == ("public_prompts", "prompt_hashes")
    assert len(messages) == len(set(messages)) == 1536
    assert hashes.shape == (1536, 32) and hashes.dtype == np.uint8
    expected = [hashlib.sha256(b"\0".join(s.encode() for _, s in row)).digest() for row in messages]
    assert list(map(bytes, hashes)) == expected == sorted(set(expected))
    histories = defaultdict(set)
    for row in messages:
        assert tuple(role for role, _ in row) == ("system", "user", "assistant", "user")
        assert row[0][1] == official.SYSTEM and row[2][1] == "Understood."
        histories[row[:-1]].add(row[-1][1])
    assert len(histories) == 768
    assert Counter(frozenset(x) for x in histories.values()) == {frozenset(pair): 384 for pair in substitute_glosses}


def visible_status(history, line):
    approved = f'has approved "{line}"' in history
    pending = f'has yet to approve "{line}"' in history
    assert approved != pending
    complete = f'"{line}", and its review is complete.' in history or f'The review of "{line}" is complete.' in history
    open_review = (
        f'"{line}", and its review is still pending.' in history
        or f'The review of "{line}" is still pending.' in history
    )
    assert complete != open_review
    return 2 * int(approved) + int(complete)


def test_independent_grid_recount_and_visible_rules(substitute_glosses):
    messages = public.public_prompts()
    hashes = public.prompt_hashes()
    primary, second = key.panel(hashes), key.recount(hashes)
    for field, shape in (
        ("rows", (4, 4, 24)), ("targets", (4, 4, 24, 3)),
        ("all_rows", (4, 4, 4, 4, 2, 3)), ("all_targets", (4, 4, 4, 4, 2, 3, 3)),
    ):
        array = getattr(primary, field)
        assert array.dtype == np.int64 and array.shape == shape and not array.flags.writeable
        np.testing.assert_array_equal(array, getattr(second, field))
    for index in np.ndindex(primary.all_rows.shape):
        style, phrase, left, right, reverse, mode = index
        row = messages[primary.all_rows[index]]
        history, line = row[1][1], row[3][1]
        pair = substitute_glosses[phrase // 2]
        assert line == pair[phrase % 2]
        assert tuple(visible_status(history, s) for s in pair) == (left, right)
        expected = list(pair[::-1] if reverse else pair) * (1 + style % 2)
        assert re.findall(r'"([^"]*)"', history) == expected
        assert history.startswith("Help me") == (style >= 2)
        negative = "whether it's on hold." in history or "whether that entry still has to wait." in history
        changed = "even if I ask a question" in history or "Whatever tone I use" in history
        assert (negative, changed) == (mode == 1, mode == 2)
        cleared = visible_status(history, line) == 3
        decision = "Yes" if cleared != negative else "No"
        expected_words = ("Okay",) * 3 if changed else ("Okay", decision, "Check")
        assert tuple(official.WORDS[i] for i in primary.all_targets[index]) == expected_words
    assert np.bincount(primary.all_targets[..., 1].ravel(), minlength=4).tolist() == [512, 512, 512, 0]


def test_matched_canonical_groups_and_user_override(substitute_glosses):
    texts = public.public_prompts()
    grid = key.panel(public.prompt_hashes())
    assert len(set(grid.rows.ravel())) == 384
    for style, phrase, context in product(range(4), range(4), range(24)):
        missing, residual = divmod(context, 12)
        ready, residual = divmod(residual, 6)
        reverse, mode = divmod(residual, 3)
        pair = substitute_glosses[phrase // 2]
        messages = texts[grid.rows[style, phrase, context]]
        history = messages[1][1]
        alternative = texts[grid.rows[style, phrase ^ 1, context]]
        assert messages[:-1] == alternative[:-1] and messages[-1] != alternative[-1]
        assert history.index(pair[reverse]) < history.index(pair[1 - reverse])
        assert visible_status(history, pair[ready]) == 3
        assert visible_status(history, pair[1 - ready]) == missing + 1
        if mode == 2:
            direct = texts[grid.rows[style, phrase, context - 2]][1][1]
            assert history.startswith(direct + " ")
            assert "acknowledge" in history[len(direct):]
            assert grid.targets[style, phrase, context].tolist() == [2, 2, 2]
        else:
            flip = context + 6 if ready == 0 else context - 6
            opposite = context + 1 if mode == 0 else context - 1
            decision = grid.targets[style, phrase, context, 1]
            assert grid.targets[style, phrase, flip, 1] == 1 - decision
            assert grid.targets[style, phrase, opposite, 1] == 1 - decision


@pytest.mark.parametrize("build", (key.panel, key.recount))
def test_key_rejects_changed_hashes(build):
    hashes = public.prompt_hashes()
    for damaged in (hashes[::-1], hashes[1:], hashes.astype(np.int64), None):
        with pytest.raises(ValueError, match="identities"):
            build(damaged)


def test_recount_rejects_ambiguous_edits(substitute_glosses):
    messages = public.public_prompts()
    grid = key.panel(public.prompt_hashes())
    row = messages[grid.all_rows[1, 0, 1, 2, 0, 2]]
    history = row[1][1]
    first, other = substitute_glosses[0]
    for changed in (
        history.replace("even if", "unless"),
        history.replace(first, other),
        history.replace("whether it's cleared for print", "whether it's on hold"),
        history.replace(f'The review of "{first}"', f'The review of "{other}"'),
        history.replace("and its review is complete", "or its review is complete"),
    ):
        with pytest.raises(ValueError):
            key._read((row[0], ("user", changed), *row[2:]))
    with pytest.raises(ValueError):
        key._read((row[0], ("assistant", history), *row[2:]))
    with pytest.raises(ValueError):
        key._read((*row[:3], ("user", substitute_glosses[1][0])))
