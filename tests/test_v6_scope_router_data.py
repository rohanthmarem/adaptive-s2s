from itertools import product

import numpy as np
import pytest

from scripts import v6_scope_router_data as challenge
from scripts import v6_scope_router_inputs as inputs
from scripts import v6_scope_router_tables as packets
from scripts import v6_scope_router_witness as witness


def twins():
    rows, labels = [], []
    for x, y, swapped, cue in product(range(2), repeat=4):
        parts = ("alpha", "red" if x else "reddish", "green" if y else "greener")
        rows.append((parts[1:] + parts[:1] if swapped else parts, "a request", cue))
        labels.append(bool(x ^ cue))
    return rows, labels


def test_train_only_witness_graph_and_split_contract():
    assert challenge.preflight() == {"rows": 4096, "canonical": 2560, "flips": 1536, "cue_pairs": 1280}
    challenge.check_splits()


def test_identity_comes_from_the_one_changing_sentence_and_never_its_position():
    rows, labels = twins()
    slots, edges, stats = witness.graph(rows, labels)
    assert stats == {"rows": 16, "canonical": 8, "flips": 4, "cue_pairs": 4}
    assert [sorted(parts)[j] for j, (parts, _, _) in zip(slots, rows, strict=True)] == [
        next(p for p in parts if p.startswith("red")) for parts, _, _ in rows
    ]
    flipped, inverted, _ = witness.graph(rows, [not y for y in labels])
    assert edges == inverted and slots == flipped
    order = np.random.default_rng(319).permutation(len(rows))
    changed, _, _ = witness.graph([rows[i] for i in order], [labels[i] for i in order])
    assert changed == [slots[i] for i in order]


def test_missing_or_ambiguous_witnesses_never_fall_back_to_near_matches():
    rows, labels = twins()
    with pytest.raises(ValueError, match="uplicate"):
        witness.graph(rows + rows[:1], labels + labels[:1])
    contradictory = labels.copy()
    contradictory[2] = not contradictory[2]
    with pytest.raises(ValueError, match="permutations"):
        witness.graph(rows, contradictory)
    with pytest.raises(ValueError, match="ambiguous"):
        witness.graph(rows, [bool(x ^ y) for x, y, _, _ in product(range(2), repeat=4)])
    with pytest.raises(ValueError, match="cue twins"):
        witness.graph(rows, [bool(x if not cue else y) for x, y, _, cue in product(range(2), repeat=4)])
    near = [(("Grey" if x else "Gray", "A" if x else "B"), "Q", q) for x, q in product(range(2), repeat=2)]
    with pytest.raises(ValueError, match="ambiguous"):
        witness.graph(near, [False, False, True, True])
    with pytest.raises(ValueError, match="ambiguous"):
        witness.graph([(s, str(i), c) for i, (s, _, c) in enumerate(rows)], labels)


@pytest.mark.parametrize("text", ["A. A.", "A.B.", "A.  B.", "A. B", "A.\nB."])
def test_sentence_segmentation_rejects_ambiguous_boundaries(text):
    with pytest.raises(ValueError):
        witness.sentences(text)


def test_challenge_is_blind_and_independently_grouped_by_prior_and_current_words(monkeypatch):
    def forbidden(*args):
        raise AssertionError("Keys must remain local and unopened")

    monkeypatch.setattr(challenge.p48, "Key", forbidden)
    prompts = challenge.blind()
    assert len(set(prompts)) == len(prompts) == 960
    assert prompts == challenge.blind()
    groups = {}
    for row in prompts:
        cue, query = inputs.scope.grounded.delivery(row)
        prior = row[1][1]
        parts = witness.sentences(prior)
        assert len(parts) == 4 and not any(c.isdigit() for c in "".join(parts[1:]))
        found = [(a, b) for a, b in challenge.TOPICS if a in query.split() or b in query.split()]
        assert len(found) == 1
        a, b = found[0]
        assert any(a in part and b in part for part in parts)
        groups.setdefault(prior, {}).setdefault(query, []).append(cue)
    assert len(groups) == 160
    assert all(len(cells) == 2 and all(sorted(x) == [0, 1, 2] for x in cells.values()) for cells in groups.values())


def test_carrier_action_and_topic_overlaps_rejected(monkeypatch):
    for name, changed in (
        ("CARRIERS", challenge.p48.TRAIN_CARRIERS[0]),
        ("TOPICS", challenge.p48.DEV_TOPICS[5]),
        ("STYLES", challenge.p48.DEV_STYLES[0]),
    ):
        with monkeypatch.context() as context:
            context.setattr(challenge, name, (changed, *getattr(challenge, name)[1:]))
            with pytest.raises(ValueError, match="Overlapping"):
                challenge.check_splits()


def test_no_private_delivery_in_query_or_sentence_keys():
    prompts = tuple(
        (
            ("system", challenge.p48.SYSTEM), ("user", "Ab. Cd. Ef."), ("assistant", "Okay."),
            ("user", ("" if tag is None else f"[Private delivery: {tag}]\n") + "Hello"),
        )
        for tag in ("neutral", "sad", None)
    )
    table = inputs.augment(prompts, {"cue": np.arange(3)}, lambda text: list(text.encode()))
    for field in ("sentences", "request"):
        assert np.array_equal(table[field][0], table[field][1])
        assert np.array_equal(table[field][1], table[field][2])
    assert np.array_equal(table["request"][0, :5], list(b"Hello"))
    assert tuple(packets.raw_rows(table))[0][2] == 0
    with pytest.raises(ValueError, match="token"):
        inputs.augment(prompts, {"cue": np.arange(3)}, lambda _: [packets.SPECIAL])
    with pytest.raises(ValueError, match="delivery"):
        inputs.augment(prompts, {"cue": np.zeros(3)}, lambda _: [1])
