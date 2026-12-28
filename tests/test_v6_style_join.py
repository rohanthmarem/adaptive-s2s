from __future__ import annotations

import copy
import json
from itertools import product
from math import comb

import numpy as np
import pytest

from scripts import reasoning_styletalk_fit as fit
from scripts import reasoning_styletalk_model as model
from scripts import v6_style_join as join
from scripts.reasoning_direct_store import sha
from scripts.v6_style_handoff import query_order


def token(s):
    return sha(str(s).encode())


def posterior(label):
    return tuple(np.eye(len(axis))[label] * 0.85 + 0.15 / len(axis) for axis in model.AXES)


class Toy:
    def listen(self, words, signals):
        prior = tuple(np.full(len(x), 1 / len(x)) for x in model.AXES)
        return model.Listening(
            prior, {k: posterior(signals) for k in (*model.BLOCKS, model.ROTATED)}
        )

    def candidate(self, words, reply):
        return model.Choice(posterior(int(reply)), float(reply), -1.0)


def panel():
    roster = []
    ledger = []
    labels = {}
    signals = {}
    for i, n in enumerate((1, 2, 2, 3)):
        members = []
        options = sorted([str(j) for j in range(n)], key=fit.text_hash)
        for j in range(n):
            name = token((i, j))
            source = token((i, j, "PCM"))
            answer = fit.text_hash(str(j))
            members.append({"key": name, "source": source, "answer": answer})
            labels[source] = ((j, j, j), answer)
            if i != 2:
                signals[name] = j
                roster.append(
                    {
                        "key": name,
                        "group": token(i),
                        "history": f"A: {i}",
                        "current": "B: Okay",
                        "options": options,
                    }
                )
        ledger.append(
            {
                "group": token(i),
                "component": token((i, "component")),
                "members": members,
                "reasons": ["prior_pcm"] if i == 2 else [],
            }
        )
    roster.sort(key=lambda r: query_order(r["key"]))
    requests = [
        fit.Challenge(
            x["key"], x["group"], model.Words(x["history"], x["current"]), tuple(x["options"])
        )
        for x in roster
    ]
    rows = json.loads(json.dumps(fit.predict(Toy(), requests, signals)))
    return ledger, roster, rows, labels


def test_complete_dialogue_is_conjunctive_and_exclusions_remain():
    result = join.join(*panel())
    assert len(result) == 4
    singleton, dyad, blocked, triple = result
    assert singleton.size == 1 and singleton.complete == {}
    assert dyad.complete["small_soft"] and dyad.complete["oracle"]
    assert not dyad.complete["fixed_input_soft"] and not dyad.complete["lexical_only"]
    assert not blocked.kept and blocked.size == 2 and not any(blocked.complete.values())
    assert triple.complete["wide_soft"] and triple.complete["small_wide_mean_soft"]
    assert triple.correct["small_soft"] == 3 and triple.correct["lexical_only"] == 1
    assert not triple.complete["reversed_audio_in_context_soft"]
    assert len(triple.styles["wide"]) == 3


def test_exact_margin_is_a_miss_even_with_three_options():
    assert join.winner(["a", "b", "c"], [0.0, 1e-10, -1.0]) is None
    assert join.winner(["a", "b", "c"], [0.0, np.nextafter(1e-10, 1.0), -1.0]) == "b"
    assert join.winner(["a", "b", "c"], [20.0, 3.0, 20.0]) is None


@pytest.mark.parametrize(
    "mutation",
    [
        "nan",
        "bad_probability",
        "bad_shape",
        "wrong_winner",
        "wrong_scores",
        "missing_arm",
        "reorder",
        "option",
        "rotation",
        "permutations",
        "prior",
        "extra",
        "missing",
        "repeat",
        "singleton",
        "wrong_group",
        "wrong_role",
        "wrong_label",
        "miss",
        "hidden",
        "no_answers",
        "changed_context",
    ],
)
def test_tampering_rejected(mutation):
    l, x, r, y = panel()
    item = next(t for t in r if t["orders"] == 6)
    first = item["candidates"][0]
    group = next(t for t in l if len(t["members"]) == 3)
    source = group["members"][0]["source"]
    row = next(t for t in x if t["key"] == item["query"])
    if mutation == "nan":
        item["scores"]["wide_soft"][0] = float("nan")
    if mutation == "bad_probability":
        item["audio"]["small"][2][0] = 0.32
    if mutation == "bad_shape":
        item["replies"][0][1].pop()
    if mutation == "wrong_winner":
        item["picks"]["small_soft"] = None
    if mutation == "wrong_scores":
        item["scores"]["small_soft"] = [k + 0.1 for k in item["scores"]["small_soft"]]
    if mutation == "missing_arm":
        item["scores"].pop("circular_audio_soft")
    if mutation == "reorder":
        r.reverse()
    if mutation == "option":
        item["candidates"][1] = first
    if mutation == "rotation":
        item["rotation"][2] = item["query"]
    if mutation == "permutations":
        item["orders"] = 2
    if mutation == "prior":
        item["prior"][0] = [1.0, 0.0, 0.0, 0.0, 0.0]
    if mutation == "extra":
        r.append(copy.deepcopy(item))
    if mutation == "missing":
        r.pop()
    if mutation == "repeat":
        r[0] = r[1]
    if mutation == "singleton":
        next(t for t in r if t["orders"] == 0)["picks"] = {}
    if mutation == "wrong_group":
        row["group"] = l[0]["group"]
    if mutation == "wrong_role":
        y[source] = (y[source][0], "another")
    if mutation == "wrong_label":
        y[source] = ((5, 1, 1), y[source][1])
    if mutation == "miss":
        group["reasons"] = ["prior_current"]
    if mutation == "hidden":
        y[token("new")] = y[source]
    if mutation == "no_answers":
        group["members"][1]["answer"] = group["members"][0]["answer"]
    if mutation == "changed_context":
        row["history"] = "A: Changed"
    with pytest.raises((ValueError, RuntimeError)):
        join.join(l, x, r, y)


def test_exact_signed_component_test_uses_summed_discordance():
    for signed in ([1, -1, 1, 1, 1], [3, -1, 0, 2, 2], [0, 0], [2, 1, -1, 1], [1] * 9):
        exact = sum(
            abs(sum(a * b for a, b in zip(signs, signed, strict=True))) >= abs(sum(signed))
            for signs in product((-1, 1), repeat=len(signed))
        ) / 2 ** len(signed)
        assert join.sign_probability(signed) == exact
    assert (
        join.sign_probability([1] * 32 + [-1] * 16)
        == 2 * sum(comb(48, i) for i in range(17)) / 2**48
    )
    assert join.sign_probability([2] * 3) != join.sign_probability([1] * 6)


def test_resampling_preserves_cluster_weights_and_observed_misses():
    arms = ["p", "q"]
    u = join.effects(
        np.array([[1, 0], [1, 0], [0, 1], [0, 0]]), arms, ["a", "a", "b", "c"], [("p", "q")]
    )
    record = u["p-q"]
    assert record["wins"] == 2 and record["losses"] == 1
    assert record["delta_pp"] == 25 and record["components"] == 3
    assert record["interval_pp"] == [-100, 100] and record["p_component"] == 1
    assert record["p_dialogue"] == 1
    assert u == join.effects(
        np.array([[1, 0], [1, 0], [0, 1], [0, 0]]), arms, ["a", "a", "b", "c"], [("p", "q")]
    )


def test_all_decision_rules_are_conjunctive():
    candidate = {
        "delta_pp": 12,
        "wins": 37,
        "losses": 1,
        "interval_pp": [2, 19],
        "p_dialogue": 0.049,
        "p_component": 0.049,
    }
    counts = dict.fromkeys(join.VETO, 0)
    counts["small_soft"] = 50
    assert join.decide(candidate, counts, 307)["passed"]
    for key, value in (
        ("p_component", 0.05),
        ("p_dialogue", 0.05),
        ("interval_pp", [0, 20]),
        ("wins", 36),
        ("delta_pp", 7.99),
    ):
        assert not join.decide(dict(candidate, **{key: value}), counts, 307)["passed"]
    for control in join.VETO:
        assert not join.decide(candidate, dict(counts, **{control: 50}), 307)["passed"]
    assert not join.decide(candidate, dict(counts, lexical_only=1), 307)["passed"]
    assert not join.decide(candidate, counts, 306.99)["passed"]
