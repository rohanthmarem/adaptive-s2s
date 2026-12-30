import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_acts_cue_score as score
from scripts.v6_tone_memory_data import HELD, VOICES, Inventory, Recording


def inputs():
    actors = tuple(str(i) for i in range(18))
    keys = [(a, s, v) for a in actors for s in HELD for v in VOICES]
    idx = np.random.default_rng(501).permutation(len(keys))
    inv = Inventory(
        "cremad", actors, tuple(Recording(*keys[k], int(k), 20) for k in idx), (), ()
    )
    bank = SimpleNamespace(inventory=inv, code=np.tile([0, 1], 36).astype(np.int8)[idx])
    p = np.tile([0.2, 0.8], 36).astype(np.float32)
    probs = {
        "matched": p[idx],
        "shuffled": 1 - p[idx],
        "wide": p[idx],
        "small": np.full_like(p, 0.5),
    }
    return bank, probs


def test_actor_intervals_order_and_ties():
    b, p = inputs()
    r = score.evaluate(b, p)
    a = r["arms"]
    assert a["matched"]["strict_pairs"] == 36 and a["shuffled"]["strict_pairs"] == 0
    assert a["small"]["correct"] == 0 and a["small"]["concordance"] == 0.5
    assert a["matched"]["brier"] == pytest.approx(0.04)
    assert a["matched"]["gap"] == pytest.approx(0.6)
    assert r["contrasts"]["shuffled"] == {
        "delta": 1.0,
        "ci95": [1.0, 1.0],
        "wins": 18,
        "ties": 0,
        "losses": 0,
    }
    assert not r["passed"]
    b.code[:] = 0
    assert score.evaluate(b, p)["passed"]


def test_clustering_and_abstentions():
    b, p = inputs()
    for i, row in enumerate(b.inventory.probes):
        if row.actor == "0":
            b.code[i] = -1
    r = score.evaluate(b, p)
    assert r["arms"]["hard"]["strict_pairs"] == 34
    assert r["arms"]["hard"]["correct"] == 68
    assert r["arms"]["hard"]["abstentions"] == 4
    assert r["arms"]["hard"]["brier"] is None
    delta = r["contrasts"]["hard"]
    assert delta["ci95"] == pytest.approx([0.0, 3 / 18])
    assert delta["wins"] == 1 and delta["ties"] == 17
    assert not r["passed"]


@pytest.mark.parametrize(
    "error",
    [
        "dup",
        "split",
        "players",
        "slots",
        "bad_margin",
        "bad_type",
        "rank",
        "code",
        "missing",
        "extra",
    ],
)
def test_bad_inputs_fail_closed(error):
    b, p = inputs()
    inv = b.inventory
    if error == "dup":
        b.inventory = dataclasses.replace(
            inv, probes=inv.probes[1:] + (inv.probes[-1],)
        )
    if error == "split":
        b.inventory = dataclasses.replace(inv, split="development")
    if error == "players":
        b.inventory = dataclasses.replace(inv, actors=inv.actors[1:])
    if error == "slots":
        b.inventory = dataclasses.replace(inv, probes=inv.probes[:-1])
    if error == "bad_margin":
        p["wide"][4] = np.nan
    if error == "bad_type":
        p["matched"] = p["matched"].astype(np.float64)
    if error == "rank":
        p["matched"] = p["matched"].reshape(-1, 1)
    if error == "code":
        b.code[2] = 2
    if error == "missing":
        del p["small"]
    if error == "extra":
        p["gold"] = p["matched"]
    with pytest.raises(ValueError):
        score.evaluate(b, p)
