import copy
import hashlib
import json

import numpy as np
import pytest
import torch

from scripts import v6_reply_bound as run
from scripts import v6_reply_bound_seal as seal


def test_closed_cycle_uses_only_indices_and_components():
    pairs = [(2, 3), (0, 1), (2, 4), (2, 5)]
    perm = run.donors(6, pairs)
    assert perm[:2] == [1, 0]
    order = sorted(range(2, 6), key=lambda i: hashlib.sha256(f"p24:{i}".encode()).hexdigest())
    assert [perm[i] for i in order] == order[1:] + order[:1]
    assert run.donors(6, pairs[::-1]) == perm
    assert (
        run.donor_digest(perm)
        == hashlib.sha256(json.dumps(perm, separators=(",", ":")).encode()).hexdigest()
    )
    for bad in (
        pairs[:-1],
        pairs + [(2, 2)],
        pairs + [(1, 3)],
        pairs + [(0, 1)],
        pairs + [(1, 17)],
        [(0, -1)],
    ):
        with pytest.raises(ValueError):
            run.donors(6, bad)


def test_sequence_clocks_consistent_nonzero_intervention():
    x = np.zeros((4, 324), dtype=np.float32)
    x[:3, -3] = 0.32
    x[:3, -4] = [0.32, 0.64, 0.96]
    ref = run.unpadded(x, 3)
    assert ref.shape == (1, 3, 324) and ref.dtype == torch.float32
    with pytest.raises(ValueError):
        run.unpadded(x, 2)
    x[3, 28] = 1
    with pytest.raises(ValueError):
        run.unpadded(x, 3)


def test_schedule_reproducible_rotation():
    assert run.ARMS == tuple(run.br.PATHS) == tuple(run.PLAN["arms"])
    assert {tuple(a) for a in run.PLAN["arms"].values()} == set(run.br.PATHS.values())
    order = run.schedule(9)
    assert order[:6] == [(0, n) for n in run.ARMS]
    assert set(order) == {(i, n) for i in range(9) for n in run.ARMS}
    assert len(order) == 54
    for j in range(6):
        assert {m for _, m in order[j:36:6]} == set(run.ARMS)


def replay(count=6):
    return [
        {
            "mode": mode,
            "index": i,
            "seconds": 0.087,
            "first_s": 0.003,
            "tokens": [4, 10, 9],
            "top": [4, 11, 9] if mode == "residual" else [4, 10, 9],
            "gaps": [0.0, 0.5, 0.0] if mode == "residual" else [0.0] * 3,
            "changed": int(mode == "residual"),
            "max_gap": 0.5 if mode == "residual" else 0.0,
        }
        for i, mode in run.schedule(count)
    ]


@pytest.mark.parametrize(
    "mutation",
    [
        "changed",
        "nan",
        "decision",
        "gap_event",
        "negative",
        "gap",
        "order",
        "stop",
        "missing",
        "wrong_token",
        "bad_primary",
        "short",
        "extra",
    ],
)
def test_unequal_or_inconsistent_generation_cannot_be_published(mutation):
    a = replay()
    b = copy.deepcopy(a)
    row = b[3]
    if mutation == "changed":
        row["changed"] = 2
    elif mutation == "decision":
        row["top"][1] = 15
    elif mutation == "gap_event":
        row["gaps"][0] = 0.1
    elif mutation == "nan":
        row["seconds"] = float("nan")
    elif mutation == "negative":
        row["first_s"] = -1
    elif mutation == "gap":
        row["max_gap"] = 0.7
    elif mutation == "order":
        b.reverse()
    elif mutation == "missing":
        b.pop()
    elif mutation == "stop":
        row["tokens"] = [9, 20, 9]
    elif mutation == "wrong_token":
        row["tokens"] = [4, 12, 9]
    elif mutation == "bad_primary":
        a[0]["changed"] = b[0]["changed"] = 1
    elif mutation == "short":
        a[3]["tokens"] = row["tokens"] = [1]
    elif mutation == "extra":
        a[1]["tokens"] = b[1]["tokens"] = [1] * 42
    with pytest.raises(ValueError):
        seal.aggregate(a, b, 6, [9], 40, 100)


def test_complete_verification_and_historical_decoding_keep_caps_whitespace():
    a = replay()
    a[3]["tokens"] = [8] * 40
    a[3]["top"] = [2] + [8] * 39
    a[3]["gaps"] = [0.5] + [0.0] * 39
    b = copy.deepcopy(a)
    b[3]["first_s"] = 0.004
    out = seal.aggregate(a, b, 6, [9], 40, 100)
    assert out["residual"]["changed"] == 6
    assert out["residual"]["tokens"] == 55
    assert out["residual"]["primary_ms"]["first"]["median"] == 3
    assert out["residual"]["repeat_ms"]["total"]["p95"] == 87
    assert out["residual"]["max_gap"] == 0.5
    assert out["text"]["max_gap"] == 0.0
    free = seal.render(a, lambda ids: " " + ",".join(map(str, ids)) + " ", [9])
    assert free["schema"] == "policy_reply_bound_v1"
    assert free["arms"]["text"]["texts"] == [" 4,10 "] * 6
    assert free["arms"]["residual"]["limited"] == [True] + [False] * 5
    assert len(free["arms"]["residual"]["texts"][0].split(",")) == 40


def test_bad_same_word_acyclic_pair_joins():
    a = replay()
    for item in a:
        if item["mode"] == "text" and item["index"] == 1:
            item["tokens"] = [90, 9]
    with pytest.raises(ValueError):
        seal.identity(a, [(0, 1), (1, 2)])
