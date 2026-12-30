import copy

import numpy as np
import pytest
from test_v6_deep_voice_data import sample

from scripts import v6_perceived_voice_data as data


def fixture():
    rows = sample()
    n = len(rows)
    y = np.array([r["label_idx"] for r in rows])
    codes = np.array([data.old.CORPORA[r["corpus"]] for r in rows])
    votes = np.eye(8)[y]
    ratings = {
        r["id"]: np.eye(8)[(r["label_idx"] + 2) % 8].tolist()
        for r in rows
        if r["corpus"] == "ravdess"
    }
    ratings["16"] = None
    hold = copy.deepcopy(rows[0])
    hold.update(speaker="held", id="no-export", fold=-1)
    dev = copy.deepcopy(rows[1])
    dev.update(speaker="validation", id="no-training", fold=4)
    rows.extend([hold, dev])
    arrays = {
        "train": np.arange(n + 1) < n,
        "ids": np.array([r["id"] for r in rows if r["fold"] >= 0]),
        "y": np.append(y, 1),
        "classes": np.append(codes, 6),
        "ticks": np.full(n + 1, 4),
        "votes": np.vstack((votes, np.full((1, 8), np.nan))),
    }
    return rows, list(range(n)), arrays, ratings


def test_only_matched_anonymous_train_information():
    rows, ix, bank, key = fixture()
    payload, stats = data.payload(rows, ix, bank, key, 6, 291227, 101301)
    assert set(payload) == {"votes", "order", "labels", "widths", "scramble"}
    assert all(v.dtype in (np.float32, np.int64) for v in payload.values())
    assert stats["n"] == 24 and stats["unobserved"] == 1
    np.testing.assert_array_equal(payload["votes"][:16], bank["votes"][:16])
    np.testing.assert_array_equal(payload["votes"][16], np.full(8, 1 / 8))
    np.testing.assert_array_equal(payload["votes"][17], key["17"])
    assert np.isfinite(payload["votes"]).all()
    other, _ = data.payload(rows, ix, bank, key, 6, 291227, 101301)
    np.testing.assert_array_equal(other["scramble"], payload["scramble"])
    assert sorted(payload["scramble"]) == ix
    for i, j in enumerate(payload["scramble"]):
        assert i != j
        assert all(
            rows[i][k] == rows[j][k] for k in ("speaker", "sentence_code", "corpus")
        )


@pytest.mark.parametrize(
    "bad",
    [
        "id",
        "dup",
        "tick",
        "selected",
        "actor",
        "fold",
        "label",
        "corpus",
        "nan",
        "empty",
        "outside",
        "missing",
        "ratings",
        "ratingdim",
        "negative",
    ],
)
def test_fail_closed_if_training_join_is_not_exact(bad):
    rows, ix, bank, key = fixture()
    if bad == "id":
        bank["ids"][[0, 1]] = bank["ids"][[1, 0]]
    if bad == "dup":
        bank["ids"][-1] = bank["ids"][0]
    if bad == "tick":
        bank["ticks"][2] += 1
    if bad == "selected":
        ix = ix[:-1]
    if bad == "actor":
        rows[-1]["speaker"] = rows[0]["speaker"]
    if bad == "fold":
        bank["train"][-1] = True
    if bad == "label":
        bank["y"][0] = 5
    if bad == "corpus":
        bank["classes"][0] = 8
    if bad == "nan":
        bank["votes"][0, 3] = np.nan
    if bad == "empty":
        bank["votes"][0] = 0
    if bad == "outside":
        bank["votes"][0] = np.eye(8)[7]
    if bad == "missing":
        key.pop("17")
    if bad == "ratings":
        key["no-training"] = [0.0] * 8
    if bad == "ratingdim":
        key["17"] = [0.5, 0.5]
    if bad == "negative":
        key["17"] = [-0.1, 1.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        data.payload(rows, ix, bank, key, 6, 291227, 101301)
