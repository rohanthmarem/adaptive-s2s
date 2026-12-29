import json

import numpy as np
import pytest

from scripts import v6_deep_voice_data as data


def sample():
    result = []
    for group, ys in enumerate(
        ((2, 1, 3, 4, 5), (4, 1, 2, 3, 0), (2, 3, 4, 1, 0, 5), (7, 7, 7, 7, 1, 6, 4, 2))
    ):
        for value in ys:
            result.append(
                {
                    "corpus": "cremad" if group < 3 else "ravdess",
                    "speaker": f"private_actor_{group // 2}",
                    "fold": group // 2,
                    "sentence_code": f"hidden_text_{group % 2}",
                    "label_idx": value,
                    "id": str(len(result)),
                    "path": "/private/sample",
                    "n_ticks": 4,
                }
            )
    return result


def schedules(rows, seed=291227):
    return data.schedule(rows, list(range(len(rows))), 6, seed)


def test_complete_balanced_exposure():
    rows = sample()
    a, stats = schedules(rows)
    assert stats == {
        "n": 24,
        "groups": 4,
        "pairs": 11,
        "singletons": 2,
        "speakers": 3,
        "counts": [16, 8],
    }
    assert set(a) == {"labels", "widths", "order"}
    assert a["labels"].tolist() == [r["label_idx"] for r in rows]
    assert a["widths"].tolist() == [6] * 16 + [8] * 8
    assert a["order"].shape == (6, 12, 2)
    assert all(t.dtype == np.int64 for t in a.values())
    for epoch in a["order"]:
        assert sorted(epoch.flatten().tolist()) == list(range(len(rows)))
        assert {i // 5 for i in epoch[-1]} == {0, 1}
        for i, j in epoch[:-1]:
            assert all(rows[i][k] == rows[j][k] for k in ["corpus", "speaker", "sentence_code"])
            assert rows[i]["label_idx"] != rows[j]["label_idx"]
    assert (a["order"] == schedules(rows)[0]["order"]).all()
    assert (a["order"] != schedules(rows, 8)[0]["order"]).any()
    assert len({tuple(k.ravel()) for k in a["order"]}) == 6


def test_selector_uses_only_indexed_public_training_labels(tmp_path):
    rows = sample()
    ix = list(reversed(range(len(rows))))
    rows.append({"fold": -1})
    a, stats = data.schedule(rows, ix, 3, 1)
    assert a["labels"].tolist() == [rows[k]["label_idx"] for k in ix]
    path = tmp_path / "public.npz"
    first = data.persist(path, a, False)
    assert first == data.persist(path, a, True)
    assert b"private" not in path.read_bytes() and b"hidden" not in path.read_bytes()
    assert "private" not in json.dumps(stats)
    with np.load(path, allow_pickle=False) as z:
        assert set(z.files) == set(a)
        for k in z.files:
            np.testing.assert_array_equal(a[k], z[k])


@pytest.mark.parametrize(
    "key,value",
    [
        ("fold", -1),
        ("fold", 4),
        ("fold", False),
        ("speaker", ""),
        ("corpus", "other"),
        ("sentence_code", None),
        ("label_idx", 6),
        ("label_idx", True),
        ("label_idx", -1),
        ("id", "1"),
    ],
)
def test_reject_bad_metadata(key, value):
    rows = sample()
    rows[0][key] = value
    with pytest.raises(ValueError):
        schedules(rows)


def test_unmatchable_group_is_rejected_without_replacement():
    rows = sample()
    rows[-4]["label_idx"] = 7
    with pytest.raises(ValueError):
        schedules(rows)


@pytest.mark.parametrize(
    "problem", ["duplicate", "negative", "past_end", "mixed_folds", "odd_count"]
)
def test_invalid_membership(problem):
    rows = sample()
    ix = list(range(len(rows)))
    if problem == "duplicate":
        ix[-1] = 0
    elif problem == "negative":
        ix[1] = -1
    elif problem == "past_end":
        ix[0] = len(rows)
    elif problem == "mixed_folds":
        rows[0]["fold"] = 1
    else:
        ix.pop()
    with pytest.raises(ValueError):
        data.schedule(rows, ix, 3, 2)


@pytest.mark.parametrize("error", ["missing", "extra", "dtype", "reorder", "overwrite", "short"])
def test_refuse_altered_pack(error, tmp_path):
    a, _ = schedules(sample())
    path = tmp_path / "public.npz"
    if error == "missing":
        with pytest.raises(ValueError):
            data.persist(path, a, True)
        return
    altered = a.copy()
    if error == "extra":
        altered["filenames"] = np.arange(24)
    elif error == "dtype":
        altered["labels"] = a["labels"].astype(np.int32)
    elif error == "reorder":
        altered["order"] = a["order"][::-1]
    elif error == "short":
        del altered["labels"]
    np.savez(path, **altered)
    prior = path.read_bytes()
    with pytest.raises(ValueError):
        data.persist(path, a, error != "overwrite")
    assert path.read_bytes() == prior
