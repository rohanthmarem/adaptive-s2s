from dataclasses import replace

import numpy as np
import pytest

from scripts import v6_sympatheia_source as source
from scripts import v6_tone_data as data


def sample(seed):
    return source.Group(
        f"Example {seed}",
        tuple(
            source.Answer(label, i, f"Reply {i}", (500 + seed * 4 + i, 100, 105 + i))
            for i, label in enumerate(source.LABELS)
        ),
        (249, 800 + seed, 207),
    )


def test_dictionary_ties_depend_only_on_train_ids():
    groups = [sample(0), sample(1)]
    result = data.support(groups, 6)
    assert result.tolist() == [100, 105, 106, 107, 108, 500]
    assert np.array_equal(data.support(groups[::-1], 6), result)
    assert 600 not in result and result.dtype == np.int64


def test_dictionary_checks_size_and_specials():
    with pytest.raises(ValueError):
        data.support([sample(0)], 51)
    with pytest.raises(ValueError):
        data.support([sample(0)], 0)
    group = sample(0)
    special = replace(group.answers[0], ids=(248045, 1))
    with pytest.raises(ValueError):
        data.support([replace(group, answers=(special, *group.answers[1:]))], 3)


def test_pack_and_reorder_are_inverse_but_do_not_export_mapping():
    groups = tuple(sample(i) for i in range(25))
    expected = data.pack(groups, 5, 248046)
    assert expected["targets"].shape == (25, 4, 5)
    assert expected["prompts"].shape == (25, 224)
    assert set(expected) == {"targets", "prompts"}
    assert expected["prompts"][0, :5].tolist() == [249, 800, 207, -1, -1]
    assert expected["targets"][3, 1].tolist() == [513, 100, 106, 248046, -1]
    hidden = data.permutations(len(groups), 44)
    altered = data.pack(groups, 5, 248046, hidden)
    assert set(expected) == set(altered)
    assert np.array_equal(altered["prompts"], expected["prompts"])
    assert np.array_equal(data.restore(altered["targets"], hidden), expected["targets"])
    assert not np.array_equal(altered["targets"], expected["targets"])
    assert np.array_equal(hidden, data.permutations(len(groups), 44))
    assert not np.array_equal(hidden, data.permutations(len(groups), 144))
    assert len(set(map(tuple, hidden))) >= 9
    assert np.array_equal(hidden, np.stack([np.argsort(np.argsort(row)) for row in hidden]))


@pytest.mark.parametrize(
    "bad",
    [
        "shape",
        "duplicate",
        "out",
        "short",
        "order",
        "wrong_dtype",
        "empty",
        "prompt",
        "zero",
        "reserved",
        "trailing",
    ],
)
def test_malformed_groups_refuse(bad):
    order = data.permutations(2, 123)
    groups = [sample(0), sample(1)]
    g = groups[0]
    if bad == "shape":
        order = order[:1]
    if bad == "duplicate":
        order[0] = order[0, 0]
    if bad == "out":
        order[1, 2] = 4
    if bad == "short":
        g = replace(g, answers=g.answers[:3])
    if bad == "order":
        g = replace(g, answers=g.answers[::-1])
    if bad == "wrong_dtype":
        order = order.astype(float)
    if bad == "empty":
        g = replace(g, prompt_ids=())
    if bad == "prompt":
        g = replace(g, prompt_ids=(7,) * 225)
    if bad == "zero":
        g = replace(g, answers=(replace(g.answers[0], ids=()), *g.answers[1:]))
    if bad == "reserved":
        g = replace(g, answers=(replace(g.answers[0], ids=(0, 248046)), *g.answers[1:]))
    groups[0] = g
    with pytest.raises(ValueError):
        data.pack(groups, 3 if bad == "trailing" else 5, 248046, order)


def test_support_coverage_keeps_outside_and_stop():
    g = sample(0)
    result = data.coverage(
        data.pack([g], 6, 248046)["targets"], np.array([500, 501, 100, 105, 106, 107, 108])
    )
    assert result == {
        "tokens": 16,
        "inside": 10,
        "fork_tokens": 12,
        "fork_inside": 6,
        "pairs": 6,
        "both_inside": 1,
    }


def test_preselection_clusters_link_via_removed_query_and_through_answer():
    queries = {"a": "a one", "b": "b two", "c": "c three", "d": "d four"}
    responses = {
        "a": {"Happy": "first format."},
        "b": {"Happy": "first format.", "Sad": "c three"},
        "c": {"Happy": "unrelated."},
        "d": {"Happy": "another."},
    }
    ids = data.clusters(queries, responses, ["c three", "a one", "d four"])
    assert ids.dtype == np.int64
    assert ids[0] == ids[1] and ids[2] != ids[0]
    with pytest.raises(ValueError):
        data.clusters(queries, responses, ["not there"])


def test_files_round_trip_without_overwrite(tmp_path):
    path = tmp_path / "a.npz"
    payload = {"a": np.array([1, 2, 3], dtype=np.int64)}
    first = data.numeric(path, payload, True)
    assert data.numeric(path, payload, False) == first
    assert data.numeric(path, payload, True) == first
    with pytest.raises(ValueError):
        data.numeric(path, {"a": payload["a"].astype(np.float64)}, False)
    with pytest.raises(ValueError):
        data.numeric(path, {"a": np.array([1, 2, 5])}, True)
    with pytest.raises(ValueError):
        data.numeric(path, {"other": payload["a"]}, False)
    with pytest.raises(ValueError):
        data.numeric(tmp_path / "missing", payload, False)
    alias = tmp_path / "b.npz"
    alias.symlink_to(path)
    with pytest.raises(ValueError):
        data.numeric(alias, payload, False)


def test_repeated_original_query_connects_both_prior_plans():
    prompts = {"a": "same", "b": "same", "c": "other", "d": "different"}
    answers = {k: {"Happy": v} for k, v in zip("abcd", ("x", "y", "x", "y"), strict=True)}
    groups = data.clusters(prompts, answers, ["same", "other", "different"])
    assert len(set(groups)) == 1


def test_invalid_sparse_mask_prohibited():
    hidden = data.permutations(7, 91)
    with pytest.raises(ValueError):
        data.restore(np.arange(21).reshape(7, 3), hidden)
    with pytest.raises(ValueError):
        data.path("auxiliary")
