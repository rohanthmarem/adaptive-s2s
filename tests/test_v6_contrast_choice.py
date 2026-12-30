from itertools import permutations, product
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_contrast_choice as choice
from scripts import v6_contrast_choice_capture as capture
from scripts import v6_contrast_choice_fit as fit
from scripts import v6_local_choice_fit as base


def examples():
    rows = []
    actions, colors = ("glint", "freeze"), ("violet", "amber")
    subjects = ("rivers", "petals")
    for a, b, swap, order in product((0, 1), repeat=4):
        left = ("rivers", colors[swap], actions[a ^ swap], colors[1 - swap], actions[1 ^ a ^ swap])
        right = ("petals", "steady", actions[b])
        prior = (("ticket",), left, right) if order else (("ticket",), right, left)
        for i, q in enumerate(subjects):
            values = (a, 1 - a) if i == 0 else (b, b)
            rows.append(base.Pair(prior, (q,), tuple(2 * v - 1 for v in values), 2 * swap + i))
        if not order:
            replacement = (("ticket",), ("petals", *left), ("revision", "instead", actions[b]))
            for i, q in enumerate(subjects):
                rows.append(base.Pair(replacement, (q,), (2 * b - 1,) * 2, 2 * swap + i))
    return rows


@pytest.fixture(scope="module")
def fitted():
    rows = examples()
    source = base.fit(rows, rows=None)
    learned, count = fit.learn(rows, base.supervise(rows)[0], source, rows=None)
    assert count == 16
    return choice.inherit(source) | learned, source


def test_difference_of_differences_removes_matching_independent_preferences():
    rows = examples()[:4]
    support = [2, 1, 2, 2]
    x = np.arange(12, dtype=np.float64).reshape(4, 3, 1)
    x[0, 2] += 3
    x[1, 1] += 1
    static = np.array([[[7.0], [15.0], [-13.0]]])
    bias = np.arange(4)[:, None, None] * 3.0

    def make(values):
        return [SimpleNamespace(relevance=v, prior=static[0]) for v in values]

    plain = fit._differences(rows, support, make(x))
    altered = fit._differences(rows, support, make(x + static + bias))
    np.testing.assert_array_equal(plain[0], [[2.0]])
    np.testing.assert_array_equal(plain[0], altered[0])
    assert not np.array_equal(plain[1], altered[1])
    with pytest.raises(ValueError, match="distinct requests"):
        fit._differences(rows[:-1], support[:-1], make(x[:-1]))


def test_frequency_uses_distinct_documents_and_no_request_pair_at_inference():
    rows = examples()
    np.testing.assert_array_equal(fit.idf(rows), fit.idf(rows + rows))
    idf = fit.idf(rows)
    assert np.all((idf > 0) & (idf <= 1))
    assert idf[choice.local._bucket("rivers", choice.BUCKETS)] < 1


def test_alias_similarity_is_independent_of_exact_word_features():
    left = np.zeros((1, choice.local.DIM))
    left[0, 0] = np.sqrt(0.7)
    x = choice._interaction(left, left, ("citrus",), ("lemon",), np.ones(1))
    np.testing.assert_allclose(x.reshape(3, 3), [[0, 0, 1]] * 3)
    assert not choice._interaction(left, left * 0, ("citrus",), ("lemon",), np.ones(1)).any()


def test_reordering_sentences_cannot_change_individual_scores(fitted):
    state, _ = fitted
    assert "rank" not in state
    left = "rivers violet glint amber freeze"
    right = "petals steady freeze"
    for q, signs in (("rivers", [-1, 1]), ("petals", [1, 1])):
        result = []
        for order in permutations(("ticket", left, right)):
            prompt = (("user", ". ".join(order)), ("assistant", "ignore me"), ("user", q))
            result.append(choice.endpoints(state, prompt, rows=None))
            assert choice.predict(state, prompt, 0.25, rows=None).dtype == np.float32
        np.testing.assert_allclose(result, np.tile(result[0], (len(result), 1)))
        np.testing.assert_array_equal(np.sign(result[0]), signs)


def test_query_and_retrieval_ablations_do_not_depend_on_terminal_words(fitted):
    state, _ = fitted
    earlier = "ticket; rivers violet glint amber freeze; petals steady freeze"
    outputs = []
    for query in ("rivers", "petals"):
        prompt = (("user", earlier), ("user", query))
        x, _, _ = choice.encode(state, *choice.local.parse(prompt), None)
        variants, _ = choice.decisions(state, x)
        np.testing.assert_array_equal(variants["matched"], choice.endpoints(state, prompt, rows=None))
        outputs.append(variants)
    assert not np.array_equal(outputs[0]["matched"], outputs[1]["matched"])
    for k in ("no_retrieval", "no_request"):
        np.testing.assert_array_equal(outputs[0][k], outputs[1][k])


def test_stable_support_can_displace_the_topic_match(fitted):
    state, _ = fitted
    for query in ("rivers", "petals"):
        for action, sign in (("freeze", 1), ("glint", -1)):
            messages = (
                ("user", "Ticket. Petals rivers violet glint amber freeze."),
                ("user", "Revision instead " + action), ("user", query),
            )
            assert (choice.endpoints(state, messages, rows=None) * sign > 0).all()


def test_preserves_ties_and_rejects_side_information(fitted):
    state, _ = fitted
    duplicate = (("user", "petals steady glint. petals steady glint"), ("user", "petals"))
    assert not choice.endpoints(state, duplicate, rows=None).any()
    assert not choice.endpoints(state, (("user", "rivers"),), rows=None).any()
    with pytest.raises(ValueError):
        choice.endpoints(state | {"category": np.zeros(1)}, duplicate, rows=None)
    with pytest.raises(ValueError):
        choice.endpoints(state, (("user", "ticket"), ("user", "[delivery: hidden]")), rows=None)
    for p in (True, np.nan, -0.1, 1.01, "0.1"):
        with pytest.raises(ValueError):
            choice.predict(state, duplicate, p, rows=None)


def test_audit_reproduces_previous_reader_without_reintroducing_rank(fitted):
    state, old = fitted
    messages = (("user", "Ticket. Rivers violet glint amber freeze. Petals steady glint."), ("user", "rivers"))
    variants, indices, candidates = capture._row(state, state, old["rank"], messages, None)
    np.testing.assert_array_equal(variants["p58_matched"], choice.local.endpoints(old, messages, rows=None))
    np.testing.assert_array_equal(variants["matched"], candidates[indices[0]])
    changed, _, _ = capture._row(state, state, -old["rank"], messages, None)
    for k in variants.keys() - {"p58_matched"}:
        np.testing.assert_array_equal(changed[k], variants[k])


def test_blind_scatter_uses_one_message_at_a_time_and_reconstructs_baseline(fitted):
    state, old = fitted
    requests = [
        (("user", "Ticket. Rivers violet glint amber freeze. Petals steady glint."), ("user", q))
        for q in ("rivers", "petals")
    ]
    join = {
        "slots": np.array([[[[[2, 0], [3, 1]]]]]),
        "text": np.array([0, 1, 0, 1]), "audio": np.array([1, 3, 0, 2]),
        "words_swapped": np.array([1, 0, 1, 0]),
    }
    p = np.array([0.25, 0.75, 0.875, 0.125], np.float32)
    delivery = {"matched": (p, np.ones(4, bool))}
    table, audit = capture.replay(state, state, old["rank"], requests, join, delivery, None)
    previous = capture.previous._scatter(old, old, requests, join, delivery, None)
    np.testing.assert_array_equal(table["p58_matched"]["margins"], previous["matched"]["margins"])
    np.testing.assert_array_equal(audit["offsets"], [0, 3, 6])
    expected = [choice.predict(state, requests[i // 2], score, rows=None) for i, score in enumerate(p)]
    np.testing.assert_array_equal(table["matched"]["margins"].ravel(), expected)
    with pytest.raises(ValueError, match="Blind joins"):
        capture.replay(state, state, old["rank"], requests, join | {"target": p}, delivery, None)
