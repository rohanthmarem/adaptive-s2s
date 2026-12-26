from fractions import Fraction
from itertools import combinations

import pytest

from inkling_duplex.reasoning_edges import pair_features
from inkling_duplex.reasoning_quantity import Unsupported
from inkling_duplex.reasoning_tree import (
    aligned_formula,
    candidates,
    canonical,
    execute,
    label_pairs,
    parse_story,
    select,
)


def numeric(*items):
    return tuple(map(Fraction, items))


@pytest.mark.parametrize(
    ("amounts", "formula", "answer", "expected"),
    [
        ((8, 11), "11-8=3", 3, ("r-",)),
        ((5, 35), "35/5=7", 7, ("r/",)),
        ((25, 4, 6), "25-4-6=15", 15, ("-", "-", "+")),
        ((5, 3, 4), "(5+3)*4=32", 32, ("+", "*", "*")),
        ((20, 5, 2), "20/(5/2)=8", 8, ("/", "*", "r/")),
        ((9, 9), "9*9=81", 81, ("*",)),
    ],
)
def test_program_alignment_preserves_noncommutative_order(amounts, formula, answer, expected):
    values = numeric(*amounts)
    tree = aligned_formula(formula, values)
    assert execute(tree, values) == answer
    assert label_pairs(tree, len(values)) == expected
    assert canonical(tree) == tree


@pytest.mark.parametrize(
    ("equation", "values"),
    [
        ("3+5+4=12", (3, 5)),
        ("3+3=6", (3, 5)),
        ("10-10=0", (10, 10)),
        ("6*3=18", (6, 3, 3)),
        ("f(9)+1=10", (9, 1)),
        ("3**4=81", (3, 4)),
        ("4*(5+6", (4, 5, 6)),
        ("-3+8", (-3, 8)),
    ],
)
def test_unaligned_or_ambiguous_labels_are_not_training_data(equation, values):
    with pytest.raises(Unsupported):
        aligned_formula(equation, numeric(*values))


@pytest.mark.parametrize(("size", "count"), [(2, 6), (3, 68), (4, 1260)])
def test_each_label_signature_maps_to_a_single_reduced_tree(size, count):
    items = candidates(size)
    assert len(items) == len({y for _, y in items}) == count
    for tree, labels in items:
        assert canonical(tree) == tree
        assert labels == label_pairs(tree, size)
        assert len(labels) == len(list(combinations(range(size), 2)))


def test_executor_requires_every_index_once():
    for op in (("+", 0, 0), ("*", 0, 2), ("/", 0, 1), ("call", 0, 1), 0):
        with pytest.raises(Unsupported):
            execute(op, numeric(5, 0))


@pytest.mark.parametrize("mode", ["edges", "abstract", "blind", "bag"])
def test_no_amount_or_result_features(mode):
    first = parse_story("We had $12. We spent $6. How much money is left?")
    second = parse_story("We had $1. We spent $200. How much money is left?")
    assert first.values != second.values and first.tokens == second.tokens
    assert pair_features(first, mode) == pair_features(second, mode)
    scores = [dict.fromkeys(("+", "-", "*", "/", "r-", "r/"), -1) | {"-": 1}]
    a = select(first, scores)
    b = select(second, scores)
    assert a.expression == b.expression and a.confidence == b.confidence
    assert (a.value, b.value) == (6, -199)


def test_question_removal_changes_the_prediction_inputs():
    body = "Jo had eight dollars. Jo borrowed three dollars. "
    a = parse_story(body + "How much does Jo have in total?")
    b = parse_story(body + "How much more did Jo have than borrow?")
    assert pair_features(a, "blind") == pair_features(b, "blind")
    assert pair_features(a, "edges") != pair_features(b, "edges")
    with pytest.raises(Unsupported):
        pair_features(
            parse_story(
                "Jo had 8 dollars. Could she pay for 3 apples? How many 4 dollar cards can she afford?"
            ),
            "blind",
        )
