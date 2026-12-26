from __future__ import annotations

import itertools
import math
import operator
import re
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache, reduce
from typing import TypeAlias

from .reasoning_program import require
from .reasoning_quantity import Words

Tree: TypeAlias = int | tuple[str, "Tree", "Tree"]
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_TOKEN = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|[a-z]+(?:'[a-z]+)?|[.,?$%:+*/-]")
_SMALL = frozenset(
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
)
_QUESTIONS = frozenset(["what", "what's", "how", "which", "when", "where", "who", "whom", "whose"])
_OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


@dataclass(frozen=True)
class Problem:
    tokens: tuple[str, ...]
    values: tuple[Fraction, ...]
    positions: tuple[int, ...]
    query: int

    def remove_query(self) -> Problem:
        return problem(self.tokens[: self.query], self.values)


def problem(tokens, values):
    positions = tuple(i for i, w in enumerate(tokens) if w == "#")
    require(len(positions) == len(values), "question_operand")
    query = next((i for i in reversed(range(len(tokens))) if tokens[i] in _QUESTIONS), len(tokens))
    return Problem(tuple(tokens), tuple(values), positions, query)


def parse_story(text: str) -> Problem:
    require(0 < len(text) <= 1200, "length")
    tokens = _TOKEN.findall(text.lower().replace("’", "'"))
    require(len(tokens) <= 220, "length")
    words = Words("story")
    words.tokens = tokens
    masked = []
    values = []
    while words.first:
        first = words.first
        if first[:1].isdigit():
            raw = words.word().replace(",", "")
            require(len(raw) <= 15, "number_length")
            value = Fraction(raw)
        elif first in _SMALL:
            if words.following == "-" and words.index + 2 < len(tokens) and tokens[words.index + 2] in _SMALL:
                del words.tokens[words.index + 1]
            value = words.number()
        else:
            masked.append(words.word())
            continue
        require(value <= 1_000_000_000 and len(values) < 4, "operand_limit")
        masked.append("#")
        values.append(value)
    require(len(values) >= 2, "operand_count")
    return problem(masked, values)


def execute(tree: Tree, values: tuple[Fraction, ...]) -> Fraction:
    available = set(range(len(values)))

    def visit(node):
        if type(node) is int:
            require(node in available, "operand_reuse")
            available.remove(node)
            return values[node]
        op, left, right = node
        require(op in _OPS, "operation")
        a, b = visit(left), visit(right)
        require(op != "/" or b != 0, "division_by_zero")
        return _OPS[op](a, b)

    value = visit(tree)
    require(not available, "unused_operand")
    return value


def canonical(tree: Tree) -> Tree:
    if isinstance(tree, int):
        return tree
    positive, inverse = ("+", "-") if tree[0] in ("+", "-") else ("*", "/")
    sides = ([], [])

    def collect(node, reverse):
        if isinstance(node, int) or node[0] not in (positive, inverse):
            sides[reverse].append(canonical(node))
            return
        op, left, right = node
        collect(left, reverse)
        collect(right, reverse ^ (op == inverse))

    collect(tree, False)

    def join(terms):
        return reduce(lambda a, b: (positive, a, b), sorted(terms, key=repr))

    return (inverse, join(sides[0]), join(sides[1])) if sides[1] else join(sides[0])


def label_pairs(tree: Tree, count: int) -> tuple[str, ...]:
    labels = {}

    def visit(node):
        if isinstance(node, int):
            return (node,)
        op, a, b = node
        left, right = visit(a), visit(b)
        for i, j in itertools.product(left, right):
            labels[min(i, j), max(i, j)] = op if i < j or op in ("+", "*") else "r" + op
        return left + right

    require(sorted(visit(tree)) == list(range(count)), "alignment")
    return tuple(labels[pair] for pair in itertools.combinations(range(count), 2))


@lru_cache(maxsize=32)
def _trees(slots: tuple[int, ...]):
    if len(slots) == 1:
        return (slots[0],)
    outputs = set()
    for length in range(len(slots) - 1):
        for subset in itertools.combinations(slots[1:], length):
            left = (slots[0], *subset)
            right = tuple(i for i in slots if i not in left)
            for a, b in itertools.product(_trees(left), _trees(right)):
                for op in _OPS:
                    outputs.add(canonical((op, a, b)))
                    if op in ("-", "/"):
                        outputs.add(canonical((op, b, a)))
    return tuple(sorted(outputs, key=repr))


@lru_cache(maxsize=3)
def candidates(count: int):
    require(2 <= count <= 4, "arity")
    result = tuple((tree, label_pairs(tree, count)) for tree in _trees(tuple(range(count))))
    require(len({labels for _, labels in result}) == len(result), "non_unique_labels")
    return result


def aligned_formula(formula: str, values: tuple[Fraction, ...]) -> Tree:
    expression = formula.partition("=")[0].replace(" ", "")
    require(len(expression) <= 120 and re.fullmatch(r"[0-9.+*/()-]+", expression), "formula")
    tokens = re.findall(r"\d+(?:\.\d+)?|[()+*/-]", expression)
    require("".join(tokens) == expression, "formula_tokens")
    observed = tuple(Fraction(t) for t in tokens if _NUMBER.fullmatch(t))
    require(sorted(observed) == sorted(values), "formula_count")

    def parse(mapping):
        stack = []
        operators = []
        indices = iter(mapping)

        def apply():
            require(len(stack) >= 2 and operators and operators[-1] in _OPS, "formula_stack")
            right, left = stack.pop(), stack.pop()
            stack.append((operators.pop(), left, right))

        for t in tokens:
            if t == "(":
                operators.append(t)
            elif t == ")":
                while operators and operators[-1] != "(":
                    apply()
                require(operators and operators.pop() == "(", "formula_parentheses")
            elif t in _OPS:
                while operators and operators[-1] != "(" and (t in "+-" or operators[-1] in "*/"):
                    apply()
                operators.append(t)
            else:
                stack.append(next(indices))
        while operators:
            apply()
        require(len(stack) == 1, "formula_result")
        return canonical(stack[0])

    results = {
        parse(order)
        for order in itertools.permutations(range(len(values)))
        if tuple(values[i] for i in order) == observed
    }
    require(len(results) == 1, "ambiguous_alignment")
    return results.pop()


@dataclass(frozen=True)
class Selection:
    expression: Tree
    value: Fraction
    confidence: float
    margin: float
    weakest: float


def select(problem: Problem, scores: list[dict[str, float]]) -> Selection:
    choices = candidates(len(problem.values))
    require(len(scores) == len(choices[0][1]), "score_count")
    ranking = []
    for i, (_, labels) in enumerate(choices):
        ranking.append((sum(row[label] for row, label in zip(scores, labels, strict=True)), i))
    (score, best), (second, _) = sorted(ranking, reverse=True)[:2]
    expression, labels = choices[best]
    weakest = min(
        math.exp(row[label] - max(row.values())) / sum(math.exp(x - max(row.values())) for x in row.values())
        for row, label in zip(scores, labels, strict=True)
    )
    margin = score - second
    return Selection(
        expression, execute(expression, problem.values), min(1 - math.exp(-margin), weakest), margin, weakest
    )
