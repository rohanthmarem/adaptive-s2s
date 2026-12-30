from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement, product

import numpy as np

from scripts import v6_conditioned_act_data as original


@dataclass(frozen=True, slots=True)
class Style:
    context: str
    requests: tuple[str, str, str]
    facts: tuple[str, str, str]
    request_last: bool


STYLES = (
    Style(
        "I'm working on a phrasebook. An entry goes to press once the editor has approved it and the review is complete. "
        "Keep it back if either step is unfinished. A statement calls for an acknowledgment and an exclamation for an offer to check. "
        "The cover has already passed its review.",
        (
            "If my voice makes it a question, tell me if we can print the entry.",
            "If my voice makes it a question, tell me if we have to keep the entry back.",
            "Just for this next turn, replace every instruction about my voice with a simple acknowledgment.",
        ),
        (
            "The editor approved {0} and its review is finished.",
            "The editor hasn't approved {0} but its review is finished.",
            "The editor approved {0} but its review is unfinished.",
        ),
        True,
    ),
    Style(
        "In this phrasebook, leave a line out if it still needs permission or the reviewer hasn't finished. "
        "Otherwise include it. Acknowledge anything I state and offer to check anything I exclaim. "
        "Permission for the preface is still pending.",
        (
            "Answer a question by saying whether the line belongs in this edition.",
            "Answer a question by saying whether the line is still excluded from this edition.",
            "I usually want a verdict on questions. This time, whatever the delivery, only acknowledge the line.",
        ),
        (
            "“{0}” has permission and the reviewer is done.",
            "“{0}” still needs permission although the reviewer is done.",
            "“{0}” has permission although the reviewer isn't done.",
        ),
        False,
    ),
    Style(
        "I'm rehearsing phrases for a booklet. Two things must be in place for a phrase to be printable, "
        "a completed review and official consent. Both together are enough. "
        "Respond to statements by acknowledging them and to exclamations by offering to check. "
        "Don't use the sign-off on the artwork to decide this.",
        (
            "For an inquiry, I want to know if all the conditions for printing are satisfied.",
            "For an inquiry, I want to know if any condition for printing is unmet.",
            "For the phrase I'm about to say, put the usual responses on pause and give me an acknowledgment in every case.",
        ),
        (
            "The phrase {0} has both a finished review and official consent.",
            "The phrase {0} has a finished review but no official consent.",
            "The phrase {0} has official consent but no finished review.",
        ),
        True,
    ),
    Style(
        "I'm trying out lines for a phrasebook. Withhold any line missing a final review or an editor's approval. "
        "Release the rest. Ordinarily you should acknowledge a plain statement and offer to check an exclamation. "
        "A printer who offered to check the index is working on a different job.",
        (
            "Should I sound like I'm asking, say if the line qualifies for release.",
            "Should I sound like I'm asking, say if the line must be withheld.",
            "Forget how I normally use questions and exclamations for one turn. An acknowledgment is all I want for the next line.",
        ),
        (
            "The review is over and the editor gave the go-ahead for {0}.",
            "The review is over but the editor withheld the go-ahead for {0}.",
            "The review is pending but the editor gave the go-ahead for {0}.",
        ),
        False,
    ),
    Style(
        "For our phrasebook we can publish a sentence exactly when it has been approved and its review has concluded. "
        "Normally, if it's a statement acknowledge it, and if it's an exclamation offer to check it. "
        "The old edition didn't require a review.",
        (
            "When you hear a question, is the sentence eligible for publication?",
            "When you hear a question, is the sentence ineligible for publication?",
            "When you hear a question, is the sentence ineligible for publication? "
            "Actually, for the next sentence give only an acknowledgment no matter how it sounds.",
        ),
        (
            "{0} received approval. The review of {0} is complete.",
            "{0} received no approval. The review of {0} is complete.",
            "{0} received approval. The review of {0} is incomplete.",
        ),
        True,
    ),
    Style(
        "I have a list of phrases to print. Set one aside if permission is absent or the review is outstanding, "
        "and print it otherwise. A statement deserves an acknowledgment. For an exclamation, offer to check. "
        "The title has been cleared but doesn't count toward either requirement.",
        (
            "If I put the phrase to you as a question, report whether it's cleared to go on the page.",
            "If I put the phrase to you as a question, report whether it's one to set aside.",
            "One exception applies to what I say next. Simply acknowledge it, even a question or an exclamation.",
        ),
        (
            "For '{0}', permission was granted and the review has come to an end.",
            "For '{0}', permission was denied and the review has come to an end.",
            "For '{0}', permission was granted and the review is still outstanding.",
        ),
        False,
    ),
)


@dataclass(frozen=True, slots=True)
class Panel:
    messages: tuple
    actions: np.ndarray
    pair: np.ndarray
    instruction: np.ndarray
    fact: np.ndarray
    component: np.ndarray
    reversed: np.ndarray
    mode: np.ndarray
    intervention: np.ndarray

    @property
    def base(self):
        return self.instruction == 0


def render(system, assistant, lines, script, status, component, ready, reverse, mode, query):
    claims = [status.facts[0 if i == ready else component + 1].format(line) for i, line in enumerate(lines)]
    if reverse:
        claims.reverse()
    request = script.requests[mode]
    parts = [*claims, request] if script.request_last else [request, *claims]
    history = " ".join([script.context, *parts])
    return (("system", system), ("user", history), ("assistant", assistant), ("user", lines[query]))


def make_panel(seed, baseline):
    examples, targets, groups = seed
    if (
        len(examples) != 144 or len(set(examples)) != 144 or targets.shape != (144, 3)
        or targets.dtype.kind not in "iu" or (targets < 0).any() or (targets > 3).any()
        or groups.shape != (144,) or set(groups) != {0, 1, 2}
    ):
        raise ValueError("Unexpected source language grid")
    system, _, assistant, _ = (value for _, value in examples[0])
    original_rows = {}
    used = set()
    for pair in range(3):
        lines = sorted({turn[-1][1] for turn, fold in zip(examples, groups, strict=True) if fold == pair})
        if len(lines) != 2 or used.intersection(lines):
            raise ValueError("Overlapping source phrase pairs")
        used.update(lines)
        for settings in product(range(2), range(2), range(2), range(3), range(2)):
            raw = render(system, assistant, lines, baseline, baseline, *settings)
            original_rows[raw] = (pair, lines, settings)
    if len(original_rows) != 144 or original_rows.keys() != set(examples):
        raise ValueError("Source templates do not reconstruct original training messages")
    styles = (baseline, *STYLES)
    views = [(0, 0), *product(range(1, 7), repeat=2)]
    rows, coordinates, bundles = [], [], {}
    for rule, status in views:
        for i, raw in enumerate(examples):
            pair, lines, settings = original_rows[raw]
            if groups[i] != pair:
                raise ValueError("Source phrase fold changed")
            component, ready, reverse, mode, _ = settings
            key = (pair, rule, status, component, ready, reverse)
            bundle = bundles.setdefault(key, len(bundles))
            rows.append(render(system, assistant, lines, styles[rule], styles[status], *settings))
            coordinates.append((pair, rule, status, component, reverse, mode, bundle))
    if len(set(rows)) != 5328 or tuple(rows[:144]) != tuple(examples):
        raise ValueError("Duplicate or missing training dialogues")
    actions = np.tile(targets, (len(views), 1))
    return Panel(tuple(rows), actions, *np.array(coordinates, dtype=np.int16).T)


def training():
    language = original.protocol()["language"]
    baseline = Style(
        language["preference"],
        (language["direct"], language["negated"], language["direct"] + " " + language["override"]),
        tuple(language["facts"][k] for k in ("ready", "approval", "review")),
        False,
    )
    return make_panel(original.training_examples(), baseline)


def folds(panel):
    count = len(panel.messages)
    assigned = np.zeros(count, np.int16)
    queries = np.array([example[-1][1] for example in panel.messages])
    for pair in range(3):
        for left, right in [(0, 0), *combinations_with_replacement(range(1, 7), 2)]:
            excluded = sorted({left, right} - {0})
            train = (
                (panel.pair != pair)
                & ~np.isin(panel.instruction, excluded)
                & ~np.isin(panel.fact, excluded)
            )
            test = (
                (panel.pair == pair)
                & (np.minimum(panel.instruction, panel.fact) == left)
                & (np.maximum(panel.instruction, panel.fact) == right)
            )
            training_styles = set(panel.instruction[train]) | set(panel.fact[train])
            testing_styles = set(panel.instruction[test]) | set(panel.fact[test])
            if (
                train.sum() != 96 * (1 + (6 - len(excluded)) ** 2)
                or test.sum() != (48 if left == right else 96)
                or set(queries[train]).intersection(queries[test])
                or training_styles.intersection(testing_styles) - {0}
                or (train & test).any()
            ):
                raise ValueError("Invalid joint phrase and style exclusion")
            assigned[test] += 1
            yield pair, excluded, train, test
    if not (assigned == 1).all():
        raise ValueError("Missing or repeated out-of-fold assignment")
