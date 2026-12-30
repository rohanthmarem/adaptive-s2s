from __future__ import annotations

import math
import random
from collections import Counter, defaultdict

import numpy as np

from scripts import policy_spokenwoz_data as data
from scripts import policy_spokenwoz_eval as previous
from scripts import policy_spokenwoz_link_audit as audit
from scripts import policy_spokenwoz_link_steps as steps


POLICIES = steps.POLICIES
EXTRA = ("both_acquisitions", "both_and_retained", "retain_given_first", "retain_given_both")
SUBSETS = ("all_state", "unseen", "copyable", "copyable_unseen", "recoverable", "recoverable_unseen")
NEGATIVES = ("unchanged_empty", "unchanged_empty_unseen")


def exact_p84(cell, flat):
    chosen = [j for j, (q, _) in enumerate(cell.memory) if q == cell.query]
    if len(chosen) != 1:
        return ()
    index = chosen[0]
    current = data.Prompt(cell.memory[index][1], cell.query)
    if current not in flat:
        raise ValueError("Missing completed-answer control")
    path = flat[current]["shared"]
    if path is None:
        return None
    offset = sum(len(data.words(text)) for _, text in cell.memory[:index])
    return tuple(i + offset for i in path)


def guesses(win, group, records, flat):
    if any(c not in records for c in group):
        raise ValueError("Unforecast P91 input")
    rows = [steps.readout(c, records[c]) for c in group]
    result = {k: tuple(row[k] for row in rows) for k in POLICIES}
    result["exact_p84"] = tuple(exact_p84(c, flat) for c in group)
    result.update({"p87_" + name: choices for name, choices in previous.actions(win, flat).items()})
    return result


def character_span(turns, win, cell, path):
    source, start, size = steps.localize(cell, path)
    if not source:
        raise ValueError("NULL has no character span")
    index = win.start - 1 + 2 * (source - 1)
    turn = turns[index]
    if turn.role != "user" or data.mask(turn.text) != cell.memory[source - 1][1]:
        raise ValueError("Caller source drift")
    spans = tuple(data.WORD.finditer(turn.text))
    left, right = spans[start].start(), spans[start + size - 1].end()
    words = data.words(data.mask(turn.text[left:right]))
    if words != data.words(cell.memory[source - 1][1])[start:start + size]:
        raise ValueError("Caller character projection failed")
    return index, left, right


def interval(column):
    values = np.sort(column[np.isfinite(column)])
    if not len(values):
        return None
    last = len(values) - 1
    return [float(values[math.floor(0.025 * last)]), float(values[math.ceil(0.975 * last)])]


def ratio(numerator, denominator):
    result = np.full(numerator.shape, np.nan, dtype=np.float64)
    return np.divide(numerator, denominator, out=result, where=denominator > 0)


def bootstrap(per_call, eligible, check):
    count, arms, metrics = per_call.shape
    if not count:
        return np.empty((0, arms, metrics), dtype=np.float64)
    if count == 1:
        return ratio(per_call, eligible)
    rng = random.Random(previous.SEED)
    rates = per_call.reshape(count, -1)
    active = eligible.reshape(count, -1)
    output = np.empty((previous.SAMPLES, arms, metrics), dtype=np.float64)
    for start in range(0, previous.SAMPLES, 128):
        check()
        n = min(128, previous.SAMPLES - start)
        weights = np.stack([
            np.bincount(rng.choices(range(count), k=count), minlength=count)
            for _ in range(n)
        ]).astype(np.float64)
        output[start:start + n] = ratio(weights @ rates, weights @ active).reshape(n, arms, metrics)
    return output


def events(flags):
    success = [all(flags), *flags]
    valid = [True] * len(success)
    if len(flags) == 4:
        first, _, retained, second = flags
        both = first and second
        success.extend((both, both and retained, first and retained, both and retained))
        valid.extend((True, True, first, both))
    return success, valid


class Board:
    def __init__(self, kind):
        self.fields = previous.FIELDS[kind]
        self.names = POLICIES + ("exact_p84",) + tuple("p87_" + k for k in previous.arms(kind))
        self.metrics = ("strict", *self.fields) + (EXTRA if kind == "quartet" else ())
        self.n = 0
        self.size = (len(self.names), len(self.metrics))
        self.counts = defaultdict(lambda: np.zeros((*self.size, 2), dtype=np.int64))
        self.gains, self.losses = Counter(), Counter()
        self.cells = {
            k: {field: dict.fromkeys(previous.COUNTS, 0) for field in self.fields}
            for k in self.names
        }

    def add(self, call, predictions, gold, histories):
        if set(predictions) != set(self.names):
            raise ValueError("Missing comparator")
        self.n += 1
        strict = {}
        for j, name in enumerate(self.names):
            flags = [
                previous.record_cell(self.cells[name][field], guess, target, tokens)
                for field, guess, target, tokens in zip(self.fields, predictions[name], gold, histories, strict=True)
            ]
            success, valid = events(flags)
            strict[name] = success[0]
            self.counts[call][j, :, 0] += success
            self.counts[call][j, :, 1] += valid
        for name, correct in strict.items():
            self.gains[name] += strict["linked"] and not correct
            self.losses[name] += correct and not strict["linked"]

    def report(self, check=lambda: None):
        raw = np.asarray(list(self.counts.values()), dtype=np.float64).reshape(-1, *self.size, 2)
        success, denominator = raw[..., 0], raw[..., 1]
        population = (denominator > 0).astype(np.float64)
        rates = success / np.maximum(denominator, 1)
        sums = np.array([[math.fsum(rates[:, j, k]) for k in range(self.size[1])] for j in range(self.size[0])])
        estimates = ratio(sums, population.sum(0))
        draws = bootstrap(rates, population, check)
        successes, totals, calls = success.sum(0), denominator.sum(0), population.sum(0)
        arms = {}
        for j, name in enumerate(self.names):
            arm = {"cells": self.cells[name]}
            for k, metric in enumerate(self.metrics):
                n, hits = int(totals[j, k]), int(successes[j, k])
                arm[metric] = {
                    "n": n, "success": hits, "micro": hits / n if n else None, "dialogs": int(calls[j, k]),
                    "mean": float(estimates[j, k]) if n else None,
                    "interval": interval(draws[:, j, k]),
                    "valid_draws": int(np.isfinite(draws[:, j, k]).sum()) if len(draws) != 1 else (
                        previous.SAMPLES if n else 0
                    ),
                }
            gains, losses = self.gains[name], self.losses[name]
            arm["paired"] = {
                "gains": gains, "losses": losses, "ties": self.n - gains - losses,
                "gain": float(estimates[0, 0] - estimates[j, 0]) if self.n else None,
                "interval": interval(draws[:, 0, 0] - draws[:, j, 0]),
            }
            arms[name] = arm
        minimum = draws[:, 0, 0] - np.max(draws[:, 1:, 0], axis=1)
        return {
            "n": self.n, "dialogs": len(self.counts), "arms": arms,
            "minimum_gain_interval": interval(minimum),
        }


class Evaluation:
    def __init__(self, kind):
        self.boards = {name: Board(kind) for name in SUBSETS + (NEGATIVES if kind == "singleton" else ())}
        self.states = Counter()
        self.unseen = 0
        self.input_status = Counter()
        self.sources = Counter()
        self.remapped = dict.fromkeys(POLICIES, 0)

    def add(self, call, turns, win, group, novel, table, flat):
        self.unseen += novel
        truth = previous.outcome(turns, win)
        self.states[truth.state] += 1
        if not truth.unchanged_empty and truth.state != "eligible":
            return
        decisions = guesses(win, group, table, flat)
        histories = previous.original_words(turns, win)
        for name in POLICIES:
            rows = zip(previous.FIELDS[win.kind], group, decisions[name], truth.gold, strict=True)
            for field, cell, path, target in rows:
                if path:
                    coordinates = character_span(turns, win, cell, path)
                    source = 1 if field == "second" else 0
                    if path == target and coordinates != truth.evidence[source].chars:
                        raise ValueError("Matching ordinals with different source characters")
                    self.remapped[name] += 1
        for cell in group:
            self.input_status[table[cell]["status"]] += 1
        for evidence in truth.evidence:
            self.sources["attestation_" + evidence.attestation] += 1
            self.sources["location_" + evidence.source] += 1
            self.sources["already_visible"] += evidence.prior
            self.sources["agent_echo"] += evidence.echo
            self.sources["masked_collision"] += evidence.masked_collision
            self.sources["mapped_chars"] += evidence.chars is not None
        if truth.unchanged_empty:
            selected = ["unchanged_empty"]
        else:
            selected = ["all_state"]
            if truth.copyable:
                selected.append("copyable")
                if all(table[cell]["status"] == "ok" for cell in group):
                    selected.append("recoverable")
        if novel:
            selected += ["unseen" if label == "all_state" else label + "_unseen" for label in selected]
        for name in selected:
            self.boards[name].add(call, decisions, truth.gold, histories)

    def report(self, check):
        result = {name: board.report(check) for name, board in self.boards.items()}
        if result["all_state"]["n"] != self.states["eligible"]:
            raise ValueError("All-state denominator drift")
        return {
            "states": dict(self.states), "structural": sum(self.states.values()), "unseen_structural": self.unseen,
            "evidence_counts": dict(self.sources), "input_status": dict(self.input_status),
            "mapped_predictions": self.remapped, **result,
        }


def supported(count, calls, negatives):
    limits = audit.SPEC["evaluation"]
    return (
        count >= limits["minimum_copyable_quartets"] and calls >= limits["minimum_distinct_dialogues"]
        and negatives >= limits["minimum_unchanged_empty_dialogues"]
    )


def compare(singleton, quartet, unseen):
    suffix = "_unseen" if unseen else ""
    scope = "unseen" if unseen else "all_state"
    main = quartet[scope]
    copyable = quartet["copyable" + suffix]
    negative = singleton["unchanged_empty" + suffix]
    control_means = {
        k: arm["strict"]["mean"] for k, arm in main["arms"].items() if k != "linked" and main["n"]
    }
    best = sorted(k for k, mean in control_means.items() if mean == max(control_means.values()))
    adequate = supported(copyable["n"], copyable["dialogs"], negative["dialogs"])
    lower = main["minimum_gain_interval"]
    presences = {k: arm["cells"]["absent"]["false_support"] for k, arm in copyable["arms"].items()}
    empty = {
        k: sum(cell["false_support"] for cell in arm["cells"].values())
        for k, arm in negative["arms"].items()
    }
    single = {k: arm["strict"]["mean"] for k, arm in singleton[scope]["arms"].items()}
    safeguards = bool(best) and all(
        k in single and single[k] is not None and single["linked"] >= single[k]
        and presences["linked"] <= presences[k] and empty["linked"] <= empty[k]
        for k in best
    )
    return {
        "adequate": adequate, "best_controls": best, "preabsence_false_support": presences,
        "unchanged_false_support": empty, "nonregression": safeguards,
        "best_without_singleton_comparator": sorted(set(best) - set(single)),
        "criteria": bool(adequate and lower and lower[0] > 0 and safeguards),
    }


def evaluate(records, histories, table, flat, check=lambda: None):
    arms = {kind: Evaluation(kind) for kind in previous.FIELDS}
    seen = set()

    def visit(index, turns, win):
        check()
        group = audit.cells(win)
        seen.update(group)
        arms[win.kind].add(index, turns, win, group, audit.unseen(group, histories), table, flat)

    survey, prompts = data.survey(records, visit)
    if seen != table.keys() or set(prompts) != flat.keys():
        raise ValueError("Changed membership on score join")
    report = {kind: tracker.report(check) for kind, tracker in arms.items()}
    if any(report[k]["structural"] != survey["counts"][k] for k in arms):
        raise ValueError("Structural coverage mismatch")
    tests = {k: compare(report["singleton"], report["quartet"], k == "unseen") for k in ("full", "unseen")}
    status = "feasibility_only"
    if all(result["adequate"] for result in tests.values()):
        status = "criteria_met_on_reused_panel" if all(r["criteria"] for r in tests.values()) else "not_demonstrated"
    return survey, {
        **report, "comparisons": tests, "status": status, "operator_exposed": True,
        "promotion": False, "deployment": False,
    }
