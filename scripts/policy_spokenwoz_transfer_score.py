from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from scripts import policy_spokenwoz_data as data
from scripts import policy_spokenwoz_eval as prior
from scripts import policy_spokenwoz_link_audit as audit
from scripts import policy_spokenwoz_link_score as grading
from scripts import policy_spokenwoz_transfer_capture as capture
from scripts import policy_spokenwoz_transfer_data as study


ALL = study.SELECTORS + study.DIRECT
MATCHED = ("linked", *study.HIGH)
RISKS = ("anaphora_risk", "without_risk", "wrong_domain", "lexical_decoy", "exact_decoy")


class Board(grading.Board):
    def __init__(self, kind, names=ALL):
        super().__init__(kind)
        self.names = names
        self.size = len(names), len(self.metrics)
        self.cells = {
            name: {field: dict.fromkeys(prior.COUNTS, 0) for field in self.fields}
            for name in names
        }

    def add(self, call, predictions, gold, histories):
        super().add(call, {k: predictions[k] for k in self.names}, gold, histories)


class Sensitivity:
    def __init__(self):
        self.by_call = defaultdict(Counter)
        self.deleted = defaultdict(lambda: defaultdict(Counter))

    def add(self, call, donors, margin):
        row = dict(margin, n=1)
        self.by_call[call].update(row)
        for donor in set(donors):
            self.deleted[donor][call].update(row)

    def summary(self):
        n = len(self.by_call)
        totals = {k: math.fsum(row[k] / row["n"] for row in self.by_call.values()) for k in study.HIGH}
        gains = []
        maximum = 0
        for exclusions in self.deleted.values():
            maximum = max(maximum, sum(v["n"] for v in exclusions.values()))
            left, total = n, totals.copy()
            for call, drop in exclusions.items():
                row = self.by_call[call]
                remaining = row["n"] - drop["n"]
                left -= remaining == 0
                for k in study.HIGH:
                    total[k] -= row[k] / row["n"]
                    if remaining:
                        total[k] += (row[k] - drop[k]) / remaining
            if left:
                gains.append(min(total.values()) / left)
        return {
            "donors": len(self.deleted), "max_windows": maximum,
            "estimable": len(gains), "worst_gain": min(gains, default=None),
        }


def strict(truth, predictions):
    return all(t is not None and p == t for t, p in zip(truth, predictions, strict=True))


def route_path(choice):
    if choice is None:
        return None
    return (choice - 1,) if choice else ()


def decisions(trial, table):
    paths, links, oracle = defaultdict(list), defaultdict(list), []
    status = []
    for cell, source in zip(trial.cells, trial.targets, strict=True):
        if cell is None:
            status.append("unassigned")
            choices, guesses, replies = dict.fromkeys(study.SELECTORS), dict.fromkeys(ALL), None
        else:
            if cell not in table:
                raise ValueError("Missing assigned query")
            status.append(table[cell]["status"])
            choices, guesses, replies = capture.readout(cell, table[cell])
        for key, path in guesses.items():
            paths[key].append(path)
        for key, route in choices.items():
            links[key].append(route_path(route))
        oracle.append(None if replies is None else capture.remap(cell, source, replies))
    return paths, links, oracle, status


def ceiling(calls, check):
    n = sum(v["n"] for v in calls.values())
    success = sum(v["hits"] for v in calls.values())
    rates = np.asarray([v["hits"] / v["n"] for v in calls.values()], np.float64)
    values = rates.reshape(-1, 1, 1)
    samples = grading.bootstrap(values, np.ones_like(values), check)
    return {"strict": {
        "n": n, "success": success, "dialogs": len(calls), "micro": success / n if n else None,
        "mean": math.fsum(rates) / len(calls) if n else None,
        "interval": grading.interval(samples[:, 0, 0]),
    }}


class Track:
    def __init__(self, kind):
        self.kind = kind
        self.states, self.status, self.evidence = Counter(), Counter(), Counter()
        self.mapped = dict.fromkeys(study.SELECTORS, 0)
        self.exposure = Counter()
        self.oracle = defaultdict(Counter)
        self.sensitivity = {"full": Sensitivity(), "unseen": Sensitivity()}
        self.negatives = {"full": Counter(), "unseen": Counter()}
        self.boards = {
            k: Board(kind) for k in ("all_state", "unseen", "copyable", "copyable_unseen", "recoverable",
                                      "recoverable_unseen", *RISKS)
        }
        self.boards["routing"] = Board(kind, study.SELECTORS)
        if kind == "singleton":
            self.boards["unchanged_empty"] = Board(kind)
            self.boards["unchanged_empty_unseen"] = Board(kind)
        else:
            self.boards["high_bar"] = Board(kind, MATCHED)
            self.boards["high_bar_unseen"] = Board(kind, MATCHED)

    def inspect(self, win, turns, trial, truth, paths):
        for j, item in enumerate(truth.evidence):
            self.evidence["inform_" + item.attestation] += 1
            self.evidence["location_" + item.source] += 1
            self.evidence["prior"] += item.prior
            self.evidence["native_echo"] += item.echo
            self.evidence["masked_collision"] += item.masked_collision
            donor = trial.donors[j]
            if donor:
                index = win.start + j * 2
                value = prior.state(turns[index + 2], turns[index].field).value
                self.evidence["donor_echo"] += bool(value and prior.starts(data.words(donor.text), value))
        for name in self.mapped:
            for field, cell, guess, gold in zip(
                prior.FIELDS[self.kind], trial.cells, paths[name], truth.gold, strict=True
            ):
                if guess:
                    mapped = grading.character_span(turns, win, cell, guess)
                    self.mapped[name] += 1
                    if gold == guess and mapped != truth.evidence[1 if field == "second" else 0].chars:
                        raise ValueError("Caller character mismatch")

    def add(self, i, turns, win, trial, novel, table):
        paths, links, oracle, codes = decisions(trial, table)
        self.status.update(codes)
        available = all(code == "ok" for code in codes)
        self.exposure["unseen"] += novel
        self.exposure["assigned"] += "unassigned" not in codes
        self.exposure["readable"] += available
        targets = tuple(map(route_path, trial.targets))
        indices = [tuple(range(len(c.memory) - 1)) for c in trial.original]
        self.boards["routing"].add(i, links, targets, indices)
        truth = prior.outcome(turns, win)
        self.states[truth.state] += 1
        if truth.state != "eligible" and not truth.unchanged_empty:
            return
        self.inspect(win, turns, trial, truth, paths)
        histories = prior.original_words(turns, win)

        def mark(name):
            self.boards[name].add(i, paths, truth.gold, histories)

        if truth.unchanged_empty:
            mark("unchanged_empty")
            if novel:
                mark("unchanged_empty_unseen")
            if available:
                self.negatives["full"][i] += 1
                if novel:
                    self.negatives["unseen"][i] += 1
            return
        mark("all_state")
        if novel:
            mark("unseen")
        for group in RISKS:
            if group in trial.flags:
                mark(group)
        if truth.copyable:
            mark("copyable")
            if novel:
                mark("copyable_unseen")
            if available:
                mark("recoverable")
                if novel:
                    mark("recoverable_unseen")
        self.oracle[i].update(n=1, hits=strict(truth.gold, oracle))
        if self.kind == "quartet":
            mark("high_bar")
            matched = strict(truth.gold, paths["linked"])
            margins = {k: matched - strict(truth.gold, paths[k]) for k in study.HIGH}
            donors = [d.owner for d in trial.donors if d is not None]
            self.sensitivity["full"].add(i, donors, margins)
            if novel:
                mark("high_bar_unseen")
                self.sensitivity["unseen"].add(i, donors, margins)

    def report(self, check):
        panels = {k: board.report(check) for k, board in self.boards.items()}
        if (
            panels["routing"]["n"] != sum(self.states.values())
            or panels["all_state"]["n"] != self.states["eligible"]
        ):
            raise ValueError("Reduced structural or eligible denominator")
        result = {
            **panels, "states": dict(self.states), "structural": sum(self.states.values()),
            "structural_coverage": dict(self.exposure), "cell_status": dict(self.status),
            "evidence": dict(self.evidence), "mapped_characters": self.mapped,
            "oracle": ceiling(self.oracle, check),
        }
        if self.kind == "quartet":
            result["donor_deletion"] = {k: tracker.summary() for k, tracker in self.sensitivity.items()}
        else:
            result["readable_negatives"] = {
                k: {"dialogs": len(v), "n": sum(v.values())} for k, v in self.negatives.items()
            }
        return result


def compare(singleton, quartet, scope):
    suffix = "_unseen" if scope == "unseen" else ""
    subset = "unseen" if suffix else "all_state"
    bar = quartet["high_bar" + suffix]
    copyable = quartet["copyable" + suffix]
    readable = quartet["recoverable" + suffix]
    negative = singleton["unchanged_empty" + suffix]
    calls = singleton["readable_negatives"][scope]["dialogs"]
    adequate = grading.supported(readable["n"], readable["dialogs"], calls)
    low = bar["minimum_gain_interval"]
    means = {k: bar["arms"][k]["strict"]["mean"] for k in study.HIGH if bar["n"]}
    best = sorted(k for k, v in means.items() if v == max(means.values()))
    false_positive = {k: copyable["arms"][k]["cells"]["absent"]["false_support"] for k in MATCHED}
    false_empty = {
        k: sum(c["false_support"] for c in negative["arms"][k]["cells"].values()) for k in MATCHED
    }
    single = {k: singleton[subset]["arms"][k]["strict"]["mean"] for k in MATCHED}
    safe = bool(best and single["linked"] is not None and all(
        single["linked"] >= single[k] and false_positive["linked"] <= false_positive[k]
        and false_empty["linked"] <= false_empty[k] for k in best
    ))
    return {
        "adequate": adequate, "best": best, "preabsence_false_support": false_positive,
        "unchanged_false_support": false_empty, "nonregression": safe,
        "criteria": bool(adequate and low and low[0] > 0 and safe),
    }


def evaluate(records, split, book, histories, table, check=lambda: None):
    trackers = {kind: Track(kind) for kind in prior.FIELDS}

    def visit(i, turns, win, trial):
        novelty = audit.unseen(trial.original, histories)
        trackers[win.kind].add(i, turns, win, trial, novelty, table)

    report, packet = study.collect(records, split, book, visit, check)
    if set(packet) != table.keys():
        raise ValueError("Panel changed at grade")
    result = {kind: panel.report(check) for kind, panel in trackers.items()}
    comparisons = {k: compare(result["singleton"], result["quartet"], k) for k in ("full", "unseen")}
    status = "feasibility_only"
    if all(v["adequate"] for v in comparisons.values()):
        status = "descriptive_dev" if split == "dev" else (
            "criteria_met_on_reused_fixed" if all(v["criteria"] for v in comparisons.values())
            else "not_demonstrated"
        )
    return report, {
        **result, "comparisons": comparisons, "status": status, "promotion": False, "deployment": False,
    }


def grade(ctx, table):
    book = study.load_catalog(ctx)
    training = audit.population("train", ctx.prior.result("audit"))
    histories = {c.history_key() for c in training}
    panels = {}
    check = ctx.budget.check
    for split in study.EVAL:
        frozen = ctx.result("freeze")["panels"][split]
        subset = {c: table[c] for c in study.population(ctx, split)}
        report, panels[split] = evaluate(study.official(split, check), split, book, histories, subset, check)
        if report != frozen["audit"]:
            raise ValueError("Assignment or structural join changed")
    return panels
