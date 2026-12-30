from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict

from scripts import policy_spokenwoz_data as data


ERRORS = ("empty", "over_words", "over_chars", "alignment", "wordpieces", "layout")
LIMITS = data.SPEC["predict"]["limits"]
SHA = re.compile("[0-9a-f]{64}")
OVERLAP = ("view", "history", "request")


def invalid(kind, overlap=None):
    if kind not in ERRORS:
        raise ValueError("Invalid input disposition")
    return {"status": kind, "paths": None, "trace": None, "blind": None, "overlap": overlap}


def check_path(row, width):
    if type(row) is not list or any(type(i) is not int or not 0 <= i < width for i in row):
        raise ValueError("Invalid token ordinals")
    runs, gap = [], 0
    for j, value in enumerate(row):
        if not j or value > row[j - 1] + 1:
            if j:
                gap = value - row[j - 1] - 1
            runs.append(1)
        elif value == row[j - 1] + 1:
            runs[-1] += 1
        else:
            raise ValueError("Non-increasing path")
    if len(runs) > 2 or max([gap, *runs]) > LIMITS["max_run"]:
        raise ValueError("Outside P84 evidence lattice")
    return tuple(row)


def paths(prompt, record):
    if type(record) is not dict or set(record) != {"status", "paths", "trace", "blind", "overlap"}:
        raise ValueError("Unregistered output")
    overlap = record["overlap"]
    if overlap is not None and (
        type(overlap) is not list or len(overlap) != len(OVERLAP)
        or any(type(x) is not bool for x in overlap) or overlap[0] and not all(overlap)
    ):
        raise ValueError("Bad overlap flags")
    if record["status"] in ERRORS:
        if record != invalid(record["status"], overlap):
            raise ValueError("Invalid inputs cannot have decisions")
        return dict.fromkeys(data.HEADS)
    if (
        record["status"] != "ok" or type(record["paths"]) is not dict
        or set(record["paths"]) != set(data.HEADS) or overlap is None
        or any(type(record[k]) is not str or not SHA.fullmatch(record[k]) for k in ("trace", "blind"))
    ):
        raise ValueError("Incomplete decision binding")
    width = len(data.words(prompt.history))
    result = {k: check_path(record["paths"][k], width) for k in data.HEADS}
    if not result["forced_choice"] or result["shared"] and result["shared"] != result["forced_choice"]:
        raise ValueError("Forced evidence changed an available answer")
    return result


def summarize(table):
    blind, status = {}, Counter()
    overlap = dict.fromkeys(OVERLAP, 0)
    examined = 0
    for prompt, row in table.items():
        decisions = paths(prompt, row)
        status[row["status"]] += 1
        if row["overlap"] is not None:
            examined += 1
            for key, matched in zip(OVERLAP, row["overlap"], strict=True):
                overlap[key] += int(matched)
        if row["status"] == "ok":
            pair = row["blind"], decisions["no_request"]
            if blind.setdefault(prompt.history, pair) != pair:
                raise ValueError("Current request reached the query-blind reader")
    return {
        "status": dict(sorted(status.items())), "histories_checked": len(blind),
        "training_overlap": {"examined": examined, "unavailable": len(table) - examined, **overlap},
    }


def training_views(step, rows, expected):
    views, histories, requests = set(), set(), set()
    stamp = hashlib.sha256()
    for row in rows:
        view = step.view(row.item)
        signature = view.signature()
        views.add(signature)
        histories.add(data.digest(data.canonical((view.words, view.sentence))))
        requests.add(data.digest(data.canonical(view.request)))
        stamp.update(row.item.encoded())
        stamp.update(step.canonical((row.source, signature, row.label.path, row.label.index, row.label.signs)))
    if (
        stamp.hexdigest() != expected["training"] or len(rows) != expected["rows"]
        or len(views) != expected["unique_masked"]
    ):
        raise ValueError("Training overlap cohort differs from P84 fit")
    return views, histories, requests


def trace(choice):
    return choice.path, choice.index, choice.fact_margin, choice.rule_margin, choice.auxiliary


class Pinned:
    def __init__(self, receipt):
        from scripts import v6_grounded_step as step
        from scripts import v6_grounded_step_capture as capture
        from scripts import v6_grounded_step_data as training
        from scripts import v6_grounded_step_encoder as features
        from scripts import v6_grounded_step_fit as fit
        from scripts import v6_grounded_step_run as run

        identity, packet = receipt["identity"], receipt["result"]
        if (
            run.environment() != identity["environment"] or step.SYSTEMS != data.HEADS
            or step.WIDTH != LIMITS["history_words"] or step.MAX_PIECES != LIMITS["wordpieces"]
            or step.LIMIT != LIMITS["max_run"] or step.surface.WORD.pattern != data.WORD.pattern
            or packet["sha256"] != data.SPEC["predict"]["fit_sha256"]
        ):
            raise ValueError("Changed P84 runtime, reader, or tokenizer")
        self.step = step
        self.states = fit.restore(run.read_packet(run.ARTIFACT["fit"], packet))
        self.views, self.histories, self.requests = training_views(step, training.training(), receipt["training"])
        self.encoder = features.Encoder()
        self.predict = capture.predictions
        self.infer = fit.infer

    def __call__(self, prompt):
        if not prompt.request.strip() or not all(turn.strip() for turn in prompt.history.split("\n")):
            return invalid("empty")
        if max(len(prompt.request), len(prompt.history)) > LIMITS["characters_each"]:
            return invalid("over_chars")
        if len(data.words(prompt.history)) > LIMITS["history_words"]:
            return invalid("over_words")
        try:
            item = self.step.Input(prompt.history, prompt.request)
            layout = self.step.view(item)
            unbound = self.step.view(self.step.Input(prompt.history))
        except ValueError:
            return invalid("layout")
        if not layout.request or not self.step.local.words(prompt.request):
            return invalid("empty")
        if layout.words != data.words(prompt.history) or layout.request != data.words(prompt.request):
            raise ValueError("P84 token projection changed")
        overlap = [
            layout.signature() in self.views,
            data.digest(data.canonical((layout.words, layout.sentence))) in self.histories,
            data.digest(data.canonical(layout.request)) in self.requests,
        ]
        try:
            self.encoder.tokenize(layout)
            self.encoder.tokenize(unbound)
        except ValueError as exc:
            if str(exc) == "Incomplete, padded or overlength MiniLM input":
                return invalid("wordpieces", overlap)
            if str(exc) in (
                "WordPiece crosses a source token boundary", "WordPiece alignment omitted an input word",
            ):
                return invalid("alignment", overlap)
            raise
        choices, _ = self.predict(item, self.states, self.encoder, self.infer, defaultdict(list), swap=False)
        if set(choices) != set(data.HEADS):
            raise ValueError("Missing P84 arm")
        checks = {name: trace(choice.check(layout)) for name, choice in choices.items()}
        main, forced = choices["shared"], choices["forced_choice"]
        if (main.fact_margin, main.rule_margin) != (forced.fact_margin, forced.rule_margin) or any(
            choice.fact_margin * (1 if choice.path else -1) < -1e-8
            for name, choice in choices.items() if name != "forced_choice"
        ):
            raise ValueError("Changed presence margins")
        row = {
            "status": "ok", "paths": {k: list(v.path) for k, v in choices.items()},
            "trace": data.digest(data.canonical(checks)), "blind": data.digest(data.canonical(checks["no_request"])),
            "overlap": overlap,
        }
        paths(prompt, row)
        return row
