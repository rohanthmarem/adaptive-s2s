from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass

from scripts import policy_spokenwoz_data as data


FIELDS = {"singleton": ("absent", "new"), "quartet": ("first", "absent", "retained", "second")}
TRIM = frozenset(data.SPEC["predict"]["trim_words"])
EMPTY = frozenset(data.SPEC["truth"]["empty"])
UNSPECIFIED = frozenset(data.SPEC["truth"]["unspecified"])
RUN = data.SPEC["predict"]["limits"]["max_run"]
SAMPLES = 4096
SEED = 87031
Path = tuple[int, ...] | None


@dataclass(frozen=True, slots=True)
class State:
    status: str
    value: tuple[str, ...] = ()


def state(turn, key):
    domain, field = key
    entries = [v for name, v in turn.metadata.items() if data.normal(name) == domain]
    if len(entries) != 1 or type(entries[0]) is not dict:
        return State("missing")
    found = []
    for section, table in entries[0].items():
        if data.normal(section) not in ("book", "semi") or type(table) is not dict:
            continue
        for slot, value in table.items():
            if data.normal(slot) != "booked" and data.field_name(domain, slot, section) == field:
                found.append(value)
    if len(found) != 1 or type(found[0]) is not str:
        return State("missing")
    normalized = " ".join(found[0].casefold().split()).replace("’", "'")
    if normalized in EMPTY:
        return State("empty")
    if normalized in UNSPECIFIED:
        return State("unspecified")
    return State("explicit", data.words(found[0]))


def informed(turn, key):
    return {
        data.words(arg[1]) if type(arg[1]) is str else ()
        for domain, intent, slot, arg in turn.acts
        if intent == "inform" and (domain, data.field_name(domain, slot)) == key
    }


def starts(tokens, target):
    return [i for i in range(len(tokens) - len(target) + 1) if tokens[i:i + len(target)] == target]


@dataclass(frozen=True, slots=True)
class Evidence:
    attestation: str
    source: str
    prior: bool
    echo: bool
    masked_collision: bool
    chars: tuple[int, int, int] | None
    path: Path


def locate(turns, start, q, value):
    caller = turns[q + 1]
    values = informed(caller, turns[q].field)
    if not values:
        attestation = "missing"
    elif len(values) > 1:
        attestation = "conflict"
    else:
        attestation = "matched" if value in values else "mismatch"
    before = [data.words(turns[j].text) for j in range(start - 1, q, 2)]
    tokens = data.words(caller.text)
    prior = any(starts(words, value) for words in before)
    matches = starts(tokens, value)
    echo = bool(starts(data.words(turns[q].text), value))
    masked = tuple(data.DIGITS.sub("0", w) for w in value)
    collision = any(
        original[pos:pos + len(value)] != value
        for original in [*before, tokens]
        for pos in starts(tuple(data.DIGITS.sub("0", w) for w in original), masked)
    )
    chars, path = None, None
    if not matches:
        status = "absent"
    elif len(matches) > 1:
        status = "ambiguous"
    else:
        status = "unique" if len(value) <= RUN else "over_length"
        first = matches[0]
        spans = tuple(data.WORD.finditer(caller.text))
        left, right = spans[first].start(), spans[first + len(value) - 1].end()
        chars = (q + 1, left, right)
        if data.words(caller.text[left:right]) != value:
            raise ValueError("Character mapping failed")
        if status == "unique" and not prior and attestation == "matched":
            index = sum(map(len, before)) + first
            path = tuple(range(index, index + len(value)))
    return Evidence(attestation, status, prior, echo, collision, chars, path)


@dataclass(frozen=True, slots=True)
class Outcome:
    state: str
    gold: tuple[Path, ...] = ()
    evidence: tuple[Evidence, ...] = ()
    unchanged_empty: bool = False

    @property
    def copyable(self):
        return self.state == "eligible" and all(item is not None for item in self.gold)


def outcome(turns, win):
    first = win.start
    queries = (first,) if win.kind == "singleton" else (first, first + 2)
    before = [state(turns[q], turns[q].field) for q in queries]
    if len(queries) == 2:
        before.append(state(turns[first], turns[first + 2].field))
    after = [state(turns[q + 2], turns[q].field) for q in queries]
    if any(s.status == "missing" for s in before + after):
        return Outcome("missing_state")
    if any(s.status != "empty" for s in before):
        return Outcome("not_empty")
    if any(s.status == "empty" for s in after):
        negative = win.kind == "singleton" and not informed(turns[first + 1], turns[first].field)
        return Outcome("empty_post", ((), ()) if negative else (), unchanged_empty=negative)
    if any(s.status != "explicit" for s in after):
        return Outcome("unspecified")
    if len(queries) == 2:
        retained = state(turns[first + 4], turns[first].field)
        if retained.status == "missing":
            return Outcome("missing_state")
        if retained != after[0]:
            return Outcome("first_changed")
        if after[0] == after[1]:
            return Outcome("same_value")
    evidence = tuple(locate(turns, first, q, s.value) for q, s in zip(queries, after, strict=True))
    absent = None if evidence[-1].prior else ()
    if win.kind == "singleton":
        gold = (absent, evidence[0].path)
    else:
        gold = (evidence[0].path, absent, evidence[0].path, evidence[1].path)
    return Outcome("eligible", gold, evidence)


def aligned(prompt, turn, method):
    if turn is None:
        return ()
    chunks = [data.words(text) for text in prompt.history.split("\n")]
    if turn < 0:
        turn += len(chunks)
    tokens = chunks[turn]
    offset = sum(map(len, chunks[:turn]))
    indices = [
        offset + i for i, word in enumerate(tokens)
        if any(ch.isalnum() for ch in word) and (method != "linked_content" or word not in TRIM)
    ]
    if not indices:
        return ()
    if method == "first":
        return (indices[0],)
    if method == "last":
        return (indices[-1],)
    return tuple(range(indices[0], indices[-1] + 1))


def actions(win, forecasts):
    cells = win.cells
    if any(prompt not in forecasts or prompt.latest() not in forecasts for prompt in cells):
        raise ValueError("Missing registered input")
    result = {name: tuple(forecasts[p][name] for p in cells) for name in data.HEADS}
    main = result["shared"]
    latest = []
    for cell in cells:
        short = cell.latest()
        path = forecasts[short]["shared"]
        shift = len(data.words(cell.history)) - len(data.words(short.history))
        latest.append(None if path is None else tuple(shift + i for i in path))
    result["last_only"] = tuple(latest)
    if win.kind == "quartet":
        result["swapped_request"] = tuple(main[i] for i in (1, 0, 3, 2))
        links = (1, None, 1, 2)
    else:
        links = (None, 1)
    result["stale"] = main[:len(main) // 2] * 2
    for name in ("whole", "first", "last"):
        result[name] = tuple(aligned(prompt, -1, name) for prompt in cells)
    for name in ("linked_whole", "linked_content"):
        result[name] = tuple(aligned(prompt, turn, name) for prompt, turn in zip(cells, links, strict=True))
    result["abstain"] = ((),) * len(cells)
    if tuple(result) != arms(win.kind):
        raise ValueError("Different control set")
    return result


def arms(kind):
    return data.HEADS + tuple(
        name for name in data.SPEC["predict"]["controls"]
        if kind == "quartet" or name != "swapped_request"
    )


def interval(draws):
    if not draws:
        return None
    values = sorted(draws)
    last = len(values) - 1
    return [values[math.floor(last * 0.025)], values[math.ceil(last * 0.975)]]


class Comparisons:
    def __init__(self, names):
        self.names = names
        self.cluster = defaultdict(Counter)
        self.gains, self.losses = Counter(), Counter()
        self.n = 0

    def add(self, call, flags):
        if flags.keys() != set(self.names) or any(type(v) is not bool for v in flags.values()):
            raise ValueError("Unmatched arms")
        self.n += 1
        self.cluster[call]["n"] += 1
        for name, correct in flags.items():
            self.cluster[call][name] += correct
            self.gains[name] += flags["shared"] and not correct
            self.losses[name] += correct and not flags["shared"]

    def summary(self):
        size = len(self.cluster)
        columns = {
            name: [row[name] / row["n"] for row in self.cluster.values()]
            for name in self.names
        }
        means = {name: math.fsum(col) / size if size else None for name, col in columns.items()}
        draws, differences, minimum = defaultdict(list), defaultdict(list), []
        rng = random.Random(SEED)
        for _ in range(SAMPLES if size else 0):
            selected = rng.choices(range(size), k=size)
            sample = {k: math.fsum(map(col.__getitem__, selected)) / size for k, col in columns.items()}
            for name, rate in sample.items():
                draws[name].append(rate)
                differences[name].append(sample["shared"] - rate)
            minimum.append(min(differences[k][-1] for k in self.names if k != "shared"))
        result = {}
        for name in self.names:
            total = sum(row[name] for row in self.cluster.values())
            gained, lost = self.gains[name], self.losses[name]
            result[name] = {
                "strict": total, "micro": total / self.n if self.n else None,
                "dialogue_mean": means[name], "interval": interval(draws[name]),
                "paired": {
                    "gains": gained, "losses": lost, "ties": self.n - gained - lost,
                    "gain": means["shared"] - means[name] if size else None,
                    "interval": interval(differences[name]),
                },
            }
        result["shared"]["minimum_gain_interval"] = interval(minimum)
        return result


COUNTS = (
    "n", "positive", "absent", "unresolved", "invalid", "null", "nonempty", "correct", "false_support",
    "abstained_positive", "incorrect_nonempty", "same_text_wrong_offset",
)


def record_cell(counts, guess, target, tokens):
    counts["n"] += 1
    counts["positive"] += bool(target)
    counts["absent"] += target == ()
    counts["unresolved"] += target is None
    counts["invalid"] += guess is None
    counts["null"] += guess == ()
    counts["nonempty"] += bool(guess)
    counts["false_support"] += target == () and bool(guess)
    counts["abstained_positive"] += bool(target) and guess == ()
    correct = target is not None and guess == target
    counts["correct"] += correct
    if guess and target and guess != target:
        counts["incorrect_nonempty"] += 1
        if tuple(tokens[j] for j in guess) == tuple(tokens[j] for j in target):
            counts["same_text_wrong_offset"] += 1
    return correct


class Panel:
    def __init__(self, kind):
        self.fields = FIELDS[kind]
        self.stats = Comparisons(arms(kind))
        self.overlap = Counter()
        self.cells = {
            name: {field: dict.fromkeys(COUNTS, 0) for field in self.fields}
            for name in self.stats.names
        }

    def add(self, call, decisions, gold, histories, matches):
        if matches is not None:
            self.overlap["cells"] += len(matches)
            self.overlap["unknown_cells"] += sum(row is None for row in matches)
            for i, name in enumerate(("view", "history", "request")):
                hits = sum(row[i] for row in matches if row is not None)
                self.overlap[name + "_cells"] += hits
                self.overlap[name + "_episodes"] += bool(hits)
        flags = {}
        for name, guesses in decisions.items():
            results = [
                record_cell(self.cells[name][label], guess, target, tokens)
                for label, guess, target, tokens in zip(self.fields, guesses, gold, histories, strict=True)
            ]
            flags[name] = all(results)
        self.stats.add(call, flags)

    def report(self):
        summaries = self.stats.summary()
        for name in self.cells:
            summaries[name]["cells"] = self.cells[name]
        return {
            "n": self.stats.n, "dialogs": len(self.stats.cluster), "arms": summaries,
            "training_overlap": dict(self.overlap),
        }


def original_words(turns, win):
    n = 2 if win.kind == "singleton" else 3
    chunks = [data.words(turns[win.start - 1 + 2 * i].text) for i in range(n)]
    before = sum(chunks[:-1], ())
    histories = (before, before + chunks[-1])
    if n == 3:
        histories = (histories[0], histories[0], histories[1], histories[1])
    for original, cell in zip(histories, win.cells, strict=True):
        if tuple(data.DIGITS.sub("0", word) for word in original) != data.words(cell.history):
            raise ValueError("Unmasked ordinal remapping failed")
    return histories


class Endpoints:
    def __init__(self, kind):
        self.kind = kind
        self.states = Counter()
        self.state_calls = defaultdict(set)
        self.initial_second_status = Counter()
        self.panels = {name: Panel(kind) for name in ("all_state", "copyable")}
        if kind == "singleton":
            self.panels["unchanged_empty"] = Panel(kind)
        self.evidence = [defaultdict(Counter) for _ in range(1 if kind == "singleton" else 2)]

    def add(self, call, turns, win, forecasts, overlap):
        result = outcome(turns, win)
        self.states[result.state] += 1
        self.state_calls[result.state].add(call)
        if win.kind == "quartet":
            self.initial_second_status[state(turns[win.start], turns[win.start + 2].field).status] += 1
        if result.state != "eligible" and not result.unchanged_empty:
            return
        histories = original_words(turns, win)
        decisions = actions(win, forecasts)
        matches = [overlap[p] for p in win.cells] if overlap is not None else None
        if result.unchanged_empty:
            self.panels["unchanged_empty"].add(call, decisions, result.gold, histories, matches)
            return
        for totals, item in zip(self.evidence, result.evidence, strict=True):
            totals["attestation"][item.attestation] += 1
            totals["source"][item.source] += 1
            for key in ("prior", "echo", "masked_collision"):
                totals["flags"][key] += int(getattr(item, key))
            totals["flags"]["mapped_chars"] += int(item.chars is not None)
            totals["flags"]["copyable"] += int(item.path is not None)
        self.panels["all_state"].add(call, decisions, result.gold, histories, matches)
        if result.copyable:
            self.panels["copyable"].add(call, decisions, result.gold, histories, matches)

    def report(self):
        return {
            "structural": sum(self.states.values()), "states": dict(self.states),
            "dialogs_by_state": {k: len(calls) for k, calls in self.state_calls.items()},
            "second_field_at_first_request": dict(self.initial_second_status),
            "evidence": [{k: dict(v) for k, v in totals.items()} for totals in self.evidence],
            **{name: panel.report() for name, panel in self.panels.items()},
        }


def transfer_pass(n, calls, lower, shared_false, control_false):
    return bool(
        n >= 50 and calls >= 50 and lower is not None and lower > 0
        and control_false and shared_false <= min(control_false)
    )


def conclusion(quartet):
    main = quartet["all_state"]["arms"]
    copy = quartet["copyable"]
    bounds = main["shared"]["minimum_gain_interval"]
    means = {k: v["dialogue_mean"] for k, v in main.items() if k != "shared" and v["dialogue_mean"] is not None}
    best = sorted(k for k, value in means.items() if value == max(means.values()))
    support = {k: v["cells"]["absent"]["false_support"] for k, v in copy["arms"].items()}
    passed = transfer_pass(
        copy["n"], copy["dialogs"], bounds[0] if bounds else None, support["shared"], [support[k] for k in best],
    )
    sufficient = min(copy["n"], copy["dialogs"]) >= 50
    return {
        "best_all_state_controls": best, "absence_false_support": support, "transfer": passed,
        "status": "feasibility_only" if not sufficient else ("passed" if passed else "not_demonstrated"),
    }


def span_status(text, span):
    if (
        type(span) is not list or len(span) != 5 or type(span[2]) is not str
        or any(type(x) is not int for x in span[3:])
    ):
        return "malformed"
    target = data.words(span[2])
    start, end = span[3:]
    split = text.split()
    word = bool(target) and 0 <= start <= end < len(split) and data.words(" ".join(split[start:end + 1])) == target
    char = bool(target) and 0 <= start < end <= len(text) and data.words(text[start:end]) == target
    return "both" if word and char else "word_only" if word else "character_only" if char else "neither"


def evaluate(records, forecasts, check=None, *, overlap=None):
    endpoints = {k: Endpoints(k) for k in FIELDS}
    spans = Counter()

    def audit(turn):
        spans.update(span_status(turn.text, span) for span in turn.spans)

    def observe(call, turns, win):
        if check is not None:
            check()
        endpoints[win.kind].add(call, turns, win, forecasts, overlap)

    survey, cells = data.survey(records, observe, audit)
    if set(cells) != forecasts.keys() or overlap is not None and set(cells) != overlap.keys():
        raise ValueError("Unexpected forecast set")
    report = {kind: stats.report() for kind, stats in endpoints.items()}
    for kind, result in report.items():
        if (
            result["structural"] != survey["counts"][kind]
            or result["states"].get("eligible", 0) != result["all_state"]["n"]
            or result["copyable"]["n"] > result["all_state"]["n"]
        ):
            raise ValueError("Mismatched endpoint counts")
    return survey, {**report, "spans": {"n": sum(spans.values()), **spans}, **conclusion(report["quartet"])}
