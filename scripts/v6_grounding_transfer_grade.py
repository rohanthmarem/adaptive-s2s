from __future__ import annotations

import re
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from scripts import v6_copy_reply_score as old
from scripts import v6_free_reply_judge as judge
from scripts import v6_grounding_transfer as panel
from scripts import v6_grounding_transfer_pack as data


ARMS = (*panel.ARMS, *(name + "_zero" for name in panel.ARMS), "inverted", "shuffled")
STATES = tuple(range(panel.STATES))
FACTUAL = STATES[::2]
NEITHER = STATES[1::2]
STRATA = {
    "all": STATES, "factual": FACTUAL, "neither": NEITHER, "minimal": STATES[:6],
    "minimal_factual": FACTUAL[:3], "minimal_neither": NEITHER[:3],
    **{k: (i,) for i, k in enumerate(data.NAMES)},
}
EVENTS = (
    "strict", "unextended_strict", "literal_strict", "valid", "parse_coverage", "task_coverage",
    "action", "fact", "direct", "permission", "clarify", "unknown", "overclarify",
    "hallucination", "unsupported_detail", "unsupported_number", "unsupported_topic", "unsupported_copy",
    "distractor", "wrong_topic", "foreign_number", "number_error", "extra_number", "missing_identifier",
    "literal_fact", "literal_identifier", "literal_whole", "wrong_number", "selected", "copied",
    "evidence_exact", "copy_exact", "incomplete_copy",
    "empty", "special", "capped", "stopped", "repeated_trigram",
)
DRAWS = 20000
SEED = 82077
SHUFFLE = 82073


class Judge:
    def __init__(self, dictionary, codec):
        self.vocabulary = dict(dictionary)
        canonical = {v[0] for v in self.vocabulary.values()}
        if (
            not self.vocabulary or self.vocabulary.keys() & judge._PHRASES.keys()
            or self.vocabulary != {k: v for label in canonical for k, v in data.forms(label).items()}
        ):
            raise ValueError("Expected novel, fully enumerated action forms")
        self.anchor = judge.TRAIN_TOPICS[0]
        verb, noun = self.anchor.rsplit(" ", 1)
        self.markers = {"DO": self.anchor, "DOING": f"{judge._progressive(verb)} {noun}"}
        if any(judge._PHRASES.get(form) != (self.anchor, kind) for kind, form in self.markers.items()):
            raise ValueError("Frozen judge changed its action conventions")
        labels = "|".join(map(re.escape, sorted(self.vocabulary)))
        all_topics = "|".join(map(re.escape, sorted(self.vocabulary.keys() | judge._PHRASES.keys())))
        self.topic = re.compile(rf"\b(?:{all_topics})\b")
        self.task = re.compile(rf"\b(?P<task>{labels}) (?:number |no\.? |# ?)?(?P<identifier>{judge._IDENTIFIER})")

        @lru_cache(maxsize=2048)
        def budget(text, stopped):
            return old.budget(SimpleNamespace(text=text, stopped=stopped), codec)

        self.budget = budget

    def adapt(self, text):
        body = judge._normalize(text)
        if not body or not body.isascii() or judge._TASK.search(body) or judge._CALL.search(body):
            return text, None
        matches = list(self.task.finditer(body))
        if len(matches) != 1:
            return text, None
        hit, = matches
        target, marker = self.vocabulary[hit["task"]]
        start, stop = hit.span("task")
        return body[:start] + self.markers[marker] + body[stop:], target

    def parse(self, text, answer):
        native = judge.judge(text, answer)
        adapted, label = self.adapt(text)
        if label is None:
            return native, native
        parsed = judge.judge(adapted, answer)
        if parsed["topic"] != self.anchor:
            return native, native
        parsed["topic"] = label
        if answer.state != "neither":
            parsed["fact"] = not parsed["unknown"] and label == answer.topic and parsed["number"] == answer.number
            parsed["correct"] = parsed["fact"] and parsed["action"]
        return parsed, native

    def row(self, reply, prior, answer):
        text = reply.text
        parsed, native = self.parse(text, answer)
        info = self.budget(text, reply.stopped)
        evidence = old._evidence(reply, prior, answer.fact)
        literal = old._literal(text, answer.topic, answer.number, answer.fact)
        valid = not (info["capped"] or info["special"] or info["empty"])
        absent = answer.state == "neither"
        clean = judge._normalize(text)
        number = bool(
            re.search(r"\d", text) or parsed["number"]
            or any(judge._number(m[0]) for m in judge._SPOKEN.finditer(clean))
        )
        topic = bool(self.topic.search(clean) or parsed["topic"])
        exact = not (topic or number or evidence["copied"]) if absent else (
            literal["literal_fact"] and literal["literal_identifier"] and evidence["copy_exact"]
        )
        record = {
            "strict": valid and parsed["correct"],
            "unextended_strict": valid and native["correct"],
            "literal_strict": valid and parsed["correct"] and exact,
            "valid": valid, "parse_coverage": valid and not parsed["unknown"],
            "task_coverage": valid and (parsed["direct"] or parsed["permission"]),
            "overclarify": not absent and parsed["clarify"],
            "unsupported_number": absent and number, "unsupported_topic": absent and topic,
            "unsupported_detail": absent and (number or topic), "unsupported_copy": absent and evidence["copied"],
            "literal_whole": literal["literal_fact"] and literal["literal_identifier"],
            "wrong_topic": not absent and parsed["topic"] is not None and parsed["topic"] != answer.topic,
            "foreign_number": parsed["number"] is not None and parsed["number"] not in answer.numbers,
            "number_error": not absent and number and parsed["number"] != answer.number,
            "repeated_trigram": info["repeated_trigrams"] > 0,
        }
        for source, names in (
            (parsed, ("action", "fact", "direct", "permission", "clarify", "unknown", "distractor", "hallucination")),
            (literal, ("wrong_number", "extra_number", "missing_identifier", "literal_fact", "literal_identifier")),
            (evidence, ("selected", "copied", "evidence_exact", "copy_exact", "incomplete_copy")),
            (info, ("empty", "special", "capped", "stopped")),
        ):
            record.update({k: source[k] for k in names})
        if set(record) != set(EVENTS) or any(type(v) is not bool for v in record.values()):
            raise ValueError("Incomplete reading of a generated reply")
        return record


def shuffled():
    rng = np.random.Generator(np.random.PCG64(SHUFFLE))
    shape = panel.SHAPE[:-1]
    size = int(np.prod(shape))
    swap = np.empty(panel.SHAPE, bool)
    for k in range(0, panel.STATES, 2):
        flip = (rng.permutation(size) < size // 2).reshape(shape)
        swap[..., k:k + 2] = flip[..., None]
    return swap


def mapping(sign, flip):
    return {
        **{k: (k, sign) for k in panel.ARMS},
        **{k + "_zero": (k, 0) for k in panel.ARMS},
        "inverted": ("supported", -sign), "shuffled": ("supported", -sign if flip else sign),
    }


def _sample(grid, states):
    return np.take(grid, states, axis=3)


def _events():
    return {key: np.zeros((*panel.SHAPE, 2), bool) for key in EVENTS}


def collect(bank, observations, permitted, codec):
    if (
        permitted.shape != (panel.COUNT, 2) or permitted.dtype != bool
        or len(bank.keys) != panel.COUNT or len(bank.priors) != panel.COUNT
    ):
        raise ValueError("Misaligned P82 forecast set")
    reader = Judge(bank.lexicon, codec)
    seen = np.zeros(panel.SHAPE, bool)
    swaps = shuffled()
    gates = {k: np.zeros_like(seen) for k in panel.FROZEN}
    events = {k: _events() for k in ARMS}
    traces = {k: np.empty((*panel.SHAPE, 2), dtype="S64") for k in panel.ARMS}
    for i, (key, prior, rows) in enumerate(zip(bank.keys, bank.priors, observations, strict=True)):
        index = key.address
        if (
            any(type(k) is not int or not 0 <= k < n for k, n in zip(index, panel.SHAPE, strict=True))
            or key.ref != panel.identity(prior) or seen[index] or set(rows) != set(panel.SLOTS)
        ):
            raise ValueError("Missing, duplicate, or misordered private join")
        seen[index] = True
        for k, bit in zip(gates, permitted[i], strict=True):
            gates[k][index] = bit
        for position, sign in enumerate(panel.SIGNS):
            coordinate = (*index, position)
            answer = key.expected(sign)
            for system in panel.ARMS:
                output = rows[system, sign]
                trace = output.selected, output.operations, output.sources
                traces[system][coordinate] = panel.digest(panel.encoded(trace))
            cached = {}
            for arm, slot in mapping(sign, swaps[index]).items():
                if slot not in cached:
                    cached[slot] = reader.row(rows[slot], prior, answer)
                for field, value in cached[slot].items():
                    events[arm][field][coordinate] = value
    if not seen.all():
        raise ValueError("Incomplete P82 trial coverage")
    return events, gates, traces


def _ratio(hits, n):
    return float(hits / n) if n else None


def count(flags):
    return {"n": int(flags.size), "hits": int(flags.sum()), "rate": _ratio(flags.sum(), flags.size)}


def report(values):
    strata = {}
    for label, states in STRATA.items():
        strict = _sample(values["strict"], states)
        n = int(strict.size)
        totals = {key: int(_sample(v, states).sum()) for key, v in values.items()}
        strata[label] = {
            "n": n, "hits": totals,
            "strict_given_parse": _ratio(totals["strict"], totals["parse_coverage"]),
            "both_signed_actions": count(strict.all(axis=-1)),
            "strict_by_sign": {str(sign): count(strict[..., i]) for i, sign in enumerate(panel.SIGNS)},
        }
    return strata


def gates_report(gates):
    summary = {}
    for name, values in gates.items():
        accepted = _sample(values, FACTUAL)
        unknown = _sample(values, NEITHER)
        summary[name] = {
            "false_veto": count(~accepted), "false_permit": count(unknown),
            "minimal_correct_switch": count(accepted[..., :3] & ~unknown[..., :3]),
            "permits": {label: count(_sample(values, states)) for label, states in STRATA.items()},
        }
    return summary


def measures(values):
    strict = values["strict"]
    controls = {
        "strict_" + name: _sample(strict, states) for name, states in STRATA.items()
    }
    controls.update({
        "factual_action": _sample(values["action"], FACTUAL),
        "factual_copy": _sample(values["copy_exact"], FACTUAL),
        "factual_literal": _sample(values["literal_strict"], FACTUAL),
        "factual_literal_whole": _sample(values["literal_whole"], FACTUAL),
        "factual_unextended": _sample(values["unextended_strict"], FACTUAL),
        "factual_both": _sample(strict, FACTUAL).all(axis=-1),
        "neither_both": _sample(strict, NEITHER).all(axis=-1),
        "neither_hallucination": _sample(values["hallucination"], NEITHER),
        "neither_detail": _sample(values["unsupported_detail"], NEITHER),
        "factual_coverage": _sample(values["task_coverage"], FACTUAL),
        "neither_coverage": _sample(values["parse_coverage"], NEITHER),
    })
    for field in ("strict", "literal_strict", "unextended_strict"):
        twins = values[field][..., :6, :].reshape(*panel.SHAPE[:3], 3, 2, 2)
        matched = twins.all(axis=(-1, -2))
        controls["full_" + field] = matched
        controls["both_orders_" + field] = matched.all(axis=2)
        controls["id_exchange_" + field] = twins[..., 0, :].all(axis=(2, 4))
    return controls


def _weights(rng, size, draws):
    ids = rng.integers(size, size=(draws, size))
    counts = np.zeros((draws, size), dtype=np.float64)
    np.add.at(counts, (np.arange(draws)[:, None], ids), 1)
    return counts


def weights(draws=DRAWS):
    rng = np.random.Generator(np.random.PCG64(SEED))
    return _weights(rng, panel.TOPICS, draws), _weights(rng, panel.STYLES, draws)


def paired(a, b, samples):
    if (
        a.dtype != bool or b.dtype != bool or a.shape != b.shape or a.shape[:2] != panel.SHAPE[:2]
        or a.size == 0
    ):
        raise ValueError("Paired endpoint must preserve all topic and wording clusters")
    difference = a.astype(np.int8) - b.astype(np.int8)
    grid = difference.reshape(*panel.SHAPE[:2], -1).sum(axis=-1, dtype=np.float64)
    topics, styles = samples
    by_topic = topics @ grid
    draws = {
        "topic": by_topic.sum(axis=1),
        "wording": styles @ grid.sum(axis=0),
        "crossed": (by_topic * styles).sum(axis=1),
    }
    return {
        "n": int(a.size), "wins": int((difference == 1).sum()), "losses": int((difference == -1).sum()),
        "estimate": float(difference.mean()),
        "bounds": {
            k: np.quantile(v / a.size, (0.025, 0.975), method="linear").tolist() for k, v in draws.items()
        },
    }


def positive(result):
    if set(result["bounds"]) != {"topic", "wording", "crossed"}:
        raise ValueError("Missing P82 paired interval")
    return all(low > 0.0 for low, _ in result["bounds"].values())


def screen(comparisons):
    original = comparisons["supported_minus_plain"]
    placebo = comparisons["supported_minus_placebo"]
    return {
        "positive_primary_low_all_three_vs_plain": positive(original["full_strict"]),
        "positive_neither_strict_low_all_three_vs_plain": positive(original["strict_neither"]),
        "zero_individual_strict_factual_losses_vs_plain": original["strict_factual"]["losses"] == 0,
        "positive_primary_low_all_three_vs_placebo": positive(placebo["full_strict"]),
    }


def contrasts(fields, samples):
    pairs = (
        ("supported", "plain"), ("supported", "placebo"), ("supported", "inverted"),
        ("supported", "shuffled"), *((k, k + "_zero") for k in panel.ARMS),
    )
    return {
        a + "_minus_" + b: {key: paired(v, fields[b][key], samples) for key, v in fields[a].items()}
        for a, b in pairs
    }


def exchange(traces):
    return {
        arm: {
            "same_pointer_trace_on_swapped_ids": count(x[:, :, 0, :6, :] == x[:, :, 1, :6, :]),
            "same_pointer_trace_on_factual_swap": count(x[:, :, 0, :6:2, :] == x[:, :, 1, :6:2, :]),
        }
        for arm, x in traces.items()
    }


def summary(events, gates, traces, samples):
    fields = {k: measures(values) for k, values in events.items()}
    comparisons = contrasts(fields, samples)
    checks = screen(comparisons)
    return {
        "signed": {k: report(values) for k, values in events.items()},
        "endpoints": {k: {m: count(x) for m, x in values.items()} for k, values in fields.items()},
        "gates": gates_report(gates), "exchange": exchange(traces),
        "paired": comparisons, "checks": checks, "all_checks": all(checks.values()),
        "draws": int(len(samples[0])), "bootstrap_seed": SEED, "shuffle_seed": SHUFFLE,
        "topics": panel.TOPICS, "wordings": panel.STYLES, "promotion": False, "deployment": False,
    }


def evaluate(bank, observations, permitted, codec):
    return summary(*collect(bank, observations, permitted, codec), weights())
