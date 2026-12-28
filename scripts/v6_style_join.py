from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product

import numpy as np

from scripts import reasoning_styletalk_fit as fit
from scripts import reasoning_styletalk_model as model
from scripts.reasoning_direct_store import require
from scripts.v6_style_handoff import query_order

PRIMARY = "small_soft"
SIGNALS = (*model.BLOCKS, model.ROTATED)
ROTATIONS = ("fixed_input", "reversed_audio_in_context", "circular_audio")
EXTRA = ("small_wide_mean", "reversed_style", "uniform", *ROTATIONS)
VETO = (
    *[
        f"{name}_{method}"
        for name, method in product(
            (
                "timing",
                "pitch_level_clock",
                "explicit_contour",
                "causal42",
                "static32",
                "uniform",
                "reversed_style",
                model.ROTATED,
                *ROTATIONS,
            ),
            ("soft", "hard"),
        )
    ],
    "small_hard",
    "missing",
    "prior_only",
    "lexical_only",
    "reply_only",
)
INVARIANT = (
    "fixed_input_soft",
    "fixed_input_hard",
    "uniform_soft",
    "uniform_hard",
    "missing",
    "prior_only",
    "lexical_only",
    "reply_only",
)
METHODS = tuple(f"{k}_{mode}" for k, mode in product((*SIGNALS, *EXTRA), ("soft", "hard")))
ARMS = (
    {f"{arm}_{axis}" for arm, axis in product(METHODS, model.NAMES)}
    | set(METHODS)
    | {"missing", "prior_only", "lexical_only", "reply_only"}
)
ORDERED = sorted(ARMS | {"oracle"})


@dataclass(frozen=True)
class Result:
    component: str
    size: int
    kept: bool
    complete: dict
    correct: dict
    covered: dict
    styles: dict
    polarity: bool
    history: str
    current: str
    options: tuple


def winner(keys, scores):
    require(
        len(keys) == len(scores) in (2, 3)
        and all(
            isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x)
            for x in scores
        ),
        "bad_margin",
    )
    first, second = sorted(range(len(keys)), key=scores.__getitem__, reverse=True)[:2]
    return keys[first] if scores[first] - scores[second] > model.EPS else None


def distribution(values):
    require(isinstance(values, list) and len(values) == len(model.AXES), "axis_count")
    parts = []
    for axis, x in zip(model.AXES, values, strict=True):
        y = np.asarray(x)
        require(
            y.dtype.kind == "f"
            and y.shape == (len(axis),)
            and np.isfinite(y).all()
            and (y > 0).all()
            and abs(y.sum() - 1) < 1e-10,
            "probability",
        )
        parts.append(y)
    return tuple(parts)


def index(ledger, labels):
    seen = set()
    members = {}
    dialogues = set()
    for entry in ledger:
        group = entry["group"]
        rows = entry["members"]
        require(group not in dialogues and 1 <= len(rows) <= 3, "bad_group")
        dialogues.add(group)
        answers = set()
        for member in rows:
            key, source, answer = (member[k] for k in ("key", "source", "answer"))
            require(key not in members and source in labels and source not in seen, "identity")
            label, gold = labels[source]
            require(
                len(label) == 3
                and all(
                    type(v) is int and 0 <= v < len(axis)
                    for v, axis in zip(label, model.AXES, strict=True)
                ),
                "label",
            )
            require(answer == gold and (entry["reasons"] or answer not in answers), "answer")
            seen.add(source)
            answers.add(answer)
            members[key] = (group, label, gold, not entry["reasons"])
    require(seen == set(labels), "annotation_count")
    return members


def challenge(row):
    opts = tuple(row["options"])
    require(tuple(sorted(opts, key=fit.text_hash)) == opts and len(set(opts)) == len(opts), "order")
    return fit.Challenge(
        row["key"], row["group"], model.Words(row["history"], row["current"]), opts
    )


def requests(roster, rows, members):
    xs = [challenge(row) for row in roster]
    expected = sorted((k for k, t in members.items() if t[3]), key=query_order)
    require(expected == [x.key for x in xs] == [t["query"] for t in rows], "roster")
    by_group = fit.by_group(xs)
    for items in by_group.values():
        opts = items[0].options
        require(
            len(opts) == len(items)
            and all(x.options == opts and members[x.key][0] == x.group for x in items),
            "option_count",
        )
        require(
            {fit.text_hash(v) for v in opts} == {members[x.key][2] for x in items}, "candidate_gold"
        )
    return xs, by_group


def parse(row, req):
    n = len(req.options)
    fields = {"query", "candidates", "prior", "audio", "replies", "orders"}
    if n > 1:
        fields.update(("scores", "picks", "rotation"))
        require(row["scores"].keys() == row["picks"].keys() == ARMS, "arm_set")
    require(
        set(row) == fields
        and type(row["orders"]) is int
        and row["orders"] == (math.factorial(n) if n > 1 else 0),
        "row_shape",
    )
    keys = list(map(fit.text_hash, req.options))
    require(row["candidates"] == keys and len(row["replies"]) == n, "reply_order")
    require(set(row["audio"]) == set(SIGNALS), "audio_set")
    audio = {name: distribution(part) for name, part in row["audio"].items()}
    heard = model.Listening(distribution(row["prior"]), audio)
    post = [distribution(p) for p in row["replies"]]
    if n == 1:
        return heard, [model.Choice(post[0], 0.0, 0.0)]
    for arm in ARMS:
        require(winner(keys, row["scores"][arm]) == row["picks"][arm], "changed_winner")
    for arm in METHODS:
        values = np.array([row["scores"][f"{arm}_{ax}"] for ax in model.NAMES])
        require(np.allclose(values.sum(0), row["scores"][arm], atol=1e-12, rtol=0), "axis_total")
    return heard, [
        model.Choice(p, row["scores"]["lexical_only"][i], row["scores"]["reply_only"][i])
        for i, p in enumerate(post)
    ]


def check_scores(row, lookup, siblings, donor):
    k = row["query"]
    fixed = siblings[0]
    shifted = siblings[(siblings.index(k) + 1) % len(siblings)]
    require(row["rotation"] == [fixed, shifted, donor], "rotations")
    heard, choices = lookup[k]
    diagnostics = {
        name: lookup[origin][0].audio["small"]
        for name, origin in zip(ROTATIONS[:2], (fixed, shifted), strict=True)
    }
    scores, picks, orders = model.compare(heard, choices, diagnostics)
    require(orders == row["orders"], "orders")
    for name, values in scores.items():
        require(values == row["scores"][name], "mapped_scores")
        pos = picks[name]
        require(
            (None if pos is None else row["candidates"][pos]) == row["picks"][name],
            "mapped_choices",
        )


def style_scores(heard, choices, answer, label):
    a = heard.audio
    mean = tuple(0.5 * (x + y) for x, y in zip(a["small"], a["wide"], strict=True))
    arms = a | {
        "small_wide_mean": mean,
        "text_prior": heard.prior,
        "text_gold_diagnostic": choices[answer].posterior,
    }
    return {
        name: tuple(
            int(axis.argmax() == target) for axis, target in zip(values, label, strict=True)
        )
        for name, values in arms.items()
    }


def join(ledger, roster, rows, labels):
    members = index(ledger, labels)
    xs, groups = requests(roster, rows, members)
    lookup = {req.key: parse(row, req) for req, row in zip(xs, rows, strict=True)}
    by_key = {r["query"]: r for r in rows}
    for request, donor in zip(xs, fit.circular(xs), strict=True):
        if len(request.options) > 1:
            siblings = [x.key for x in groups[request.group]]
            check_scores(by_key[request.key], lookup, siblings, xs[donor].key)
    results = []
    for group in ledger:
        size = len(group["members"])
        axes = [members[x["key"]][1] for x in group["members"]]
        polarity = len({a[1:] for a in axes}) == 1 and len({a[0] for a in axes}) == size
        methods = ORDERED if size > 1 else ()
        correct = dict.fromkeys(methods, 0)
        covered = dict.fromkeys(methods, 0)
        styles = defaultdict(list)
        items = groups.get(group["group"], [])
        for x in items:
            row = by_key[x.key]
            _, label, gold, _ = members[x.key]
            idx = row["candidates"].index(gold)
            heard, choices = lookup[x.key]
            for name, vals in style_scores(heard, choices, idx, label).items():
                styles[name].append(vals)
            if size == 1:
                continue
            m = model.oracle(heard.prior, choices, label)
            votes = row["picks"] | {"oracle": None if m is None else row["candidates"][m]}
            for arm, pick in votes.items():
                correct[arm] += int(pick == gold)
                covered[arm] += int(pick is not None)
        success = {arm: int(count == size) for arm, count in correct.items()}
        if size > 1 and items:
            for name in INVARIANT:
                require(len({by_key[x.key]["picks"][name] for x in items}) == 1, "invariant")
            require(not covered["prior_only"] and not covered["missing"], "abstain")
        w = items[0].words if items else model.Words("", "")
        results.append(
            Result(
                group["component"],
                size,
                bool(items),
                success,
                correct,
                covered,
                dict(styles),
                polarity,
                w.history,
                w.current,
                items[0].options if items else (),
            )
        )
    return results


def sign_probability(deltas):
    observed = abs(sum(int(v) for v in deltas))
    if not observed:
        return 1.0
    frequencies = Counter(abs(int(v)) for v in deltas if v)
    mass = {0: 1}
    for score, n in frequencies.items():
        shift = [((n - 2 * j) * score, math.comb(n, j)) for j in range(n + 1)]
        states = Counter()
        for value, count in mass.items():
            for jump, factor in shift:
                states[value + jump] += count * factor
        mass = states
    return sum(count for v, count in mass.items() if abs(v) >= observed) / 2 ** sum(
        frequencies.values()
    )


def effects(outcomes, arms, components, contrasts):
    y = np.asarray(outcomes)
    require(
        y.shape == (len(components), len(arms))
        and len(components) > 0
        and len(arms) == len(set(arms))
        and np.isin(y, [0, 1]).all(),
        "effects_shape",
    )
    delta = np.stack(
        [y[:, arms.index(k)].astype(int) - y[:, arms.index(z)] for k, z in contrasts], axis=1
    )
    _, indices, counts = np.unique(components, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), len(contrasts)), dtype=np.int64)
    np.add.at(sums, indices, delta)
    rng = np.random.default_rng(60281)
    sample = np.empty((10000, len(contrasts)))
    for start in range(0, len(sample), 200):
        selected = rng.integers(0, len(counts), (200, len(counts)))
        sample[start : start + 200] = 100 * sums[selected].sum(1) / counts[selected].sum(1)[:, None]
    intervals = np.quantile(sample, [0.025, 0.975], axis=0)
    output = {}
    for j, (left, right) in enumerate(contrasts):
        d = delta[:, j]
        output[f"{left}-{right}"] = {
            "delta_pp": float(100 * d.mean()),
            "wins": int((d > 0).sum()),
            "losses": int((d < 0).sum()),
            "ties": int((d == 0).sum()),
            "components": len(counts),
            "interval_pp": intervals[:, j].tolist(),
            "p_dialogue": sign_probability(d),
            "p_component": sign_probability(sums[:, j]),
        }
    return output


def decide(effect, counts, effective):
    gates = {
        "positive_interval": effect["interval_pp"][0] > 0,
        "dialogue": effect["p_dialogue"] < 0.05,
        "components": effect["p_component"] < 0.05,
        "delta": effect["delta_pp"] >= 8,
        "net": effect["wins"] - effect["losses"] >= 36,
        "effective": effective >= 307,
        "superiority": all(counts[PRIMARY] > counts[k] for k in VETO),
        "fixed_zero": not any(counts[k] for k in INVARIANT),
    }
    return {"conditions": gates, "passed": all(gates.values())}
