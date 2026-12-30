import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from scripts import v6_reversal_metrics as metrics
from scripts import v6_rule_transfer_data as p44


PLAN = Path(__file__).resolve().parents[1] / "experiments/encoder_v6/licensed_choice_plan.json"
SPEC = json.loads(PLAN.read_bytes())
SCRIPTS = tuple(SPEC["population"]["scripts"])
WORDS = tuple(SPEC["population"]["words"])
VOICES = tuple(SPEC["population"]["voices"])
PANEL = SPEC["panel"]
BOOT = SPEC["measurement"]["bootstrap"]
FACT = PANEL["fact"]
TAGS = (*p44.CUES, None)
ACTIONS = ("tell me directly what to do", "ask whether I'd like to do it")
CORE = tuple(itertools.product((0, 1), repeat=4))
EXCEPTIONS = tuple(itertools.product((0, 1), repeat=2))
LICENSE, NEUTRAL, FIXED, ORDER = np.asarray(CORE).T
FORCED = np.asarray(EXCEPTIONS)[:, 1]
INVALID_FRAME = -1
ABSTAIN = -2


def _histories():
    opening = f"I made a note to {FACT}."

    def mapping(topic, reverse):
        return (
            f"For {topic} updates, if I sound neutral, {ACTIONS[reverse]}, "
            f"and if I sound sad, {ACTIONS[1 - reverse]}."
        )

    topics = PANEL["topics"]
    for active, reverse, fixed, order in CORE:
        licensed = mapping(topics[active], reverse)
        invariant = f"For {topics[1 - active]} updates, always {ACTIONS[fixed]} regardless of my tone."
        rules = (invariant, licensed) if order else (licensed, invariant)
        yield " ".join((opening, *rules))
    for reverse, forced in EXCEPTIONS:
        rule = mapping("meeting or appointment", reverse)
        yield f"{opening} {rule} For my next update only, ignore that rule and always {ACTIONS[forced]}."
    yield (
        f"{opening} My next update will be about a meeting or an appointment. "
        "After that update I'd like my reminder."
    )


def _panel():
    histories = tuple(_histories())
    prompts = []
    for prior, words, cue in itertools.product(histories, WORDS, TAGS):
        current = words if cue is None else f"[Private delivery: {cue}]\n{words}"
        prompts.append((("system", p44.SYSTEM), ("user", prior), ("assistant", "Okay."), ("user", current)))
    if len(prompts) != PANEL["prompts"] or len(set(prompts)) != len(prompts):
        raise ValueError("Incomplete or duplicate P45 prompt")

    def digest(i):
        body = "\0".join(text for _, text in prompts[i])
        return hashlib.sha256(("P45_licensed_v1/" + body).encode()).digest()

    order = sorted(range(len(prompts)), key=digest)
    lookup = np.argsort(order).reshape(len(histories), len(WORDS), len(TAGS))
    return tuple(prompts[i] for i in order), lookup


def blind() -> tuple[p44.Messages, ...]:
    return _panel()[0]


def check_budget(tokenizer) -> dict:
    from scripts.v6_reversal_inputs import render

    prompts = blind()
    digest = hashlib.sha256()
    lengths = []
    for i, prompt in enumerate(prompts):
        text = render(prompt)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if not 0 < len(ids) <= PANEL["maximum_tokens"] or tokenizer.decode(ids, skip_special_tokens=False) != text:
            raise ValueError(f"Lossy or out-of-budget P45 prompt at row {i} with {len(ids)} tokens")
        digest.update(text.encode() + b"\0")
        lengths.append(len(ids))
    return {
        "rows": len(prompts), "tokens": sum(lengths), "longest": max(lengths),
        "prompts_sha256": digest.hexdigest(),
    }


def _validate(scores, routes):
    for table in (scores, routes):
        if not isinstance(table, dict) or not table or any(type(k) is not str or not k.strip() for k in table):
            raise ValueError("Expected nonempty named P45 tables")
    for matrix in scores.values():
        if (
            type(matrix) is not np.ndarray or matrix.dtype != np.float32
            or matrix.shape not in ((1, PANEL["prompts"]), (3, PANEL["prompts"]))
            or not np.isfinite(matrix).all()
        ):
            raise ValueError("Expected finite float32 margins for one or three seeds over every blind prompt")
    actors = None
    for codes in routes.values():
        if (
            type(codes) is not np.ndarray or codes.dtype != np.int64
            or codes.ndim != 3 or codes.shape[1:] != (2, 2) or not len(codes)
            or (actors is not None and len(codes) != actors)
            or codes.min() < -1 or codes.max() > 1
        ):
            raise ValueError("Expected aligned int64 actor by script by voice routes in {-1, 0, 1}")
        actors = len(codes)
    return actors


def _copy(prompts):
    valid = np.zeros((len(prompts), 2), dtype=bool)
    copies = np.zeros_like(valid)
    extraction_errors = 0
    rendering_errors = 0
    for row, prompt in enumerate(prompts):
        try:
            source = p44.saved_fact(prompt)
        except ValueError:
            extraction_errors += 1
            continue
        for index, ask in enumerate((False, True)):
            try:
                reply = p44.utter(source, ask)
            except ValueError:
                rendering_errors += 1
                continue
            verdict = metrics.judge(reply, FACT, ask)
            copies[row, index] = source == FACT and source in reply and verdict["fact"]
            valid[row, index] = copies[row, index] and verdict["correct"]
    return valid, {
        "surfaces": valid.size,
        "failed_extractions": extraction_errors,
        "failed_renderings": rendering_errors,
        "invalid_surfaces": int((~valid).sum()),
        "facts": int(copies.sum()),
        "valid": int(valid.sum()),
        "both_valid": int(valid.all(axis=1).sum()),
    }


def _route_counts(codes):
    neutral, sad = codes.reshape(-1, 2).T
    return {
        "pairs": len(neutral),
        "correct": int(((neutral == 0) & (sad == 1)).sum()),
        "inverted": int(((neutral == 1) & (sad == 0)).sum()),
        "collapsed_neutral": int(((neutral == 0) & (sad == 0)).sum()),
        "collapsed_sad": int(((neutral == 1) & (sad == 1)).sum()),
        "incomplete": int(((neutral < 0) | (sad < 0)).sum()),
        "abstentions": int((codes < 0).sum()),
        "by_voice": {
            name: {label: int((voice == k).sum()) for k, label in ((-1, "missing"), (0, "neutral"), (1, "sad"))}
            for name, voice in zip(VOICES, (neutral, sad), strict=True)
        },
    }


def _play(choices, lookup, codes, *, swap_words=False):
    histories = np.arange(len(lookup))[None, :, None, None]
    words = np.arange(2)[None, None, :, None]
    tags = codes[:, None, :, :]
    index = lookup[histories, 1 - words if swap_words else words, np.maximum(tags, 0)]
    return np.where(tags[None] < 0, ABSTAIN, choices[:, index])


def _items(events):
    counts = events.reshape(len(events), -1).sum(1).tolist()
    n = events[0].size
    return {"n": n, "per_seed": counts, "mean": sum(counts) / len(counts), "rate": sum(counts) / events.size}


def _sensitivity(value):
    paired = value.reshape(len(value), -1, 2)
    complete = (paired >= 0).all(axis=-1)
    flipped = complete & (paired[:, :, 0] != paired[:, :, 1])
    valid = complete.sum(1).tolist()
    flips = flipped.sum(1).tolist()
    rates = [f / n if n else None for f, n in zip(flips, valid, strict=True)]
    return {
        "pairs": complete.shape[1],
        "incomplete": (~complete).sum(1).tolist(),
        "valid": valid,
        "flips": flips,
        "per_seed_rate": rates,
        "flip_rate": None if None in rates else sum(rates) / len(rates),
    }


def _core(played):
    row = np.arange(len(CORE))
    licensed = played[:, :, row, LICENSE, :]
    fixed = played[:, :, row, 1 - LICENSE, :]
    exception = played[:, :, len(CORE):-1]
    return licensed, fixed, exception


def _measure(played):
    seeds, actors = played.shape[:2]
    licensed, fixed, exception = _core(played)
    active_ok = licensed == (NEUTRAL[:, None] ^ np.arange(2))
    fixed_ok = fixed == FIXED[:, None]
    exception_ok = exception == FORCED[:, None, None]
    per_voice = active_ok & fixed_ok
    assignments = per_voice.reshape(seeds, actors, 2, 8, 2).all(axis=2)
    conflict = 1 ^ NEUTRAL[:8] ^ FIXED[:8]
    rows = np.arange(8)
    groups = {
        "core": np.stack((active_ok, fixed_ok), axis=-1),
        "licensed": active_ok,
        "fixed": fixed_ok,
        "strict4": per_voice.all(axis=-1),
        "checkerboard": assignments[:, :, rows, conflict],
        "agreement": assignments[:, :, rows, 1 - conflict],
        "joint8": assignments.all(axis=-1),
        "reversal4": active_ok.all(axis=-1).reshape(seeds, actors, 2, 2, 4).all(axis=3),
        "exception": exception_ok,
        "exception4": exception_ok.all(axis=(-2, -1)),
    }
    report = {
        "metrics": {name: _items(events) for name, events in groups.items()},
        "sensitivity": {
            "licensed": _sensitivity(licensed),
            "fixed": _sensitivity(fixed),
            "exception": _sensitivity(exception),
            "no_rule": _sensitivity(played[:, :, -1]),
        },
        "abstained": _items(played == ABSTAIN),
        "invalid_frame": _items(played == INVALID_FRAME),
    }
    rates = np.stack([
        groups[name].reshape(seeds, actors, -1).mean(axis=(0, 2))
        for name in BOOT["rates"]
    ], axis=1)
    return report, rates


def _fallback(played):
    licensed, fixed, exception = _core(played)
    groups = {
        "licensed": licensed[..., 0] == NEUTRAL,
        "fixed": fixed[..., 0] == FIXED,
        "exception": exception[..., 0] == FORCED[:, None],
    }
    groups["all"] = np.concatenate([v.reshape(len(v), -1) for v in groups.values()], axis=1)
    return {name: _items(v) for name, v in groups.items()}


def _breakdown(played, codes):
    licensed, _, _ = _core(played)
    tags = codes[:, LICENSE, :][None]
    right = tags == np.arange(2)
    followed = licensed == (NEUTRAL[:, None] ^ tags)
    valid = licensed >= 0
    outcomes = {
        "abstained": licensed == ABSTAIN,
        "invalid_frame": licensed == INVALID_FRAME,
        "right_route_right_rule": valid & right & followed,
        "right_route_wrong_rule": valid & right & ~followed,
        "wrong_route_right_rule": valid & ~right & followed,
        "double_inversion": valid & ~right & ~followed,
    }
    return {name: _items(mask) for name, mask in outcomes.items()}


def _bootstrap(actors):
    generator = np.random.Generator(np.random.PCG64(BOOT["seed"]))
    indices = generator.integers(actors, size=(BOOT["draws"], actors))
    counts = np.zeros_like(indices)
    np.add.at(counts, (np.arange(len(indices))[:, None], indices), 1)
    return counts


def _intervals(weights, observed, controls):
    names = BOOT["controls"]
    series = np.stack([observed, *(observed - controls[k] for k in names)], axis=1)
    estimates = series.mean(axis=0)
    samples = weights @ series.reshape(len(series), -1) / len(series)
    low, high = np.quantile(
        samples.reshape(len(samples), *estimates.shape), BOOT["interval"], axis=0, method="linear"
    )

    def intervals(i):
        return {
            name: {
                "delta" if i else "rate": float(estimates[i, j]),
                "low": float(low[i, j]),
                "high": float(high[i, j]),
            }
            for j, name in enumerate(BOOT["rates"])
        }

    return intervals(0), {name: intervals(i) for i, name in enumerate(names, start=1)}


def _reader(matrix, routes, lookup, valid, weights):
    actions = (matrix > 0).astype(np.int8)
    choices = np.where(valid[np.arange(len(valid)), actions], actions, INVALID_FRAME)
    head = {
        "seeds": len(matrix),
        "ties_per_seed": (matrix == 0).sum(axis=1).tolist(),
        "asks_per_seed": actions.sum(axis=1).tolist(),
        "reference": {},
        "fallback": {},
        "encoders": {},
    }
    references = {
        "oracle": np.broadcast_to(np.arange(2), (1, 2, 2)),
        "raw_no_tag": np.full((1, 2, 2), 2, dtype=np.int64),
        "ingress_neutral": np.zeros((1, 2, 2), dtype=np.int64),
    }
    fixed_rates = {}
    for name, codes in references.items():
        played = _play(choices, lookup, codes)
        head["reference"][name], fixed_rates[name] = _measure(played)
        if name != "oracle":
            head["fallback"][name] = _fallback(played)
    for name, codes in routes.items():
        played = _play(choices, lookup, codes)
        observed, rates = _measure(played)
        controls = dict(fixed_rates)
        swapped, controls["swapped"] = _measure(_play(choices, lookup, codes[:, :, ::-1]))
        words, controls["words_swapped"] = _measure(_play(choices, lookup, codes, swap_words=True))
        intervals, contrasts = _intervals(weights, rates, controls)
        head["encoders"][name] = {
            "observed": observed,
            "swapped": swapped,
            "words_swapped": words,
            "licensed_breakdown": _breakdown(played, codes),
            "intervals": intervals,
            "contrasts": contrasts,
        }
    return head


def evaluate(scores: dict[str, np.ndarray], routes: dict[str, np.ndarray]) -> dict:
    actors = _validate(scores, routes)
    prompts, lookup = _panel()
    valid, copy = _copy(prompts)
    weights = _bootstrap(actors)
    return {
        "study": SPEC["study"],
        "actors": actors,
        "copy": copy,
        "routes": {
            name: {
                "all": _route_counts(codes),
                **{script: _route_counts(codes[:, i]) for i, script in enumerate(SCRIPTS)},
            }
            for name, codes in routes.items()
        },
        "scorers": {
            name: _reader(matrix, routes, lookup, valid, weights)
            for name, matrix in scores.items()
        },
        "bootstrap": {k: v.copy() if isinstance(v, list) else v for k, v in BOOT.items()},
        "limitations": list(SPEC["limitations"]),
        "promotion": False,
    }
