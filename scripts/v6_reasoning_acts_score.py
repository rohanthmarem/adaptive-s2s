from __future__ import annotations

import numpy as np

from scripts.v6_reasoning_acts_inputs import validate_probs
from scripts.v6_reasoning_acts_panel import panel, protocol


def winner(values):
    top = values.max(axis=-1, keepdims=True)
    tied = np.count_nonzero(values == top, axis=-1) != 1
    return np.where(tied, -1, values.argmax(axis=-1)).astype(np.int8)


def validate_blind(data, predictions):
    config = protocol()["adapter"]
    stacked = [*config["fits"], "reversed_deltas", "cyclic_audio", "opposite_gloss"]
    if set(predictions) != {*stacked, "id", "full", "light", "native_text"}:
        raise ValueError("Wrong set of blind arms")
    ids = predictions["id"]
    if ids.dtype != np.uint8 or not np.array_equal(ids, data.bank["id"]):
        raise ValueError("Prediction and recording ids differ")
    for name in ("full", "light"):
        validate_probs(predictions[name], data.valid)
    for name in (*stacked, "native_text"):
        values = predictions[name]
        shape = (data.count, 24, 4)
        if name != "native_text":
            shape = (len(config["seeds"]), *shape)
        if values.shape != shape or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError("Incomplete, invalid or nonfinite predictions")
    donor = data.donors()
    if (
        not np.array_equal(predictions["cyclic_audio"], predictions["continuous"][:, donor])
        or not np.array_equal(predictions["text"], predictions["text"][:, donor])
        or not np.array_equal(predictions["native_text"], predictions["native_text"][donor])
    ):
        raise ValueError("Failed donor or matched-text control")
    return tuple(stacked)


def _policy(rules, probs):
    possible = probs == probs.max(axis=1, keepdims=True)
    actions = np.take_along_axis(rules, probs.argmax(axis=1)[:, None, None], axis=2)
    ambiguous = ((rules != actions) & possible[:, None, :]).any(axis=2)
    return np.where(ambiguous, -1, actions[:, :, 0]).astype(np.int8)


def _measurement(bits, selection):
    mask = np.broadcast_to(selection.reshape(*selection.shape, *((1,) * (bits.ndim - 2))), bits.shape)
    numer = (bits & mask).reshape(len(bits), -1).sum(1)
    denom = mask.reshape(len(bits), -1).sum(1)
    available = denom > 0
    ratios = numer[available] / denom[available]
    return {
        "correct": int(numer.sum()), "n": int(denom.sum()),
        "mean": float(ratios.mean()) if len(ratios) else None,
    }, ratios


def _effects(values):
    spec = protocol()["evaluation"]
    means = np.stack(list(values.values()), axis=1)
    random = np.random.Generator(np.random.PCG64(spec["bootstrap_seed"]))
    size = len(means)
    sampled = np.empty((spec["draws"], means.shape[1]), np.float64)
    for start in range(0, len(sampled), 256):
        part = sampled[start:start + 256]
        ids = random.integers(size, size=(len(part), size))
        part[:] = means[ids].mean(axis=1)
    main = list(values).index("continuous")
    diff = sampled[:, main:main + 1] - sampled
    edges = np.quantile(diff, spec["interval"], axis=0, method="linear")
    return {
        name: {
            "gain": float((values["continuous"] - values[name]).mean()),
            "interval": edges[:, j].tolist(),
        }
        for j, name in enumerate(values) if j != main
    }


def _calibration(probs, acts, included, valid):
    mask = included & valid
    p, y = probs[mask].astype(np.float64), acts[mask]
    if not len(y):
        return {"n": 0, "total": int(included.sum())}
    top = winner(p)
    confusion = np.zeros((3, 4), np.int64)
    np.add.at(confusion, (y, np.where(top == -1, 3, top)), 1)
    confidence = p.max(1)
    bucket = np.minimum((confidence * 10).astype(np.int64), 9)
    wins = top == y
    ece = np.abs(np.bincount(bucket, weights=wins - confidence, minlength=10)).sum() / len(y)
    return {
        "n": len(y), "total": int(included.sum()), "correct": int(wins.sum()),
        "accuracy": float(wins.mean()), "accuracy_including_missing": float(wins.sum() / included.sum()),
        "confusion_S_Q_E_abstain": confusion.tolist(), "ece10": float(ece),
        "brier": float(np.square(p - np.eye(3)[y]).sum() / len(y)),
        "log_loss": float(-np.log(np.maximum(p[np.arange(len(y)), y], np.finfo(np.float32).tiny)).mean()),
    }


def _detail(hits, actions, selected, phrases):
    def metric(bits, subset=selected):
        return _measurement(bits, subset)[0]

    direct = hits[..., 0]
    ready = ((phrases.astype(int) - 1) % 2)[:, None] == np.arange(2)
    q = np.moveaxis(direct[:, :, 1], 3, 2)
    yes = np.take_along_axis(q, ready.argmax(1)[None, :, None, None, None], axis=2)
    no = np.take_along_axis(q, ready.argmin(1)[None, :, None, None, None], axis=2)
    strict = direct[:, :, :2].all(axis=(2, 4))
    negative = hits[:, :, :2, :, :, :, 1].all(axis=(2, 4))
    result = {
        "strict4": metric(strict), "negated_strict4": metric(negative),
        "both_polarities_strict8": metric(strict & negative),
        "strict6": metric(direct.all(axis=(2, 4))),
        "override_all_three": metric(hits[..., 2].all(axis=2)),
        "override_accuracy": metric(hits[..., 2]),
        "question_ready": metric(yes), "question_not_ready": metric(no),
        "direct_accuracy": metric(direct), "all_actions": metric(hits),
        "statement_accuracy": metric(direct[:, :, 0]),
        "question_accuracy": metric(direct[:, :, 1]),
        "exclamation_accuracy": metric(direct[:, :, 2]),
        "by_phrase": {str(p): metric(strict, selected & (phrases == p)) for p in phrases},
        "by_missing": {key: metric(strict[:, :, index]) for index, key in enumerate(("approval", "review"))},
        "by_order": {key: metric(strict[..., index]) for index, key in enumerate(("forward", "reverse"))},
        "coverage": metric(actions >= 0),
        "ties": metric(actions == -1)["correct"], "missing": metric(actions == -2)["correct"],
    }
    return result, strict


def _panel(data, selected, order, predictions, decisions, labels, acts):
    n = int(selected.sum())
    out = {"actors": int(selected.any(1).sum()), "triplets": n, "groups": n * 4, "actions": n * 72}
    if not n:
        return out
    included = np.zeros(data.count, bool)
    included[order[selected]] = True
    out["acts"] = {k: _calibration(predictions[k], acts, included, data.valid) for k in ("light", "full")}
    arms, actor_scores, strict = {}, {}, {}
    for name, chosen in decisions.items():
        answers = np.where(data.valid[:, None], chosen, -2)
        cube = answers[order].reshape(*order.shape, 2, 2, 2, 3)
        hits = (answers == labels)[order].reshape(cube.shape)
        arms[name], strict[name] = _detail(hits, cube, selected, data.phrases)
        actor_scores[name] = _measurement(strict[name], selected)[1]
    out["metrics"] = arms
    out["paired"] = _effects(actor_scores)
    out["leave_one_phrase_out_vs_hard"] = {
        str(phrase): _difference(strict["continuous"], strict["hard"], selected & (data.phrases != phrase))
        for phrase in data.phrases
    }
    return out


def _difference(main, control, selection):
    x = _measurement(main, selection)[1]
    y = _measurement(control, selection)[1]
    return float((x - y).mean()) if len(x) else None


def _gates(summary):
    effects = summary["paired"]
    primary = summary["metrics"]["continuous"]
    gates = {
        "positive_matched_bounds": all(
            effects[k]["interval"][0] > 0 for k in protocol()["evaluation"]["controls"]
        ),
        "gain_over_hard": effects["hard"]["gain"] >= 0.05,
        "leave_one_out": all(
            x is not None and x > 0 for x in summary["leave_one_phrase_out_vs_hard"].values()
        ),
        "override": primary["override_accuracy"]["mean"] >= 0.95,
        "negated": primary["negated_strict4"]["correct"] > 0,
        "exclamation": primary["strict6"]["correct"] > 0,
    }
    parsed = all(effects[k]["interval"][0] > 0 for k in ("parsed_full", "parsed_light"))
    return {
        "criteria": gates, "matched_pass": all(gates.values()), "both_parsed_bounds_positive": parsed,
        "added_value": parsed and all(gates.values()), "promotion": False, "deployment": False,
    }


def score(data, predictions, acts, native):
    arms = validate_blind(data, predictions)
    seeds = protocol()["adapter"]["seeds"]
    rows = np.take_along_axis(data.rows, np.argsort(acts[data.rows], axis=1), axis=1)
    if not (acts[rows] == np.arange(3)).all():
        raise ValueError("Incomplete or repeated held acts")
    order = rows.reshape(data.stop - data.start, len(data.phrases), 3)
    phrases = data.phrase.astype(np.int64) - 1
    grid = panel()
    truth = grid.targets[phrases[:, None], np.arange(24), acts[:, None]]
    grammar = grid.parsed[phrases]
    gold = np.take_along_axis(grammar, acts[:, None, None], axis=2).squeeze(-1)
    if not np.array_equal(truth, gold):
        raise ValueError("Oracle disagrees with target")
    decisions = {
        arm: winner(predictions[arm].mean(axis=0, dtype=np.float32))
        for arm in arms
    }
    exchange = np.empty(data.count, np.int64)
    exchange[rows] = rows[:, [1, 0, 2]]
    decisions["question_statement_exchange"] = decisions["continuous"][exchange]
    decisions["native_text"] = winner(predictions["native_text"])
    decisions["oracle_act"] = gold
    for name in ("full", "light"):
        decisions["parsed_" + name] = _policy(grammar, predictions[name])
    selections = {
        "full": np.ones(order.shape[:2], bool),
        "complete": data.valid[order[..., 0]],
        "native_complete": data.native_complete(native)[order[..., 0]],
    }
    results = {
        name: _panel(data, keep, order, predictions, decisions, truth, acts)
        for name, keep in selections.items()
    }
    for name, keep in selections.items():
        if not keep.any():
            continue
        by_seed = {}
        for arm in arms:
            by_seed[arm] = {}
            for seed, values in zip(seeds, predictions[arm], strict=True):
                good = (winner(values) == truth) & data.valid[:, None]
                direct = good[order].reshape(*order.shape, 2, 2, 2, 3)[:, :, :2, :, :, :, 0]
                by_seed[arm][str(seed)] = _measurement(direct.all(axis=(2, 4)), keep)[0]
        results[name]["strict4_by_seed"] = by_seed
    results["evidence"] = _gates(results["full"])
    return results
