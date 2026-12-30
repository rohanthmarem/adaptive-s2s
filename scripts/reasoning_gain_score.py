import re
from collections import Counter, defaultdict
from functools import partial

import numpy as np

from inkling_duplex.reasoning_gain import ARMS
from scripts.reasoning_gain_data import CAPS, DELIVERY, PANELS, STOP
from scripts.reasoning_gain_store import check, digest


EPS = 1e-6
SEED = 291960
DRAWS = 10000
METRICS = (
    "both", "teacher_both", "teacher_total_both", "joint", "suffix_both",
    "suffix_covered", "assignment", "teacher_assignment", "equal_text", "equal_tokens",
)


def check_replay(prior, current, before, after):
    check(len(prior) == len(current) > 0, "Missing replay sequence")
    for old, new in zip(prior, current, strict=True):
        check(
            old["ids"] == new["ids"] and old["reason"] == new["reason"], "Changed generated token stream",
        )
    x, y = np.asarray(before), np.asarray(after)
    check(x.size and x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), "Replay shape")
    error = float(np.max(np.abs(x - y)))
    check(error <= EPS, "Teacher replay drift")
    return error


def valid_answer(output, cap, decode):
    from scripts.v6_tone_metrics import _text

    ids = output["ids"]
    reason = output["reason"]
    numeric = isinstance(ids, list) and len(ids) > 0 and all(type(i) is int and 0 <= i < 248320 for i in ids)
    stop = bool(numeric and ids[-1] in (STOP, 248044))
    tokens = (ids[:-1] if stop else ids) if numeric else []
    capped = reason == "length" or (numeric and len(ids) >= cap and not stop)
    malformed = (
        not numeric or len(ids) > cap or reason not in ("length", "stop")
        or (reason == "stop") != stop or reason == "length" and len(ids) != cap
        or any(i >= 248044 for i in tokens)
    )
    text = "" if malformed else _text(tokens, decode)
    malformed = malformed or "\ufffd" in text
    lexical = any(c.isalnum() for c in text)
    triples = max(len(tokens) - 2, 0)
    return {
        "valid": bool(stop and not malformed and not capped and lexical),
        "capped": bool(capped), "malformed": bool(malformed), "empty": not text,
        "nonlexical": bool(text and not lexical), "stopped": stop,
        "triples": triples, "repeats": triples - len(set(zip(tokens, tokens[1:], tokens[2:]))),
        "length": len(tokens), "text": text, "tokens": tokens,
    }


def _lexical_scores(rows, options, decode, suffix):
    from scripts.v6_tone_metrics import _text
    from scripts.v6_translate_metrics import chrf

    def text(values):
        return _text(values[8:32] if suffix else values, decode)

    reference = [text(seq[:-1]) for seq in options]
    candidate = [text(r["tokens"]) if r["valid"] else "" for r in rows]
    covered = all(any(c.isalnum() for c in value) for value in candidate + reference)
    scores = np.array([[100 * chrf(value, ref) for ref in reference] for value in candidate])
    return scores, covered


def _difference(values):
    return np.diag(values) - np.diag(values[:, ::-1])


def compare_pair(replies, teacher, choices, truth, decode, cap):
    logp = np.asarray(teacher, np.float64)
    check(
        len(replies) == 2 and logp.shape == (2, len(choices)) and np.isfinite(logp).all()
        and (logp <= 0).all() and len(set(truth)) == len(truth) == 2
        and all(0 <= i < len(choices) for i in truth) and all(
            len(a) > 1 and a[-1] == STOP and max(a[:-1]) < 248044 for a in choices
        ), "Pair reference or teacher dimensions",
    )
    options = [choices[i] for i in truth]
    rows = [valid_answer(r, cap, decode) for r in replies]
    overlap, cover = _lexical_scores(rows, options, decode, False)
    tail, suffix_cover = _lexical_scores(rows, options, decode, True)
    scores = logp[:, truth]
    mean = _difference(scores)
    total = _difference(scores * np.array([len(opt) for opt in options]))
    margin = _difference(overlap)
    own = [r["valid"] and d > EPS for r, d in zip(rows, margin, strict=True)]
    both = bool(cover and all(own))
    likelihood = bool((mean > EPS).all())
    return {
        "both": both, "teacher_both": likelihood, "teacher_total_both": bool((total > EPS).all()),
        "joint": bool(both and likelihood), "suffix_both": bool(suffix_cover and (_difference(tail) > EPS).all()),
        "suffix_covered": suffix_cover, "assignment": bool(cover and margin.sum() > EPS),
        "teacher_assignment": bool(mean.sum() > EPS),
        "own": int(sum(own)), "teacher_own": int((mean > EPS).sum()),
        "equal_text": rows[0]["text"] == rows[1]["text"],
        "equal_tokens": replies[0]["ids"] == replies[1]["ids"],
        "margin": float(margin.mean()), "teacher_margin": float(mean.mean()),
        "correct_overlap": float(np.diag(overlap).mean()), "correct_logp": float(np.diag(scores).mean()),
        "counts": {
            k: sum(int(r[k]) for r in rows) for k in (
                "valid", "stopped", "capped", "empty", "nonlexical", "malformed", "triples", "repeats", "length"
            )
        },
    }


def summarize(rows):
    n = len(rows)
    if not n:
        return {"pairs": 0, "both": None}
    count = {k: sum(r["counts"][k] for r in rows) for k in rows[0]["counts"]}
    count["invalid"] = 2 * n - count["valid"]
    return {
        "pairs": n, "turns": 2 * n, "both_hits": sum(r["both"] for r in rows), "counts": count,
        "trigram_repetition": count["repeats"] / max(1, count["triples"]),
        **{k: sum(r[k] for r in rows) / n for k in METRICS},
        **{k: sum(r[k] for r in rows) / (2 * n) for k in ("own", "teacher_own")},
        **{k: sum(r[k] for r in rows) / n for k in ("teacher_margin", "margin", "correct_overlap", "correct_logp")},
    }


def _weights(groups, draws):
    rng = np.random.default_rng(SEED)
    selected = rng.integers(groups, size=(draws, groups))
    weights = np.zeros((draws, groups), dtype=np.int16)
    np.add.at(weights, (np.arange(draws)[:, None], selected), 1)
    return weights


def clustered(delta, index, groups, draws=DRAWS, *, weights=None):
    values = np.asarray(delta, np.float64)
    units = np.asarray(index)
    check(
        groups > 0 and 0 < values.size and units.shape == values.shape == (len(delta),)
        and units.dtype.kind in "iu" and np.isfinite(values).all() and units.min() >= 0 and units.max() < groups,
        "Inconsistent cluster support",
    )
    if weights is None:
        weights = _weights(groups, draws)
    freq = np.bincount(units, minlength=groups)
    total = np.bincount(units, weights=values, minlength=groups)
    n = weights @ freq
    samples = (weights @ total)[n > 0] / n[n > 0]
    return {
        "delta": float(values.mean()), "wins": int((values > 0).sum()), "losses": int((values < 0).sum()),
        "ties": int((values == 0).sum()), "clusters": groups, "active": int((freq > 0).sum()),
        "used": len(samples), "draws": draws,
        "ci": np.quantile(samples, [0.025, 0.975], method="linear").tolist() if len(samples) else [None, None],
    }


def fact_retention(text, fact):
    def words(value):
        return re.findall(r"[^\W_]+", value.casefold())

    target = words(fact)
    output = words(text)
    found = any(output[i:i + len(target)] == target for i in range(len(output) - len(target) + 1))
    expected = re.findall(r"\d+", fact)
    check(len(expected) == 1, "Ambiguous saved number")
    numbers = re.findall(r"\d+", text)
    return {"fact": found, "number": numbers == expected, "ok": found and numbers == expected}


def fact_report(blocks, decode):
    check([row["index"] for row in blocks] == list(range(12)), "Incomplete fact order")
    metrics = {a: Counter() for a in ("hard", "gain")}
    shifts = Counter({"lost": 0, "recovered": 0, "lost_number": 0, "lost_phrase": 0})
    for block in blocks:
        for take in (0, 1):
            verdicts = []
            for arm in metrics:
                answer = valid_answer(block["replies"][arm][take], 40, decode)
                result = fact_retention(answer["text"] if answer["valid"] else "", block["fact"])
                verdicts.append(result)
                metrics[arm].update({k: int(v) for k, v in result.items()})
                metrics[arm]["invalid"] += int(not answer["valid"])
            hard, gain = verdicts
            shifts["lost"] += int(hard["ok"] and not gain["ok"])
            shifts["lost_number"] += int(hard["number"] and not gain["number"])
            shifts["lost_phrase"] += int(hard["fact"] and not gain["fact"])
            shifts["recovered"] += int(gain["ok"] and not hard["ok"])
    return {"n": 24, "arms": {a: dict(m) for a, m in metrics.items()}, **shifts}


def timings(values):
    a = np.asarray(values, np.float64)
    check(a.size and a.min() >= 0 and np.isfinite(a).all(), "Invalid timing")
    return {
        "n": len(a), "total_s": float(a.sum()), "p50_ms": float(np.median(a) * 1000),
        "p95_ms": float(np.quantile(a, 0.95) * 1000), "max_ms": float(a.max() * 1000),
    }


def _timing(free):
    report = {}
    for arm in ARMS:
        rows = [r for block in free for r in block["rows"][arm]]
        report[arm] = {
            k: timings([r[k] for r in rows]) for k in ("first_s", "elapsed_s", "active_s", "setup_s")
        }
        report[arm]["tokens_per_s"] = sum(len(r["ids"]) for r in rows) / report[arm]["elapsed_s"]["total_s"]
    report["prepare_gain"] = timings([v for item in free for v in item["prepare_s"]])
    return report


def _summary(rows):
    return {arm: summarize([r["verdict"][arm] for r in rows]) for arm in ARMS}


def _dataset(name, rows):
    primary = name == "aeq"
    n = 107 if primary else 71
    check(len(rows) == n, "Lost registered pairs")
    field, groups = ("script", 109) if primary else ("actor", 18)
    weights = _weights(groups, DRAWS)
    units = [r[field] for r in rows]
    comparisons = {}
    for control in ARMS:
        if control == "gain":
            continue
        paired = {}
        for key in ("both", "teacher_both", "joint", "suffix_both"):
            changes = [int(r["verdict"]["gain"][key]) - int(r["verdict"][control][key]) for r in rows]
            paired[key] = clustered(changes, units, groups, weights=weights)
        paired["changed_turns"] = sum(
            x["ids"] != y["ids"] for row in rows for x, y in zip(
                row["free"]["rows"]["gain"], row["free"]["rows"][control], strict=True
            )
        )
        comparisons[control] = paired
    contrasts = sorted({r["contrast"] for r in rows})
    if primary:
        expected = dict(zip(
            (f"{DELIVERY[i]}_{DELIVERY[j]}" for i, j in ((0, 1), (0, 2), (1, 2))),
            (49, 27, 31), strict=True,
        ))
        check(dict(Counter(r["contrast"] for r in rows)) == expected, "AEQ stratum support")
    strata = {
        "same_hard": [r for r in rows if r["same"]],
        "different_hard": [r for r in rows if not r["same"]],
    }
    strata.update({k: [r for r in rows if r["contrast"] == k] for k in contrasts})
    if primary:
        for i in range(4):
            strata[f"voice_{i}"] = [r for r in rows if r["actor"] == i]
            strata[f"without_voice_{i}"] = [r for r in rows if r["actor"] != i]
    else:
        for i in range(3):
            strata[f"script_{i}"] = [r for r in rows if r["script"] == i]
    return {
        "arms": _summary(rows), "paired_gain_minus_control": comparisons, "cluster": field,
        "strata": {k: _summary(v) for k, v in strata.items()},
        "timing": _timing([r["free"] for r in rows]),
    }


def _decision(primary, facts):
    arms = primary["arms"]
    gain, hard = arms["gain"], arms["hard"]
    lower = primary["paired_gain_minus_control"]["hard"]["both"]["ci"][0]
    criteria = {
        "positive_primary_lower": lower is not None and lower > 0,
        **{f"above_{name}": gain["both"] > arms[name]["both"] for name in ARMS if name not in ("hard", "gain")},
        "cap": gain["counts"]["capped"] <= hard["counts"]["capped"],
        "invalid": gain["counts"]["invalid"] <= hard["counts"]["invalid"],
        "repetition": gain["trigram_repetition"] <= hard["trigram_repetition"],
        "saved_fact": facts["lost"] == facts["lost_number"] == facts["lost_phrase"] == 0,
    }
    return {"criteria": criteria, "passed": all(criteria.values()), "promotion": False}


def score(panel, free, references, teachers, assignment, facts, guard):
    from scripts import v6_reply_data as assets

    render, _, _ = assets.tokenizer()
    decode = partial(render.args[0].decode, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    observations = defaultdict(list)
    repeated = {}
    for query, generated, ref, scored, key in zip(
        panel["queries"], free, references, teachers, assignment, strict=True
    ):
        guard()
        name = key["panel"]
        check(
            name in PANELS and query["cap"] == CAPS[name]
            and query["id"] == generated["id"] == ref["id"] == scored["id"] == key["id"]
            and set(generated["rows"]) == set(scored["rows"]) == set(ARMS), "Mismatched score records",
        )
        decisions = {}
        for arm in ARMS:
            rows, likelihood = generated["rows"][arm], scored["rows"][arm]
            check(
                likelihood.shape == (2, len(ref["options"]), 2)
                and np.isfinite(likelihood).all() and likelihood.max() <= 0, "Invalid crossed teacher scores",
            )
            decisions[arm] = compare_pair(
                rows, likelihood[:, :, 0], ref["options"], key["truth"], decode, query["cap"],
            )
            for j, answer in enumerate(rows):
                condition = [query["prompt"], arm, generated["codes"][j], query["cap"]]
                if arm not in ("hard", "swap"):
                    condition.append(query["x"][j])
                if arm == "swap":
                    condition.append(query["x"][1 - j])
                value = digest([answer["ids"], answer["reason"], likelihood[j]])
                check(repeated.setdefault(digest(condition), value) == value, "Repeated condition drift")
        observations[name].append({
            **key, "free": generated, "verdict": decisions, "same": generated["codes"][0] == generated["codes"][1],
        })
    output = {name: _dataset(name, observations[name]) for name in PANELS}
    output["facts"] = fact_report(facts, decode)
    output["screen"] = _decision(output["aeq"], output["facts"])
    return output
