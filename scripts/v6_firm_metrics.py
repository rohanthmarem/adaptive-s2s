import numpy as np

from scripts import v6_firm_rank as rank

SPEC = rank.SPEC["reply"]
EPS = rank.EPS
ORDER = SPEC["order"]
CUES = SPEC["codebook"]["test"]
DEV = rank.SPEC["design"]["development"]
LOCAL = rank.SPEC["design"]["local"]
PROBES = rank.SPEC["features"]["ablations"]


def selection(parts):
    rows = parts["clips"]
    pairs = np.asarray(parts["pairs"])
    rank.validate_pairs(pairs, len(rows))
    choices = parts["choices"]
    columns = []
    groups = []
    for i, j in pairs:
        left, right = rows[i], rows[j]
        key = left["script_id"]
        options = choices[key]
        if (
            key != right["script_id"]
            or len(options) != 2
            or options != sorted(set(options))
            or [left["delivery"], right["delivery"]] != ORDER
            or {left["target_reply"], right["target_reply"]} != set(options)
        ):
            raise ValueError("Expected aligned pairs in tentative, firm order")
        columns.append(options.index(left["target_reply"]))
        groups.append(key)
    return pairs, np.asarray(columns), np.asarray(groups)


def margin(scores, pairs, indices):
    if (
        scores.shape != (2 * len(pairs), 2)
        or not np.isfinite(scores).all()
        or (scores > EPS).any()
        or indices.shape != (len(pairs),)
        or not np.isin(indices, [0, 1]).all()
    ):
        raise ValueError("Expected both log scores and unique reference replies")
    direction = np.empty(len(scores))
    direction[pairs.ravel()] = np.repeat(1 - 2 * indices, 2)
    return direction * (scores[:, 0] - scores[:, 1])


def summarize(values, baseline, pairs, group):
    if baseline.shape != values.shape or not np.isfinite(baseline).all():
        raise ValueError("Invalid reference score")
    raw = rank.margins(values, pairs, group)
    diff = rank.margins(values - baseline, pairs, group)
    joined = raw.sum(1)
    return {
        "pairs": len(pairs),
        "scripts": len(set(group)),
        "both": int((raw > EPS).all(1).sum()),
        "reversed": int((raw < -EPS).all(1).sum()),
        "direction": int((joined > EPS).sum()),
        "individual": int((raw > EPS).sum()),
        "ties": int((np.abs(joined) <= EPS).sum()),
        "individual_ties": int((np.abs(raw) <= EPS).sum()),
        "same_preference": int(
            ((raw[:, 0] > EPS) & (raw[:, 1] < -EPS) | (raw[:, 0] < -EPS) & (raw[:, 1] > EPS)).sum()
        ),
        "true_minus_foil": float(raw.mean()),
        "text_centered_both": int((diff > EPS).all(1).sum()),
    }


def comparison(parts, scores, local):
    pairs, indices, group = selection(parts)
    if len(pairs) != (LOCAL if local else DEV):
        raise ValueError("Wrong evaluation cohort")
    if not np.array_equal(scores["text"][pairs[:, 0]], scores["text"][pairs[:, 1]]):
        raise ValueError("Text control diverged on identical prompts")
    differences = {k: margin(x, pairs, indices) for k, x in scores.items()}
    result = {
        "arms": {k: summarize(x, differences["text"], pairs, group) for k, x in differences.items()}
    }
    if local:
        result["contrasts"] = {
            name: rank.paired_test(differences[SPEC["primary"]], differences[name], pairs, group)
            for name in SPEC["comparators"]
        }
    return result


def reply_screen(measured, source, asr_ok):
    cfg = SPEC["gate"]
    key = SPEC["primary"]
    arm = measured[key]
    conditions = {
        "intelligibility": bool(asr_ok),
        "validation": source[key]["direction"] == DEV,
        "both": arm["both"] >= cfg["min_both"],
        "reversals": arm["reversed"] <= cfg["max_reversed"],
        "controls": all(
            arm["both"] - measured[k]["both"] >= cfg["min_both_gain_over_every_comparator"]
            for k in SPEC["comparators"]
        ),
    }
    return {"checks": conditions, "passed": all(conditions.values()), "promotion": False}


def probe_report(scores, parts, mask=None):
    pairs, _, groups = selection(parts)
    if scores.shape != (len(parts["clips"]), len(PROBES)) or not np.isfinite(scores).all():
        raise ValueError("Malformed probe predictions")
    if mask is not None:
        if mask.shape != (len(scores),) or mask.dtype.kind != "b":
            raise ValueError("Need one transcription decision per clip")
        keep = mask[pairs].all(1)
        if not keep.any():
            return None
        scores = scores[pairs[keep].flatten()]
        pairs = np.arange(len(scores)).reshape(-1, 2)
        groups = groups[keep]
    columns = dict(zip(PROBES, scores.T, strict=True))
    result = {"arms": {key: rank.metrics(v, pairs, groups) for key, v in columns.items()}}
    if len(pairs) == LOCAL and mask is None:
        result["contrasts"] = {
            key: rank.paired_test(columns[rank.PRIMARY], columns[key], pairs, groups)
            for key in rank.COMPARATORS
        }
    return result


def table_inputs(scores):
    if scores.ndim != 2 or scores.shape[1] != len(PROBES) or not np.isfinite(scores).all():
        raise ValueError("Missing or non-finite tone scores")
    pre = {}
    for cue in CUES:
        if cue == "requested":
            continue
        if cue == "constant_half":
            pre[cue] = np.full((len(scores), 2), 0.5)
            continue
        values = rank.posterior(scores[:, PROBES.index(cue)])
        pre[cue + "_soft"] = values
        pre[cue + "_hard"] = np.eye(2)[values.argmax(1)]
    return pre
