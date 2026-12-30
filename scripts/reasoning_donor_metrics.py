import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import comb, lcm
from statistics import fmean

import numpy as np


EPS = 1e-6
MATCHED = ("continued384", "g8", "timing", "shuffled")
NATIVE = ("g960", *MATCHED, "text", "no_content")
ARMS = (*NATIVE, "fixed_swap")
CELLS = ("native_neutral", "native_expressive", "neutral_clock_expressive_content", "expressive_clock_neutral_content")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _counts(values):
    positive = sum(int(v > 0) for v in values)
    negative = sum(int(v < 0) for v in values)
    return {"n": len(values), "positive": positive, "zero": len(values) - positive - negative,
            "negative": negative, "nonpositive": len(values) - positive}


def _mean(values):
    if not values:
        return None
    mean = sum(values, Fraction()) / len(values)
    return {"value": float(mean), "ratio": [mean.numerator, mean.denominator]}


def _actor_effects(rows):
    groups = defaultdict(list)
    for actor, _, value in rows:
        groups[actor].append(value)
    return {k: Fraction(sum(group), len(group)) for k, group in groups.items()}


def _view(rows):
    effects = _actor_effects(rows)
    values = [value for _, _, value in rows]
    return _counts(values) | {
        "actors": len(effects), "pooled": _mean(values), "actor_macro": _mean(list(effects.values())),
    }


def uncertainty(effects):
    values = sorted(effects)
    n = len(values)
    if not n:
        return {"exact_sign_flip": None, "median_95": None}
    scale = lcm(*(v.denominator for v in values))
    weights = [int(v * scale) for v in values]
    mass = Counter({0: 1})
    for value in weights:
        step = Counter()
        for prior, count in mass.items():
            step[prior + value] += count
            step[prior - value] += count
        mass = step
    draws = 2**n
    require(sum(mass.values()) == draws, "Incomplete actor sign enumeration")
    tail = sum(count for outcome, count in mass.items() if abs(outcome) >= abs(sum(weights)))
    discarded = 0
    interval = None
    for i in range((n + 1) // 2):
        discarded += 2 * comb(n, i)
        if discarded * 20 > draws:
            break
        interval = {"low": float(values[i]), "high": float(values[-i - 1]), "coverage": (draws - discarded) / draws}
    return {"exact_sign_flip": {"draws": draws, "tail": tail, "two_sided": tail / draws}, "median_95": interval}


def describe(keys, values, keep=None, *, paired=False):
    all_rows = [(actor, scene, int(v)) for (actor, scene), v in zip(keys, values, strict=True)]
    rows = all_rows if keep is None else [row for row, use in zip(all_rows, keep, strict=True) if use]
    scenes = sorted({scene for _, scene in keys})
    within = {s: [r for r in rows if r[1] == s] for s in scenes}
    effects = _actor_effects(rows)
    omitted = [_mean([v for k, v in effects.items() if k != actor]) for actor in effects]
    by_scene = {s: _view(subset) for s, subset in within.items()}
    means = [Fraction(sum(r[2] for r in subset), len(subset)) for subset in within.values() if subset]
    histogram = Counter((v.numerator, v.denominator) for v in effects.values())
    output = _view(rows) | {
        "excluded": len(keys) - len(rows), "by_script": by_scene,
        "script_macro": _mean(means) if len(means) == len(scenes) else None,
        "actor_effects": _counts(list(effects.values())),
        "anonymous_actor_ratios": [[a, b, n] for (a, b), n in sorted(histogram.items())],
        "leave_one_actor_macro": sorted((m for m in omitted if m is not None), key=lambda m: m["value"]),
        "unavailable_actor_omissions": omitted.count(None),
        "leave_one_script": {s: _view([r for r in rows if r[1] != s]) for s in scenes},
    }
    if paired:
        output.update(uncertainty(effects.values()))
    return output


def _sign(x):
    return (x > EPS).astype(np.int8) - (x < -EPS).astype(np.int8)


def _levels(values):
    require(values.ndim == 1 and values.size and np.isfinite(values).all(), "Unavailable margins")
    counts = _counts(_sign(values))
    counts["tie"] = counts.pop("zero")
    return counts | {
        "mean": fmean(values), "minimum": float(values.min()), "maximum": float(values.max()),
    }


def _gather(scores, columns):
    return np.take_along_axis(scores, columns[..., None], axis=-1)[..., 0]


def margin(scores, target, foil, all_five):
    own = _gather(scores, target)
    if all_five:
        competitors = np.where(np.arange(5) != target[..., None], scores, -np.inf)
        return own - competitors.max(axis=-1)
    return own - _gather(scores, foil)


def ranks(scores, target):
    own = _gather(scores, target)
    difference = scores - own[:, None]
    tied = ((np.abs(difference) <= EPS) & (np.arange(5) != target[:, None])).any(axis=1)
    rank = 1 + (difference > EPS).sum(axis=1)
    return {"clips": len(scores), "target_tie": int(tied.sum()),
            "unique_target_rank": [int(((rank == k) & ~tied).sum()) for k in range(1, 6)]}


@dataclass(frozen=True)
class Design:
    keys: list
    target: np.ndarray
    pairs: np.ndarray
    directed: np.ndarray
    changed: np.ndarray
    distinct: dict


def _targets(panel, census):
    clips, choices, pairs = (panel[k] for k in ("clips", "choices", "pairs"))
    require(len(clips) == census["clips"] and len(pairs) == census["pairs"] > 0
            and set(choices) == {"cremad_" + code for code in census["scripts"]}
            and len({row["speaker"] for row in clips}) == census["actors"], "Panel census")
    require(census["options_per_script"] == 5, "Wrong reference width")
    for options in choices.values():
        require(len(options) == len(set(options)) == 5
                and all(type(x) is str and x.strip() for x in options), "Empty or ambiguous candidate")
    target = [choices[row["script_id"]].index(row["target_reply"]) for row in clips]
    require(all(r["speaker"] and r["delivery"] for r in clips)
            and len({(r["speaker"], r["script_id"], r["delivery"]) for r in clips}) == len(clips),
            "Missing actor or repeated take")
    keys, seen, neutral, expressive = [], set(), set(), set()
    for i, j in pairs:
        require(all(type(k) is int and 0 <= k < len(clips) for k in (i, j)), "Invalid row index")
        a, b = clips[i], clips[j]
        group = (a["speaker"], a["script_id"])
        require(group == (b["speaker"], b["script_id"]) and a["delivery"] == "neutral"
                and b["delivery"] != "neutral" and target[i] != target[j]
                and j not in expressive and (*group, b["delivery"]) not in seen, "Invalid pair")
        keys.append(group)
        seen.add((*group, b["delivery"]))
        neutral.add(i)
        expressive.add(j)
    require(len(neutral) == census["unique_neutral"] and len(expressive) == census["unique_expressive"]
            and neutral.isdisjoint(expressive) and neutral | expressive == set(range(len(clips)))
            and len(set(keys)) == len(neutral)
            and {s for _, s in keys} == set(choices), "Incomplete clip or pair coverage")
    return keys, np.asarray(target, dtype=np.int64)


def _directions(pairs, ordered, n):
    expected = [(i, j) for a, b in pairs for i, j in ((a, b), (b, a))]
    canonical = sorted(expected, key=lambda p: hashlib.sha256(f"P97:{p[0]}:{p[1]}".encode()).digest())
    require(ordered == canonical and len(set(ordered)) == n, "Missing or reordered swap")
    lookup = {pair: i for i, pair in enumerate(ordered)}
    return np.asarray([(lookup[a, b], lookup[b, a]) for a, b in pairs])


def _coverage(language, clips, census):
    targets = language["candidates"]
    text = language["text"]
    require(targets.dtype == np.int32 and targets.ndim == 3 and targets.shape[:2] == (len(clips), 5)
            and 2 <= targets.shape[-1] <= 64 and (targets >= 0).all() and (targets < 248320).all()
            and not np.isin(targets, (248070, 248076, 248071)).any(), "Candidate shape or vocabulary")
    used = targets != 248044
    lengths = used.sum(axis=2)
    require((lengths >= 2).all() and not (used[..., 1:] & ~used[..., :-1]).any()
            and np.array_equal(targets == 248046, np.arange(targets.shape[-1]) == lengths[..., None] - 1),
            "Invalid candidate body or stop")
    for sequence in (text, language["audio"]):
        require(sequence.dtype == np.int32 and sequence.ndim == 2 and len(sequence) == len(clips)
                and 0 < sequence.shape[1] <= 224 and (sequence[:, 0] != 248044).all()
                and (sequence >= 0).all() and (sequence < 248320).all()
                and not ((sequence[:, 1:] != 248044) & (sequence[:, :-1] == 248044)).any(),
                "Invalid language context")
    seen = {}
    for index, row in enumerate(clips):
        key = row["script_id"]
        first = seen.setdefault(key, index)
        if first == index:
            require(len(np.unique(targets[index], axis=0)) == 5, "Duplicate token sequence")
        require(np.array_equal(targets[first], targets[index]) and np.array_equal(text[first], text[index]),
                "Within-script language drift")
    options = targets[list(seen.values())].reshape(-1, targets.shape[-1])
    require(len(np.unique(text, axis=0)) == len(census["scripts"])
            and len(np.unique(options, axis=0)) == len(options), "Duplicate script or option")


def design(panel, ordered, observed, proxy, language, fixed, census):
    keys, target = _targets(panel, census)
    pairs = np.asarray(panel["pairs"])
    directed = _directions(panel["pairs"], ordered, census["directed_swaps"])
    _coverage(language, panel["clips"], census)
    mask, x, g8, continued = observed["valid"], observed["g960"], observed["g8"], proxy["continued"]
    require(mask.dtype == np.bool_ and mask.ndim == 2 and len(mask) == len(target)
            and mask.shape[1] and mask[:, 0].all() and not (mask[:, 1:] & ~mask[:, :-1]).any()
            and mask.sum() == census["active_slots"], "Invalid active slot support")
    for content, width in ((x, 964), (continued, 388), (g8, 8)):
        require(content.shape == (*mask.shape, width) and content.dtype == np.float32
                and np.isfinite(content).all() and not content[~mask].any(), "Corrupt acoustic input")
    require(np.allclose(continued[..., -4:], x[..., -4:], atol=1e-5, rtol=0)
            and np.allclose(x[..., -4], np.cumsum(x[..., -3], axis=1) * mask, atol=1e-6, rtol=0),
            "Mismatched receiver clock")
    ticks = np.rint(x[..., -3] / 0.08)
    require(np.allclose(ticks * 0.08, x[..., -3], atol=1e-6, rtol=0)
            and ticks.sum() == census["ticks"] and (ticks[mask] >= 1).all() and (ticks[mask] <= 4).all()
            and (ticks[:, :-1][mask[:, 1:]] == 4).all(), "Inconsistent tick support")
    received = np.asarray([i for i, _ in ordered])
    swapped = fixed["g960"]
    require(swapped.shape == (len(received), *x.shape[1:]) and swapped.dtype == np.float32
            and np.isfinite(swapped).all() and not swapped[~mask[received]].any()
            and fixed["valid"].dtype == np.bool_ and np.array_equal(fixed["valid"], mask[received])
            and np.array_equal(swapped[..., -4:], x[received, :, -4:])
            and all(np.array_equal(fixed[k], language[k][received]) for k in ("audio", "candidates")),
            "Changed receiver clocks, mask or language")
    changed = (swapped[..., :-4] != x[received, :, :-4]).any(axis=(1, 2))[directed]
    left, right = pairs.T

    def differs(values):
        return (values[left] != values[right]).any(axis=(1, 2))

    clock = (mask[left] != mask[right]).any(axis=1) | differs(x[..., -4:])
    distinct = {
        "g960": clock | differs(x[..., :-4]), "g8": clock | differs(g8),
        "continued384": clock | differs(continued[..., :-4]), "timing": clock,
        "shuffled": clock | differs(x[..., :-4]), "no_content": clock, "text": np.zeros(len(keys), bool),
    }
    return Design(keys, target, pairs, directed, changed, distinct)


def _scores(d, arrays):
    require(set(arrays) == set(ARMS), "Missing or unexpected arm")
    for name, matrix in arrays.items():
        rows = d.directed.size if name == "fixed_swap" else len(d.target)
        require(matrix.dtype == np.float32 and rows and matrix.shape == (rows, 5)
                and np.isfinite(matrix).all() and (matrix <= 0).all(), "Invalid reference scores")
    return {name: values.astype(np.float64) for name, values in arrays.items()}


def _levels_by_direction(values, replay):
    def summarize(a, b):
        return _levels(a) | {"sign_disagreements_on_replay": int((_sign(a) != _sign(b)).sum())}

    return {
        "toward_expressive": summarize(values[:, 0], replay[:, 0]),
        "toward_neutral": summarize(values[:, 1], replay[:, 1]),
        "worse_direction": summarize(values.min(axis=1), replay.min(axis=1)),
    }


def _cells(d, scores, all_five):
    target = d.target[d.pairs]
    native = {arm: margin(scores[arm][d.pairs], target, target[:, ::-1], all_five) for arm in NATIVE}
    donor = np.column_stack((target, target[:, ::-1]))
    other = donor[:, [1, 0, 3, 2]]
    joint = np.concatenate((scores["g960"][d.pairs], scores["fixed_swap"][d.directed]), axis=1)
    actual = margin(joint, donor, other, all_five)
    opposite = margin(joint, other, donor, all_five)
    return native, actual, opposite, actual[:, 2:] - opposite[:, :2]


def _comparison(d, a, b, support):
    def side(hits):
        return _view([(actor, scene, int(hit)) for (actor, scene), hit, ok
                      in zip(d.keys, hits, support, strict=True) if ok])

    return {
        "left": side(a),
        "right": side(b),
        "difference": describe(d.keys, a.astype(int) - b.astype(int), support, paired=True),
    }


def _criterion(d, scores, replay, all_five):
    native, actual, opposite, movement = _cells(d, scores, all_five)
    repeated = _cells(d, replay, all_five)[-1]
    eligible = d.changed.all(axis=1)
    native_hits = {arm: (matrix > EPS).all(axis=1) for arm, matrix in native.items()}
    base = native_hits["g960"]
    swaps = (actual[:, 2:] > EPS).all(axis=1)
    receiver = (opposite[:, 2:] > EPS).all(axis=1)
    joint = base & swaps & eligible
    reversed_labels = (opposite > EPS).all(axis=1) & eligible
    require(not (joint & reversed_labels).any() and not (swaps & receiver).any(), "Conflicting winners")
    return {
        "both_native": describe(d.keys, base),
        "both_swaps_follow_donor": describe(d.keys, swaps),
        "both_swaps_follow_receiver": describe(d.keys, receiver),
        "both_native_and_receiver_following": describe(d.keys, base & receiver),
        "joint": describe(d.keys, joint),
        "joint_given_native": describe(d.keys, joint, base),
        "joint_given_eligible": describe(d.keys, joint, eligible),
        "joint_given_native_and_eligible": describe(d.keys, joint, base & eligible),
        "opposite_joint": describe(d.keys, reversed_labels),
        "donor_minus_opposite": _comparison(d, joint, reversed_labels, np.ones(len(base), bool)),
        "margins": {name: _levels(actual[:, i]) for i, name in enumerate(CELLS)}
                   | {"minimum": _levels(actual.min(axis=1))},
        "donor_margin_change": _levels_by_direction(movement, repeated),
        "both_directions_gain": describe(d.keys, (movement > EPS).all(axis=1)),
        "native_controls": {
            arm: {"both": describe(d.keys, native_hits[arm]), "four_cell": None,
                  "g960_minus_control": _comparison(d, base, native_hits[arm], d.distinct["g960"] & d.distinct[arm])
                  if arm in MATCHED else None}
            for arm in NATIVE if arm != "g960"
        },
    }


def diagnostic(d, original, replay):
    scores, repeated = _scores(d, original), _scores(d, replay)
    for arm in ARMS:
        x, y = scores[arm], repeated[arm]
        require(np.max(np.abs(x - y)) <= 1e-5
                and np.array_equal(_sign(x[:, :, None] - x[:, None]), _sign(y[:, :, None] - y[:, None])),
                "Score parity failure")
    return {
        "eligibility": {
            "content_changed_on_neutral_clock": int(d.changed[:, 0].sum()),
            "content_changed_on_expressive_clock": int(d.changed[:, 1].sum()),
            "both_changed": describe(d.keys, d.changed.all(axis=1)),
            "native_distinguishable": {k: int(mask.sum()) for k, mask in d.distinct.items()},
        },
        "native_clip_rank": {arm: ranks(scores[arm], d.target) for arm in NATIVE},
        "all_five": _criterion(d, scores, repeated, True),
        "within_pair": _criterion(d, scores, repeated, False),
    }


def reconcile(report, results):
    pair = report["within_pair"]
    for arm, rank in report["native_clip_rank"].items():
        both = pair["both_native"] if arm == "g960" else pair["native_controls"][arm]["both"]
        prior = results[arm]
        require(prior["unique"]["clips"] == rank["clips"] and prior["unique"]["top_choice"] == rank["unique_target_rank"][0]
                and prior["primary"]["pairs"] == both["n"] and prior["primary"]["both"] == both["positive"],
                "Native ranking inconsistent with P111")
    fixed = results["fixed_swap"]
    donor = pair["both_swaps_follow_donor"]
    require(fixed["directed_rows"] == 2 * donor["n"] and fixed["primary"]["pairs"] == donor["n"]
            and fixed["primary"]["both"] == pair["both_swaps_follow_receiver"]["positive"]
            and fixed["primary"]["opposite"] == donor["positive"], "Swap orientation inconsistent with P111")
