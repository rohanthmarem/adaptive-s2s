import numpy as np

from inkling_duplex.tone_router import AFFECT_LABELS, TONE_LABELS, route_tone


SCRIPTS = 109
DELIVERY = ("neutral", "amused", "anger")
TARGETS = ("neutral", "happy", "angry")
RAW = [AFFECT_LABELS.index(name) for name in TARGETS]
ROUTED = [TONE_LABELS.index(name) for name in TARGETS]
FIRST, SECOND = np.triu_indices(3, 1)
PAIRS = tuple(f"{DELIVERY[i]}_{DELIVERY[j]}" for i, j in zip(FIRST, SECOND, strict=True))
SAME_COUNTS = (49, 27, 31)
FOCUS = "gated"
MARGIN = 1e-6
DRAWS = 10000
SEED = 291960


def _array(x, dtype, shape):
    if (
        not isinstance(x, np.ndarray)
        or np.ma.isMaskedArray(x)
        or x.dtype != np.dtype(dtype)
        or x.shape != shape
        or not np.isfinite(x).all()
    ):
        raise ValueError(f"Expected finite unmasked {dtype.__name__} array of shape {shape}")


def _validate(logits, scores, overlap, speakers):
    _array(speakers, np.int64, (SCRIPTS, 3))
    same = speakers[:, FIRST] == speakers[:, SECOND]
    if len(set(speakers.flat)) != 4 or tuple(same.sum(axis=0)) != SAME_COUNTS:
        raise ValueError("Expected four voices and the registered same-speaker pair counts")
    if (
        not isinstance(logits, dict)
        or FOCUS not in logits
        or any(type(k) is not str or not k.strip() for k in logits)
    ):
        raise ValueError("Expected named acoustic arms including gated")
    for x in logits.values():
        _array(x, np.float32, (SCRIPTS, 3, 8))
    if scores is None and overlap is None:
        return same
    for panel in (scores, overlap):
        if (
            not isinstance(panel, dict)
            or panel.keys() != logits.keys()
            or any(type(k) is not str for k in panel)
        ):
            raise ValueError("Both reply panels must cover the same acoustic arms")
        for x in panel.values():
            _array(x, np.float64, (SCRIPTS, 3, 3))
    if any((x > 0).any() for x in scores.values()) or any(
        (x < 0).any() or (x > 100).any() for x in overlap.values()
    ):
        raise ValueError("Expected nonpositive mean log probabilities and chrF in [0, 100]")
    return same


def _confusion(predictions, width):
    return [np.bincount(row, minlength=width).tolist() for row in predictions.T]


def _rank(name, matrix, clips, pairs):
    own = matrix.diagonal(axis1=1, axis2=2)
    differences = own[:, :, None] - matrix
    off = differences[:, ~np.eye(3, dtype=bool)].reshape(SCRIPTS, 3, 2)
    clips[name + "_top1"] = (off > MARGIN).all(-1)
    left = differences[:, FIRST, SECOND]
    right = differences[:, SECOND, FIRST]
    each = np.stack((left > MARGIN, right > MARGIN), axis=-1)
    pairs[name + "_each"] = each
    pairs[name + "_both"] = each.all(-1)
    pairs[name + "_sum"] = left / 2 + right / 2 > MARGIN / 2


def _grade(logits, scores, overlap):
    individual, paired, confusion = {}, {}, {}
    for model, x in logits.items():
        raw = x.argmax(axis=-1)
        routed = route_tone(x.reshape(-1, 8)).codes.reshape(SCRIPTS, 3)
        confusion[model] = {
            "raw": _confusion(raw, len(AFFECT_LABELS)),
            "routed": _confusion(routed, len(TONE_LABELS)),
        }
        clips = {"raw": raw == RAW, "routed": routed == ROUTED}
        pairs = {}
        for metric, correct in clips.items():
            members = np.stack((correct[:, FIRST], correct[:, SECOND]), axis=-1)
            pairs[metric + "_each"] = members
            pairs[metric + "_both"] = members.all(-1)
        _rank("relative", x[..., RAW].astype(np.float64), clips, pairs)
        if scores is not None:
            _rank("likelihood", scores[model], clips, pairs)
            _rank("overlap", overlap[model], clips, pairs)
        individual[model], paired[model] = clips, pairs
    return individual, paired, confusion


def _draws():
    rng = np.random.default_rng(SEED)
    weights = np.zeros((DRAWS, SCRIPTS), dtype=np.int16)
    selected = rng.integers(SCRIPTS, size=weights.shape)
    np.add.at(weights, (np.arange(DRAWS)[:, None], selected), 1)
    return weights


def _interval(numerators, denominators):
    if not len(denominators):
        return {"low": None, "high": None}
    low, high = np.quantile(numerators / denominators, [0.025, 0.975], method="linear")
    return {"low": float(low), "high": float(high)}


def _summarize(panel, mask, unit, weights=None):
    arms = {name: {} for name in panel}
    contrasts = {name: {} for name in panel if name != FOCUS}
    n = int(mask.sum())
    result = {
        unit: n,
        "scripts": int(mask.any(axis=1).sum()),
        "arms": arms,
        "paired": contrasts,
    }
    if weights is not None:
        per_draw = weights @ mask.sum(axis=1, dtype=np.int16)
        usable = per_draw > 0
        result["usable_draws"] = int(usable.sum())
    for metric, reference in panel[FOCUS].items():
        members = reference.ndim == 3
        include = mask[..., None] if members else mask
        width = 2 if members else 1
        total = n * width
        hits = {name: rows[metric] & include for name, rows in panel.items()}
        successes = {name: int(x.sum()) for name, x in hits.items()}
        if weights is not None:
            totals = np.column_stack(
                [x.reshape(SCRIPTS, -1).sum(axis=1, dtype=np.int16) for x in hits.values()]
            )
            draws = dict(zip(panel, (weights @ totals)[usable].T, strict=True))
            denominators = per_draw[usable] * width
        for name, count in successes.items():
            rate = count / total if total else None
            if weights is None:
                arms[name][metric] = rate
            else:
                arms[name][metric] = {
                    "rate": rate,
                    "successes": count,
                    "total": total,
                    **_interval(draws[name], denominators),
                }
            if name == FOCUS:
                continue
            gain = successes[FOCUS] - count
            delta = gain / total if total else None
            if weights is None:
                contrasts[name][metric] = delta
            else:
                both = int((hits[FOCUS] & hits[name]).sum())
                contrasts[name][metric] = {
                    "delta": delta,
                    "total": total,
                    "gated_only": successes[FOCUS] - both,
                    "control_only": count - both,
                    "both_correct": both,
                    "neither_correct": total - successes[FOCUS] - count + both,
                    **_interval(draws[FOCUS] - draws[name], denominators),
                }
    return result


def _population(panel, mask, unit, labels, weights):
    result = _summarize(panel, mask, unit, weights)
    key = "by_delivery" if unit == "clips" else "by_pair"
    result[key] = {
        label: _summarize(panel, mask & (np.arange(3) == i), unit)
        for i, label in enumerate(labels)
    }
    return result


def _omissions(speakers, individual, paired, populations):
    folds = []
    for voice in dict.fromkeys(speakers.flat):
        keep = speakers != voice
        remains = keep[:, FIRST] & keep[:, SECOND]
        folds.append(
            {
                "individual": _summarize(individual, keep, "clips"),
                "populations": {
                    name: _summarize(paired, remains & mask, "pairs")
                    for name, mask in populations.items()
                },
            }
        )
    return folds


def evaluate(logits, scores, overlap, speakers, rates=None):
    same = _validate(logits, scores, overlap, speakers)
    if rates is not None:
        _array(rates, np.int64, (SCRIPTS, 3))
        if not ((rates == 16000) | (rates == 44100)).all():
            raise ValueError("Expected original rates of 16000 or 44100 Hz")
    individual, paired, confusion = _grade(logits, scores, overlap)
    populations = {"same": same, "cross": ~same, "all": np.ones_like(same)}
    weights = _draws()
    clips = _population(individual, np.ones_like(same), "clips", DELIVERY, weights)
    clips["confusion"] = confusion
    tables = {
        name: _population(paired, mask, "pairs", PAIRS, weights)
        for name, mask in populations.items()
    }
    if rates is not None:
        matched = same & (rates[:, FIRST] == rates[:, SECOND])
        tables["same_speaker_same_rate"] = _population(paired, matched, "pairs", PAIRS, weights)
    return {
        "design": {
            "scripts": SCRIPTS,
            "voices": 4,
            "focus": FOCUS,
            "primary_population": "same",
            "delivery": list(DELIVERY),
            "acoustic_targets": list(TARGETS),
            "happy_is_proxy_for_amused": True,
            "raw_columns": list(AFFECT_LABELS),
            "routed_columns": list(TONE_LABELS),
            "replies": scores is not None,
            "margin": MARGIN,
            "bootstrap": {
                "unit": "script",
                "size": SCRIPTS,
                "draws": DRAWS,
                "seed": SEED,
                "quantiles": [0.025, 0.975],
                "method": "linear",
                "pointwise": True,
                "shared": True,
                "conditional_on_observed_voices": True,
                "zero_denominator": "omit_undefined_draw_without_retry",
            },
            "listener_ratings": False,
            "selection": False,
            "promote": False,
        },
        "individual": clips,
        "populations": tables,
        "leave_one_speaker_out": _omissions(speakers, individual, paired, populations),
    }
