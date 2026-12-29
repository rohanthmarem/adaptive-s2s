from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from scripts import v6_quartet_contrasts as quartet
from scripts import v6_tone_metrics as prior
from scripts.v6_translate_metrics import chrf, grams


LABELS = ("neutral", "happy", "sad", "angry")
ARMS = ("context", "shuffled", "shared", "final_only", "readout", "zero")
CONTROLS = ARMS[1:]
QUERIES = 73
COMPONENTS = 59
CAP = 192
STOPS = (248046, 248044)
RESERVED = 248044
SKIP = 8
WIDTH = 24
SEED = 291780
DRAWS = 10000
PAIRS = len(quartet.FIRST)
DENOMINATOR = QUERIES * PAIRS
PAIR_SCALE = 1 << (PAIRS - 1).bit_length()


def _arms(panel):
    if (
        not isinstance(panel, dict) or set(panel) != set(ARMS)
        or any(type(k) is not str for k in panel)
    ):
        raise ValueError("Expected the six fixed attention evaluation arms")


def _validate(token_logp, generated, targets, components, stops, decode, labels, failed):
    if (
        not callable(decode)
        or not isinstance(stops, (list, tuple)) or tuple(stops) != STOPS
        or any(type(s) is not int for s in stops)
        or not isinstance(labels, (list, tuple)) or tuple(labels) != LABELS
    ):
        raise ValueError("Expected the canonical P36 labels, tokenizer and ordered stops")
    prior._array(components, np.int64, (QUERIES,))
    if (components < 0).any() or np.unique(components).size != COMPONENTS:
        raise ValueError("Expected the 59 P36 development components")
    prior._array(targets, np.int64, (QUERIES, 4, CAP))
    if failed is None:
        failed = {arm: np.zeros((QUERIES, 4), bool) for arm in ARMS}
    for panel in (token_logp, generated, failed):
        _arms(panel)
    for arm in ARMS:
        x = token_logp[arm]
        prior._array(x, np.float32, (QUERIES, 4, 4, CAP))
        prior._array(generated[arm], np.int64, targets.shape)
        prior._array(failed[arm], np.bool_, (QUERIES, 4))
        if (
            not np.isfinite(x).all() or x.max() > 1e-5
            or ((targets[:, None] == -1) & (x != 0)).any()
        ):
            raise ValueError("Expected finite token log probabilities with exact zero padding")
    if any((panel["zero"] != panel["zero"][:, :1]).any() for panel in (generated, token_logp)):
        raise ValueError("Bypass predictions must agree across codes")
    return failed


def _extent(ids):
    if ids.min() < -1 or ids.max() >= prior.VOCAB:
        raise ValueError("Out-of-vocabulary ID")
    ended = (ids == STOPS[0]) | (ids == STOPS[1])
    incomplete = (ids[..., -1] == -1) & ~ended.any(-1)
    if not incomplete.any():
        return prior._lengths(ids, STOPS)
    lengths = (ids >= 0).sum(-1)
    if not np.array_equal(ids >= 0, np.arange(CAP) < lengths[..., None]):
        raise ValueError("Expected right padding")
    stopped = np.zeros_like(incomplete)
    complete = ~incomplete
    if complete.any():
        lengths[complete], stopped[complete] = prior._lengths(ids[complete], STOPS)
    return lengths, stopped


def _decoder(decode):
    @lru_cache(maxsize=1024)
    def text(tokens):
        try:
            return prior._text(list(tokens), decode)
        except (ValueError, TypeError, LookupError, OverflowError, RuntimeError):
            return ""

    return lambda tokens: text(tuple(tokens))


@dataclass(frozen=True, repr=False)
class _Paths:
    lengths: np.ndarray
    stopped: np.ndarray
    lexical: np.ndarray
    eligible: np.ndarray
    full: list
    windows: list
    diagnostics: dict


def _paths(ids, decode, failed):
    lengths, stopped = _extent(ids)
    incomplete = ~stopped & (lengths < CAP)
    lengths = np.where(failed | incomplete, 0, lengths)
    stopped = stopped & ~failed
    special = ((ids >= RESERVED) & (ids != STOPS[0]) & (ids != STOPS[1])).any(-1)
    lexical = stopped & (lengths > 0) & ~special
    enough = lengths >= SKIP + WIDTH
    eligible = lexical & enough
    full, windows = [], []
    blank = nonlexical = 0
    for q, rows in enumerate(ids):
        texts, pieces = [], []
        for k, row in enumerate(rows):
            text = decode(row[:lengths[q, k]].tolist())
            piece = ""
            if eligible[q, k]:
                piece = decode(row[SKIP:SKIP + WIDTH].tolist())
                if not text or not piece:
                    blank += 1
                    eligible[q, k] = False
                elif not any(c.isalnum() for c in text) or not any(c.isalnum() for c in piece):
                    nonlexical += 1
                    eligible[q, k] = False
            texts.append(text)
            pieces.append(piece)
        full.append(texts)
        windows.append(pieces)
    stats = {
        "failed_count": int(failed.sum()),
        "incomplete_count": int(incomplete.sum()),
        "special_count": int(special.sum()),
        "short_count": int((~enough).sum()),
        "no_eos_count": int((~stopped).sum()),
        "capped_count": int((lengths == CAP).sum()),
        "capped": float((lengths == CAP).mean()),
        "at_cap_count": int(((lengths + stopped) == CAP).sum()),
        "stop_at_cap_count": int((stopped & (lengths == CAP - 1)).sum()),
        "lexical_stop_count": int(lexical.sum()),
        "lexical_stop": float(lexical.mean()),
        "window_blank_count": blank,
        "window_nonlexical_count": nonlexical,
        "window_eligible_count": int(eligible.sum()),
        "window_eligible_pairs": int(_members(eligible).sum()),
    }
    return _Paths(lengths, stopped, lexical, eligible, full, windows, stats)


def _members(mask):
    return mask[:, quartet.FIRST] & mask[:, quartet.SECOND]


def _both(scores):
    i, j = quartet.FIRST, quartet.SECOND
    return ((scores[:, i, i] - scores[:, i, j]) > quartet.MARGIN) & (
        (scores[:, j, j] - scores[:, j, i]) > quartet.MARGIN
    )


def _window(replies, references):
    eligible = replies.eligible & references.eligible
    scores = np.zeros((QUERIES, 4, 4), dtype=np.float64)
    for q, mask in enumerate(eligible):
        valid = np.flatnonzero(mask)
        for i in valid:
            for j in valid:
                scores[q, i, j] = 100 * chrf(replies.windows[q][i], references.windows[q][j])
    pairs = _members(eligible)
    return pairs & _both(scores), int(pairs.sum())


def _greedy(ids, replies, references, decode):
    overlap = np.empty((QUERIES, 4, 4), np.float64)
    triples = np.empty((QUERIES, 2), np.int64)
    rows = []
    for q in range(QUERIES):
        block = slice(q, q + 1)
        scores, row = prior._greedy(
            ids[block], replies.lengths[block], replies.stopped[block], references.full[block],
            decode,
        )
        overlap[q] = scores[0]
        triples[q] = row["repeated_trigrams"], row["trigrams"]
        rows.append(row)
        if (q + 1) % 8 == 0:
            grams.cache_clear()
    repeated, total = map(int, triples.sum(0))
    summary = {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("same_reply_pairs", "distinct", "empty", "stopped", "empty_or_capped")
    }
    return overlap, triples, {
        **summary,
        **replies.diagnostics,
        "replies": replies.lengths.size,
        "median_generated_length": float(np.median(replies.lengths)),
        "mean_generated_length": float(replies.lengths.mean()),
        "empty_or_capped_count": sum(row["empty_or_capped_count"] for row in rows),
        "repeated_trigrams": repeated,
        "trigrams": total,
        "trigram_repetition": repeated / max(1, total),
    }


def _paired_counts(context, control):
    return {
        "total": context.size,
        "context_count": int(context.sum()),
        "control_count": int(control.sum()),
        "context_only": int((context & ~control).sum()),
        "control_only": int((control & ~context).sum()),
        "both_correct": int((context & control).sum()),
        "neither_correct": int((~context & ~control).sum()),
        "delta": int(context.sum() - control.sum()) / context.size,
    }


def _panel(name, hits, differences, *, scores=None, coverage=None):
    arms, paired, grades = {}, {}, {}
    for arm in ARMS:
        row = {}
        if scores is not None:
            grades[arm] = quartet._grade(scores[arm])
            row = {k: float(quartet._scaled_mean(v)) for k, v in grades[arm].items()}
            row["top1_count"] = int((grades[arm]["top1"] * 4).sum())
        if coverage is not None:
            row["eligible_pairs"] = coverage[arm]
            row["ineligible_pairs"] = DENOMINATOR - coverage[arm]
        count = int(hits[arm].sum())
        arms[arm] = {**row, "both": count / DENOMINATOR, "both_count": count}

    context = hits["context"]
    for control in CONTROLS:
        paired[control] = {"both": _paired_counts(context, hits[control])}
        net = context.sum(axis=1) - hits[control].sum(axis=1)
        differences[name, control, "both"] = net / PAIR_SCALE
        if grades:
            for key in ("top1", "diagonal"):
                differences[name, control, key] = grades["context"][key] - grades[control][key]
    return {"arms": arms, "paired": paired}


def _repetition(triples, group, counts):
    values = np.stack([triples[arm] for arm in ARMS], axis=1)
    aggregated = np.zeros((len(counts), len(ARMS), 2), dtype=np.int64)
    np.add.at(aggregated, group, values)
    rng = np.random.default_rng(SEED)
    estimates = np.empty((DRAWS, len(CONTROLS)))
    batch = max(1, quartet.MAX_BATCH_ELEMENTS // aggregated.size)
    for start in range(0, DRAWS, batch):
        block = estimates[start:start + batch]
        selection = rng.integers(len(counts), size=(len(block), len(counts)))
        sampled = aggregated[selection].sum(axis=1)
        rates = sampled[..., 0] / np.maximum(1, sampled[..., 1])
        block[:] = rates[:, :1] - rates[:, 1:]
    bounds = np.quantile(estimates, [0.025, 0.975], axis=0, method="linear")
    totals = aggregated.sum(axis=0)
    rates = totals[:, 0] / np.maximum(1, totals[:, 1])
    return {
        name: {"delta": float(rates[0] - rates[i + 1]), "low": float(lo), "high": float(hi)}
        for i, (name, (lo, hi)) in enumerate(zip(CONTROLS, bounds.T, strict=True))
    }


def _intervals(metrics, diagnostics, differences, lexical, triples, components):
    _, group, counts = np.unique(components, return_inverse=True, return_counts=True)
    repetition = _repetition(triples, group, counts)
    paired = {}
    for control in CONTROLS:
        left, right = lexical["context"], lexical[control]
        paired[control] = {
            "lexical_stop": _paired_counts(left, right),
            "trigram_repetition": repetition[control],
        }
        differences["diagnostics", control, "lexical_stop"] = left.mean(1) - right.mean(1)
    diagnostics["paired"] = paired
    intervals = quartet._paired_intervals(differences, group, counts, DRAWS, SEED)
    for (domain, control, key), interval in zip(differences, intervals, strict=True):
        panel = diagnostics if domain == "diagnostics" else metrics[domain]
        contrast = panel["paired"][control]
        if key == "both":
            interval = interval * PAIR_SCALE / PAIRS
        delta, low, high = map(float, interval)
        entry = contrast.setdefault(key, {})
        entry.setdefault("delta", delta)
        entry.update(low=low, high=high)


def _valid_targets(targets, references):
    return bool(
        (references.lengths > 0).all()
        and (targets == STOPS[0]).any(axis=-1).all()
        and not (targets[:, quartet.FIRST] == targets[:, quartet.SECOND]).all(-1).any()
    )


def evaluate(
    token_logp, generated, targets, components, stops, decode, *, labels=LABELS, failed=None
):
    failed = _validate(token_logp, generated, targets, components, stops, decode, labels, failed)
    text = _decoder(decode)
    references = _paths(targets, text, np.zeros(targets.shape[:2], dtype=bool))
    secondary = _valid_targets(targets, references)
    metrics = {
        "queries": QUERIES,
        "components": COMPONENTS,
        "pairs": DENOMINATOR,
        "rows": QUERIES * 4,
        "labels": list(LABELS),
        "focus": "context",
        "primary": "window.both",
        "skip": SKIP,
        "width": WIDTH,
        "margin": quartet.MARGIN,
        "draws": DRAWS,
        "seed": SEED,
        "secondary_available": secondary,
    }
    diagnostics = {
        "targets": references.diagnostics,
        "arms": {},
        "quality_not_rated": True,
    }
    window, coverage, lexical, triples = {}, {}, {}, {}
    overlap, likelihood, differences = {}, {}, {}
    for arm in ARMS:
        ids = generated[arm]
        paths = _paths(ids, text, failed[arm])
        lexical[arm] = paths.lexical
        try:
            window[arm], coverage[arm] = _window(paths, references)
            overlap[arm], triples[arm], row = _greedy(ids, paths, references, text)
        finally:
            grams.cache_clear()
        diagnostics["arms"][arm] = row
        if secondary:
            x = np.minimum(token_logp[arm], np.float32(0))
            likelihood[arm] = x.sum(axis=-1, dtype=np.float64) / (references.lengths[:, None] + 1)
            row["clamped_tokens"] = int((token_logp[arm] > 0).sum())
    metrics["window"] = _panel("window", window, differences, coverage=coverage)
    if secondary:
        for name, scores in (("overlap", overlap), ("likelihood", likelihood)):
            hits = {arm: _both(values) for arm, values in scores.items()}
            metrics[name] = _panel(name, hits, differences, scores=scores)
    else:
        metrics.update(overlap=None, likelihood=None)
        diagnostics["secondary_unavailable"] = "invalid_P36_target_layout"
    _intervals(metrics, diagnostics, differences, lexical, triples, components)
    return {"metrics": metrics, "diagnostics": diagnostics, "promote": False}
