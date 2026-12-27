import math
from collections import Counter

import numpy as np

from scripts.v6_translate_metrics import chrf, words

BINARY = (
    "both",
    "reversed",
    "joint",
    "joint_reverse",
    "free",
    "free_reverse",
    "words_both",
    "changed",
    "above_text",
)


def score_row(row, answer, refs, stops, decode, training, specials, epsilon):
    if row == {"failure": "interrupted"}:
        return {"failed": 1}
    ids = row["tokens"]
    stop = ids[-1] in stops
    visible = ids[:-1] if stop else ids
    invalid = bool(set(visible) & specials)
    draft = "" if invalid else decode(visible).strip()
    usable = bool(stop and draft and not invalid)
    own = row["scores"][answer]
    gap = own - row["scores"][1 - answer]
    if refs[0] == refs[1] and abs(gap) > epsilon:
        raise ValueError("A duplicate reference changed likelihood")
    if refs[0] == refs[1]:
        gap = 0.0
    result = {
        "own": own,
        "gap": gap,
        "hits": int(gap > epsilon),
        "ties": int(abs(gap) <= epsilon),
        "finished": int(usable),
        "limited": int(not stop),
        "empty": int(stop and not invalid and not draft),
        "invalid": int(invalid),
        "unknown_content": int(usable),
        "training_reuse": int(usable and draft in training),
    }
    if usable:
        result["reply"] = draft
        result["free_margin"] = chrf(draft, refs[answer]) - chrf(draft, refs[1 - answer])
        result["word_margin"] = chrf(draft, refs[answer], True) - chrf(
            draft, refs[1 - answer], True
        )
    return result


def grade(responses, references, baseline, stops, decode, training, specials, epsilon=1e-6):
    if len(responses) != 2 or len(references) != 2 or len(baseline) != 2:
        raise ValueError("Requires a complete pair, including any failures")
    options = sorted(references, key=str.encode)
    gold = [options.index(x) for x in references]
    rows = [
        score_row(r, i, options, stops, decode, training, specials, epsilon)
        for r, i in zip(responses, gold, strict=True)
    ]
    counts = (
        "failed",
        "finished",
        "invalid",
        "empty",
        "limited",
        "unknown_content",
        "training_reuse",
        "hits",
        "ties",
    )
    record = {name: sum(x.get(name, 0) for x in rows) for name in counts}
    record.update(dict.fromkeys(BINARY, 0))
    record["duplicate"] = int(options[0] == options[1])
    if record["failed"]:
        return record
    g, h = [r["gap"] for r in rows]
    record.update(
        both=int(min(g, h) > epsilon),
        reversed=int(max(g, h) < -epsilon),
        joint=int(g + h > epsilon),
        joint_reverse=int(g + h < -epsilon),
    )
    if not any("failure" in b for b in baseline):
        record["above_text"] = int(
            all(
                r["own"] > b["scores"][i] + epsilon
                for r, b, i in zip(rows, baseline, gold, strict=True)
            )
        )
    if record["finished"] == 2:
        a, b = rows
        record["changed"] = int(words(a["reply"]) != words(b["reply"]))
        record["free"] = int(min(r["free_margin"] for r in rows) > epsilon)
        record["free_reverse"] = int(max(r["free_margin"] for r in rows) < -epsilon)
        record["words_both"] = int(min(r["word_margin"] for r in rows) > epsilon)
    return record


def recognition(y, q):
    if (
        y.ndim != 1
        or not len(y)
        or len(y) % 2
        or y.dtype.kind not in "iu"
        or q.ndim != 2
        or q.shape[0] != len(y)
        or not np.isfinite(q).all()
        or np.any(q < 0)
        or not np.allclose(q.sum(1), 1.0, rtol=0, atol=1e-8)
        or set(y) != set(range(q.shape[1]))
        or np.any(y[::2] == y[1::2])
    ):
        raise ValueError("Incomplete or invalid recognition panel")
    idx = np.arange(len(y))
    choice = q.argmax(1)
    matrix = np.zeros((q.shape[1], q.shape[1]), int)
    np.add.at(matrix, (y, choice), 1)
    correct = choice == y
    opposite = choice == y[idx ^ 1]
    truth = q[idx, y]
    if np.any(truth == 0):
        raise ValueError("Undefined log score for zero posterior probability")
    return {
        "n": len(y),
        "hits": int(correct.sum()),
        "accuracy": float(correct.mean()),
        "macro": float((matrix.diagonal() / matrix.sum(1)).mean()),
        "confusion": matrix.tolist(),
        "nll": float(-np.log(truth).mean()),
        "brier": float(np.square(q - np.eye(q.shape[1])[y]).sum(1).mean()),
        "both": int(correct.reshape(-1, 2).all(1).sum()),
        "reversed": int(opposite.reshape(-1, 2).all(1).sum()),
    }


def bootstrap(groups, count, seed):
    n = len(set(groups))
    if n < 2 or count < 1:
        raise ValueError("Need at least two families and a positive draw count")
    return np.random.default_rng(seed).integers(n, size=(count, n))


def contrast(left, right, groups, draws):
    n = len(groups)
    names = sorted(set(groups))
    size = len(names)
    if (
        len(left) != n
        or len(right) != n
        or size < 2
        or draws.ndim != 2
        or draws.shape[1] != size
        or not len(draws)
        or draws.dtype.kind not in "iu"
        or draws.min() < 0
        or draws.max() >= size
    ):
        raise ValueError("Unaligned family draws or records")
    a, b = np.asarray(left), np.asarray(right)
    if a.shape != (n,) or b.shape != (n,) or not np.isin([a, b], [0, 1]).all():
        raise ValueError("Expected one pair of binary outcomes for every utterance")
    effect = a.astype(int) - b.astype(int)
    frequency = Counter(groups)
    den = np.array([frequency[g] for g in names])
    numer = np.bincount([names.index(g) for g in groups], weights=effect)
    simulated = numer[draws].sum(1) / den[draws].sum(1)
    better = int((numer > 0).sum())
    worse = int((numer < 0).sum())
    k = better + worse
    sign = min(1.0, 2 * sum(math.comb(k, i) for i in range(min(better, worse) + 1)) / (2**k))
    withheld = (effect.sum() - numer) / (n - den)
    return {
        "delta": float(effect.mean()),
        "interval": np.quantile(simulated, [0.025, 0.975]).tolist(),
        "pairs": n,
        "wins": int((effect > 0).sum()),
        "losses": int((effect < 0).sum()),
        "better_families": better,
        "worse_families": worse,
        "family_sign_p": sign,
        "leave_one_out": [float(withheld.min()), float(withheld.max())],
    }


def summarize(rows):
    if not rows or any(set(r) != set(rows[0]) for r in rows):
        raise ValueError("Empty or incomplete outcomes")
    return dict(pairs=len(rows), **{field: sum(r[field] for r in rows) for field in rows[0]})
