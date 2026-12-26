import argparse
import json
import warnings
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from v6_focus_source import BASE, PROTOCOL, SPEC, WORK, pairs, sha, stress, training, words


MODELS = {
    "shape": ("shape",),
    "duration": ("shape", "duration"),
    "raw": ("shape", "duration", "raw"),
    "v5": ("shape", "duration", "v5"),
    "frozen_v6": ("shape", "duration", "frozen_v6"),
    "alpha157": ("shape", "duration", "alpha157"),
    "codes": ("shape", "duration", "codes"),
    "only_codes": ("codes",),
    "alpha157_raw": ("shape", "duration", "raw", "alpha157"),
}


def judge(a, b, margin):
    delta = a - b
    return np.where(~np.isfinite(delta), 2, np.where(np.abs(delta) <= margin, 0, np.sign(delta))).astype(int)


def grade(pred, reverse, truth):
    tie = truth == 0
    hits = ((pred == truth).astype(float) + (reverse == -truth).astype(float)) / 2
    correct, tied = hits[~tie].sum(), hits[tie].sum()
    res = dict(count=len(hits), covered=int(((pred != 2) & (reverse != 2)).sum()),
               decisive=int((~tie).sum()), ties=int(tie.sum()), correct=float(correct), tied=float(tied),
               accuracy=float(hits.mean()) if len(hits) else None)
    a = float(correct / res["decisive"]) if res["decisive"] else None
    b = float(tied / res["ties"]) if res["ties"] else None
    return dict(res, non_tie=a, tie=b, balanced=None if a is None or b is None else (a + b) / 2)


def candidates(records, eligible):
    pairs_by_word = defaultdict(list)
    for speaker, word, clip, label, value in records:
        if speaker in eligible:
            pairs_by_word[speaker, word].append((clip, label, value))
    values = [(a[2] - b[2], a[1] - b[1]) for group in pairs_by_word.values()
              for a, b in combinations(group, 2) if a[0] != b[0]]
    if not values:
        raise ValueError("No calibration comparisons")
    return np.array(values).T


def threshold(deltas, labels):
    ties = labels == 0
    if not ties.any() or ties.all() or not np.isfinite(deltas).all():
        raise ValueError("Threshold needs both ties and contrasts")
    widths = np.linspace(0, 1, 201)
    positive = np.sort(np.abs(deltas[(labels * deltas) > 0]))
    neutral = np.sort(np.abs(deltas[ties]))
    wins = len(positive) - np.searchsorted(positive, widths, side="right")
    balance = wins / (~ties).sum() + np.searchsorted(neutral, widths, side="right") / len(neutral)
    return float(widths[np.argmax(balance)])


class Probe:
    def __init__(self, beta, bias):
        self.beta = beta
        self.bias = bias

    def __call__(self, x):
        return expit(x @ self.beta + self.bias)


def fit(x, y, chosen):
    if not np.array_equal(np.unique(y[chosen]), [0, 1]):
        raise ValueError("Only labeled training words can enter a probe")
    z = x[chosen].astype(np.float64)
    center, scale = z.mean(0), z.std(0).clip(.04)
    z -= center
    z /= scale
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        penalty = {"alpha": x.shape[1] / 4} if "alpha" in LogisticRegression().get_params() else {"C": 4 / x.shape[1]}
        head = LogisticRegression(**penalty, class_weight="balanced", max_iter=400)
        head.fit(z, y[chosen])
    beta = head.coef_[0] / scale
    return Probe(beta, float(head.intercept_[0] - beta @ center))


def mentions(tokens, scores):
    result = {}
    for word, score in zip(tokens, scores, strict=True):
        result[word] = max(score, result.get(word, -np.inf))
    return result


def load_arrays(folder, clips, align, fields):
    for name, digest in fields["arrays"].items():
        if sha(folder / name) != digest:
            raise ValueError("Feature checksum mismatch")
    keys = {k for blocks in MODELS.values() for k in blocks}
    bank = {}
    for view in ("aligned", "asr"):
        text = {k: a["source"]["tokens"] if view == "aligned" else [w[0] for w in a["greedy"]]
                for k, a in align.items()}
        counts = [len(text[r["id"]]) for r in clips]
        bounds = np.r_[0, np.cumsum(counts)]
        spans = {r["id"]: slice(int(a), int(b)) for r, a, b in zip(clips, bounds[:-1], bounds[1:], strict=True)}
        matrix = {k: np.load(folder / f"{view}_{k}.npy", mmap_mode="r") for k in keys}
        if any(len(value) != bounds[-1] for value in matrix.values()):
            raise ValueError("Feature offsets do not match transcript")
        bank[view] = text, spans, matrix
    return bank


def trials(questions, speakers, text):
    result = []
    for row in questions:
        a, b = (Path(row["audio_" + side]).stem for side in ("a", "b"))
        word = row["target_label"].lower()
        if word not in text[a] or word not in text[b]:
            raise ValueError("Unknown target word")
        same = text[a] == text[b]
        if row["meta_info"]["transcript_match"] != same:
            raise ValueError("Different transcript group")
        result.append((a, b, word, frozenset([speakers[a], speakers[b]]), same))
    return result


def predict(model, bank, clips, queries, *, save_probe=None):
    text, spans, _ = bank["aligned"]
    design = {v: np.column_stack([data[k] for k in MODELS[model]]) for v, (_, _, data) in bank.items()}
    training_rows = [c for c in clips if c["split"] == "probe"]
    actors = frozenset(r["speaker_id"] for r in training_rows)
    labels = np.full(len(design["aligned"]), -1, dtype=int)
    by_speaker = defaultdict(list)
    for row in training_rows:
        key, actor = row["id"], row["speaker_id"]
        labels[spans[key]] = stress(row["text"])
        by_speaker[actor].extend(range(spans[key].start, spans[key].stop))
    scripts = {s: {tuple(text[c["id"]]) for c in training_rows if c["speaker_id"] == s} for s in actors}
    if any(scripts[i] & scripts[j] for i, j in combinations(actors, 2)):
        raise ValueError("Speaker folds must also separate calibration prompts")

    @lru_cache(maxsize=None)
    def train(available):
        indices = np.concatenate([by_speaker[s] for s in sorted(available)])
        return fit(design["aligned"], labels, indices)

    def calibrate(available):
        held = []
        for actor in sorted(available):
            probe = train(available - {actor})
            for row in training_rows:
                if row["speaker_id"] != actor:
                    continue
                key = row["id"]
                prob = probe(design["aligned"][spans[key]])
                maximum = mentions(text[key], prob)
                group = mentions(text[key], labels[spans[key]])
                held.extend((actor, w, key, group[w], v) for w, v in maximum.items())
        delta, label = candidates(held, available)
        return dict(comparisons=len(delta), contrasts=int(np.count_nonzero(label)), margin=threshold(delta, label))

    folds = sorted({q[3] for q in queries}, key=lambda pair: sorted(pair))
    margins, scores = {}, {}
    for excluded in folds:
        available = actors - excluded
        if not excluded <= actors or len(available) < 2:
            raise ValueError("Missing independent calibration speakers")
        margins[excluded] = calibrate(available)
        probe = train(available)
        if save_probe is not None:
            save_probe(excluded, probe)
        for view, (tokens, bounds, _) in bank.items():
            for clip in clips:
                if clip["split"] == "benchmark" and clip["speaker_id"] in excluded:
                    key = clip["id"]
                    output = probe(design[view][bounds[key]])
                    scores[excluded, view, key] = mentions(tokens[key], output)
    return margins, scores


def partitions(queries):
    same = np.array([q[-1] for q in queries])
    actor = np.array([len(q[3]) == 1 for q in queries])
    return {"all": np.ones(len(queries), dtype=bool), "same_words": same, "different_words": ~same,
            "within_speaker": actor, "across_speakers": ~actor, "same_words_speaker": same & actor}


def comparisons(queries, truth, margins, scores, *, views=("aligned", "asr")):
    result = {"calibration": {"+".join(sorted(k)): v for k, v in margins.items()}}
    cut = np.array([margins[q[3]]["margin"] for q in queries])
    for view in views:
        a, b = np.array([[scores[fold, view, key].get(word, np.nan) for key in (a, b)]
                         for a, b, word, fold, _ in queries]).T
        if view == "aligned" and not np.isfinite([a, b]).all():
            raise ValueError("Missing reference word score")
        pred, reverse = judge(a, b, cut), judge(b, a, cut)
        if not np.all((pred == 2) | (pred == -reverse)):
            raise ValueError("Order bias")
        result[view] = {k: grade(pred[idx], reverse[idx], truth[idx]) for k, idx in partitions(queries).items()}
        if view == "aligned":
            held = {}
            for fold in margins:
                idx = np.array([q[3] == fold for q in queries])
                held["+".join(sorted(fold))] = grade(pred[idx], reverse[idx], truth[idx])
            result[view]["excluded_actors"] = held
        valid = pred != 2
        result[view]["covered"] = grade(pred[valid], reverse[valid], truth[valid])
        same = partitions(queries)["same_words_speaker"] & (truth != 0) & valid
        difference = (a - b) * truth
        result[view]["same_position"] = dict(covered=int(same.sum()), preferred=int((difference[same] > 0).sum()),
                                              equal=int((difference[same] == 0).sum()),
                                              swapped=int((difference[same] < 0).sum()))
    return result


def localization(clips, scores, *, views=("aligned", "asr")):
    results = {}
    for view in views:
        chance = hits = evaluated = missing = 0
        for clip in clips:
            if clip["split"] != "benchmark":
                continue
            labels = mentions(words(clip["text"]), stress(clip["text"]))
            if sum(labels.values()) != 1:
                continue
            key = clip["id"]
            estimates = scores[frozenset([clip["speaker_id"]]), view, key]
            chance += 1 / len(labels)
            evaluated += 1
            if not estimates or not any(labels.get(name) for name in estimates):
                missing += 1
                continue
            top = [w for w, s in estimates.items() if s == max(estimates.values())]
            hits += sum(labels.get(w, 0) for w in top) / len(top)
        results[view] = dict(n=evaluated, accuracy=hits / evaluated, missing=missing,
                             uniform_reference=chance / evaluated)
    return results


def prepare(work, folder):
    fields = json.loads((folder / "features.json").read_text())
    if (sha(work / "sources.json") != SPEC["sources"] or sha(work / "align.json") != fields["manifest"]
            or sha(Path(__file__).with_name("v6_focus_features.py")) != fields["method"]
            or sha(BASE / "src/adaptive_s2s/word_focus.py") != fields["shared"]):
        raise ValueError("Different extraction inputs")
    clips = json.loads((work / "sources.json").read_text())
    annotations = pairs(work)
    ids = {Path(q["audio_" + side]).stem for q in annotations for side in ("a", "b")}
    if (ids != {c["id"] for c in clips if c["split"] == "benchmark"}
            or training(clips, ids) != {c["id"] for c in clips if c["split"] == "probe"}):
        raise ValueError("Leaked test items or prompts")
    align = json.loads((work / "align.json").read_text())["clips"]
    bank = load_arrays(folder, clips, align, fields)
    if any(words(c["text"]) != bank["aligned"][0][c["id"]] for c in clips):
        raise ValueError("Misaligned transcript")
    queries = trials(annotations, {r["id"]: r["speaker_id"] for r in clips}, bank["aligned"][0])
    return clips, annotations, bank, queries


def run(work, folder, destination):
    clips, annotations, bank, queries = prepare(work, folder)
    truth = np.array([{"[[A]]": 1, "[[B]]": -1, "[[Tie]]": 0}[a["answer"]] for a in annotations])
    zeros = np.zeros_like(truth)
    report = dict(protocol=sha(PROTOCOL), extractor=sha(folder / "features.json"), probe=sha(Path(__file__)),
                  source_files=len(clips), probe_words=sum(len(words(r["text"])) for r in clips if r["split"] == "probe"),
                  controls=dict(always_tie=grade(zeros, zeros, truth), always_a=grade(zeros + 1, zeros + 1, truth)),
                  systems={})
    for method in MODELS:
        margins, scores = predict(method, bank, clips, queries)
        result = comparisons(queries, truth, margins, scores)
        result["localization"] = localization(clips, scores)
        result["features"] = MODELS[method]
        report["systems"][method] = result
        print(method, *(round(result[v]["all"]["balanced"], 4) for v in ("aligned", "asr")), flush=True)
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--out", type=Path, default=WORK / "benchmark.json")
    args = parser.parse_args()
    run(args.work, args.work / "features", args.out)
