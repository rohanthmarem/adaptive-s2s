import argparse
import json
import math
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from prepare_conversation import ANNOTATIONS, BASE
from scipy.linalg import solve
from v6_boundaries import fingerprint, intervals
from v6_event_probe import Panel
from v6_local_events import CONFIG, STEP, TICKS, WORK, aligned, window_starts
from v6_spans import checked_entries

from adaptive_s2s.acoustic_tokens import AcousticUnits
from adaptive_s2s.causal_prosody import DEFAULT_CAUSAL_MODEL

PROTOCOL = Path("experiments/encoder_v6/lexical_protocol.json")
SPEC = json.loads(PROTOCOL.read_text())


def word_ticks(events, windows):
    previous = 0
    starts = {int(t): i for i, t in enumerate(windows)}
    for i, (start, end, kind, _, text) in enumerate(events):
        conflict = previous > start or i + 1 < len(events) and events[i + 1][0] < end
        previous = max(previous, end)
        if conflict or kind != "word" or not SPEC["minimum_word_seconds"] <= end - start <= SPEC["maximum_word_seconds"]:
            continue
        offset = math.floor(start / STEP + 1e-8) // TICKS * TICKS
        if offset not in starts:
            continue
        origin = offset + CONFIG["burn_in"]
        if start < origin * STEP - 1e-8 or end > (offset + TICKS - SPEC["delay_ticks"]) * STEP + 1e-8:
            continue
        a, b = [math.ceil(t / STEP - 0.5 - 1e-8) - origin for t in (start, end)]
        if b > a:
            yield starts[offset], a, b, text


def vocabulary(words, size, offset=0):
    counts = Counter(words)
    if size < 1 or offset < 0 or offset + size > len(counts):
        raise ValueError("Expected a nonempty vocabulary from available words")
    return sorted(counts, key=lambda name: (-counts[name], name))[offset:offset + size]


def features(data, spans, size=None, shift=0):
    data = np.asarray(data)
    window, left, right = np.asarray(spans).T
    n, width, depth = data.shape
    if not ((window >= 0) & (window < n) & (left >= 0) & (left < right) & (right <= width)).all():
        raise ValueError("Word outside acoustic window")
    length = right - left
    indices = np.repeat(np.arange(len(left)), length)
    times = np.arange(len(indices)) - np.repeat(np.cumsum(length) - length - left, length)
    short = data[window[indices], (times + shift) % width]
    if size is not None:
        if short.dtype.kind not in "iu" or not ((short >= 0) & (short < size)).all():
            raise ValueError("Invalid vocabulary code")
        totals = np.zeros((len(left), depth * size), dtype=np.float32)
        columns = np.arange(depth) * size + short
        np.add.at(totals, (indices[:, None], columns), 1)

        def onehot(positions):
            values = np.zeros_like(totals)
            values[np.arange(len(left))[:, None], columns[positions]] = 1
            return values

        first, last = onehot(length.cumsum() - length), onehot(length.cumsum() - 1)
    else:
        short = short.astype(np.float32)
        totals = np.add.reduceat(short, length.cumsum() - length, axis=0)
        first, last = short[length.cumsum() - length], short[length.cumsum() - 1]
    return np.hstack([first, totals / length[:, None].astype(np.float32), last])


def metrics(y, scores, teams):
    pred = scores.argmax(1)
    hits = pred == y

    def macro(ids):
        return float(np.mean([hits[ids & (y == k)].mean() for k in np.unique(y[ids])]))

    return {"_hits": hits, "top1": float(hits.mean()), "macro": macro(np.ones(len(y), bool)),
            "top5": float((scores.argsort(axis=1)[:, -5:] == y[:, None]).any(1).mean()),
            "by_team": {str(k): macro(teams == k) for k in np.unique(teams)}}


def paired(rows, labels, teams):
    groups, ids = np.unique(teams, return_inverse=True)
    classes = int(labels.max() + 1)
    shape = len(groups), classes
    counts = np.zeros(shape)
    np.add.at(counts, (ids, labels), 1)
    rng = np.random.default_rng(SPEC["seed"])
    resampled = rng.multinomial(len(groups), np.ones(len(groups)) / len(groups), size=SPEC["draws"])
    total = resampled @ counts
    scores = {}
    for name, row in rows.items():
        correct = np.zeros(shape)
        np.add.at(correct, (ids, labels), row.pop("_hits"))
        scores[name] = ((resampled @ correct / np.maximum(total, 1)).sum(1) / (total > 0).sum(1))
        row["recall"] = (correct.sum(0) / np.maximum(counts.sum(0), 1)).tolist()
    for name, row in rows.items():
        row["ci95"] = np.quantile(scores[name], [0.025, 0.975]).tolist()
        row["delta_v5_ci95"] = np.quantile(scores[name] - scores["v5"], [0.025, 0.975]).tolist()


def classify(train, held, x, z):
    y = train.y
    weight = (len(y) / (len(train.vocab) * np.bincount(y)[y])).astype(np.float32)
    mu = np.average(x, axis=0, weights=weight)
    scale = np.maximum(x.std(0), 0.01)
    x = (x - mu) / scale
    weighted = x.T * (weight / len(y))
    gram = weighted @ x
    gram.flat[::len(gram) + 1] += SPEC["ridge"]
    coef = solve(gram, weighted @ np.eye(len(train.vocab), dtype=np.float32)[y], assume_a="pos")
    return metrics(held.y, ((z - mu) / scale) @ coef, held.teams)


class WordPanel:
    def __init__(self, split, vocab=None, *, skip=0):
        self.panel = Panel(split)
        words = []
        offset = 0
        with ZipFile(BASE / ANNOTATIONS) as archive:
            for row in checked_entries():
                if row["source"] != "ami_scenario" or row["split"] != split:
                    continue
                windows = window_starts(row["ticks"], split)
                if not (self.panel.teams[offset:offset+len(windows)] == row["team"]).all():
                    raise ValueError("Mismatched team")
                events = intervals(archive, row, Counter())
                words.extend((offset + i, a, b, k) for i, a, b, k in word_ticks(events, windows))
                offset += len(windows)
        if offset != len(self.panel.x):
            raise ValueError("Wrong number of windows")
        if vocab is not None and skip:
            raise ValueError("Training vocabulary offsets cannot change during evaluation")
        self.vocab = vocabulary([w[-1] for w in words], SPEC["vocabulary_size"], skip) if vocab is None else vocab
        rows = [(i, a, b, self.vocab.index(k)) for i, a, b, k in words if k in self.vocab]
        self.spans = np.array(rows)[:, :3]
        self.y = np.array(rows)[:, 3]
        self.teams = self.panel.teams[self.spans[:, 0]]
        self.length = (self.spans[:, 2] - self.spans[:, 1])[:, None].astype(np.float32)
        self.counts = dict(zip(self.vocab, np.bincount(self.y, minlength=len(self.vocab)).tolist(), strict=True))


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(1)
    split = "test" if args.test else "validation"
    train = WordPanel("train")
    held = WordPanel(split, train.vocab)
    if set(train.teams) & set(held.teams):
        raise ValueError("Training team in evaluation")
    model_scores = {"duration": classify(train, held, train.length, held.length)}
    report = {"protocol": fingerprint(PROTOCOL), "split": split, "train": train.panel.sha, "held": held.panel.sha,
              "training_counts": train.counts, "held_counts": held.counts, "models": model_scores, "sha": {}}
    print(len(train.y), len(held.y), train.vocab, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for name, path in [("frames", None), ("v5", DEFAULT_CAUSAL_MODEL), *args.model]:
        if name in model_scores:
            raise ValueError("Duplicate model")
        path = Path(path) if path is not None else None
        if path:
            report["sha"][name] = fingerprint(path)

        def states(data):
            return aligned(data.panel.encode(path, WORK, 48)[0], SPEC["delay_ticks"])

        x, z = states(train), states(held)

        def record(label, a, b, size=None):
            features_a = features(a, train.spans, size)
            for suffix, shift in [("", 0), ("_shifted", b.shape[1] // 2)]:
                model_scores[label + suffix] = classify(train, held, features_a, features(b, held.spans, size, shift))
            print(label, *(round(model_scores[label + s]["macro"], 4) for s in ("", "_shifted")), flush=True)

        record(name, x, z)
        if name not in ("frames", "v5"):
            units = AcousticUnits.load(path)
            report["sha"][name + "_vocabulary"] = fingerprint(path.with_name("units.pt"))
            if units.lag != SPEC["delay_ticks"]:
                raise ValueError("Unmatched code lag")

            def codes(data):
                return torch.cat([units.logits(d).argmax(-1).byte() for d in data.split(48)])

            a, b = codes(x), codes(z)
            for label, region in [("speech", slice(0, 1)), ("delivery", slice(1, 2)), ("both", slice(None))]:
                record(name + "_" + label, a[:, :, region], b[:, :, region], units.size)
    paired(model_scores, held.y, held.teams)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", nargs=2, action="append", required=True)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    evaluate(parser.parse_args())
