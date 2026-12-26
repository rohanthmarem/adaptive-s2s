import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from prepare_ami_scenario import ANNOTATIONS, parse_meeting_annotations
from prepare_conversation import DIGEST
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from v6_boundaries import fingerprint
from v6_probe import features
from v6_spans import Spans, checked_entries

from adaptive_s2s.causal_prosody import DEFAULT_CAUSAL_MODEL

PROTOCOL = Path("experiments/encoder_v6/feedback_protocol.json")
SPEC = json.loads(PROTOCOL.read_text())
ICSI = PROTOCOL.with_name("icsi_feedback_protocol.json")
ROOT = Path("out/encoder_v6/feedback")


def bounds(start, end):
    a = math.ceil(start * 12.5 - 1e-7)
    b = math.floor(end * 12.5 + 1e-7)
    lower, upper = SPEC["tick_limits"]
    if a >= 0 and lower <= b - a <= upper:
        return a, b
    return None


def match(rows, strict):
    groups = defaultdict(lambda: ([], []))
    for i, r in enumerate(rows):
        groups[r["team"], r["person"], r["word"]][int(r["target"])].append(i)
    pairs = []
    for negative, positive in groups.values():
        if not negative or not positive:
            continue
        cost = np.array([[abs(rows[i]["seconds"] - rows[j]["seconds"]) for j in negative] for i in positive])
        if strict:
            tick = np.array([[rows[i].get("ticks") == rows[j].get("ticks") for j in negative] for i in positive])
            cost[(cost > 0.080001) | ~tick] = 10000
        left, right = linear_sum_assignment(cost)
        pairs.extend((positive[i], negative[j]) for i, j in zip(left, right, strict=True) if cost[i, j] < 10000)
    return pairs


def success(scores, pairs):
    lhs, rhs = np.array(pairs).T
    return (1 + np.sign(scores[:, lhs] - scores[:, rhs])) * 0.5


def collect(split):
    if fingerprint(ANNOTATIONS) != DIGEST:
        raise ValueError("Unexpected annotation archive")
    entries = [r for r in checked_entries() if r["source"] == "ami_scenario" and r["split"] == split]
    rows, data = [], []
    with ZipFile(ANNOTATIONS) as archive:
        for entry in sorted(entries, key=lambda r: r["meeting"]):
            acts, _, _ = parse_meeting_annotations(archive, entry, all_acts=True)
            path = Path(entry["folder"]) / "causal" / (entry["meeting"] + ".npy")
            x = np.load(path, mmap_mode="r")
            for act in acts:
                if act["da_type"] not in (SPEC["positive"], SPEC["negative"]) or not act["clean"]:
                    continue
                word = act["norm_text"]
                if word not in SPEC["words"] or len(act["words"]) != 1:
                    continue
                limits = bounds(act["start"], act["end"])
                if not limits or limits[1] * 4 > len(x):
                    continue
                a, b = limits
                rows.append({"act": act["da_id"], "word": word, "team": entry["team"], "person": act["global_speaker"],
                             "target": int(act["da_type"] == SPEC["positive"]), "ticks": b - a,
                             "seconds": round(act["end"] - act["start"], 4)})
                data.append(x[4*a:4*b].copy())
    return rows, data


def prepare(split):
    ROOT.mkdir(exist_ok=True, parents=True)
    rows, data = collect(split)
    print(split, len(rows), len(match(rows, False)), len(match(rows, True)),
          Counter(row["target"] for row in rows), Counter(row["word"] for row in rows), flush=True)
    np.savez(ROOT / f"{split}.npz", meta=json.dumps(rows), frames=np.concatenate(data),
             spec=fingerprint(PROTOCOL), split=split)


class Feedback(Spans):
    def __init__(self, split):
        path = ROOT / f"{split}.npz"
        self.id = fingerprint(path)
        with np.load(path) as archive:
            if str(archive["spec"]) != fingerprint(PROTOCOL) or str(archive["split"]) != split:
                raise ValueError("Wrong feedback archive")
            if split == "icsi":
                collection = ICSI.with_name(json.loads(ICSI.read_text())["collection"])
                if str(archive["transfer"]) != fingerprint(ICSI) or str(archive["source"]) != fingerprint(collection):
                    raise ValueError("Changed ICSI benchmark")
            self.rows = json.loads(str(archive["meta"]))
            self.frames = archive["frames"]
        self.ticks = np.array([r["ticks"] for r in self.rows])
        self.length = self.ticks
        self.offsets = np.cumsum(np.r_[0, self.ticks * 4])
        self.y = np.array([r["target"] for r in self.rows])
        if len(self.frames) != self.offsets[-1] or len({r["act"] for r in self.rows}) != len(self.rows):
            raise ValueError("Misaligned dialogue frames")

    def controls(self):
        audio = np.array([np.r_[w.mean(0), w.std(0)]
                          for w in np.split(self.frames.astype(float), self.offsets[1:-1])])
        seconds = np.array([r["seconds"] for r in self.rows])
        words = np.array([r["word"] for r in self.rows])
        return {"text": (words[:, None] == np.array(SPEC["words"])).astype(float),
                "duration": np.c_[np.log(seconds), self.ticks], "acoustics": audio}


def estimate(x, y, target):
    standardize = StandardScaler().fit(x)
    regression = LogisticRegression(C=SPEC["fit"]["c"], solver=SPEC["fit"]["solver"], max_iter=1000,
                                    class_weight=SPEC["fit"]["class_weight"])
    regression.fit(standardize.transform(x), y)
    return regression.predict_proba(standardize.transform(target))[:, 1]


def relative(rows, pairs, names, scores, cluster="team"):
    hits = success(scores, pairs)
    if not pairs:
        raise ValueError("No matched dialogue acts")
    units = np.array([rows[i][cluster] for i, _ in pairs])
    _, groups = np.unique(units, return_inverse=True)
    counts = np.bincount(groups)
    totals = np.array([np.bincount(groups, weights=x) for x in hits])
    rng = np.random.default_rng(SPEC["seed"])
    draws = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=SPEC["draws"])
    values = (draws @ totals.T) / (draws @ counts)[:, None]
    models = {}
    for i, name in enumerate(names):
        row = {"accuracy": float(hits[i].mean()), "ci95": np.quantile(values[:, i], [0.025, 0.975]).tolist()}
        for other in ("duration", "acoustics", "v5"):
            index = names.index(other)
            row[other + "_delta"] = float((hits[i] - hits[index]).mean())
            row[other + "_delta_ci95"] = np.quantile(values[:, i] - values[:, index], [0.025, 0.975]).tolist()
        models[name] = row
    return {"pairs": len(pairs), "cluster": cluster, "teams": len({rows[i]["team"] for i, _ in pairs}), "speakers": len({rows[i]["person"] for i, _ in pairs}),
            "words": dict(Counter(rows[i]["word"] for i, _ in pairs)), "models": models}


def evaluate(args):
    import torch

    torch.set_num_threads(1)
    split = "icsi" if args.icsi else "test" if args.test else "validation"
    train, held = Feedback("train"), Feedback(split)
    for key in ["person", "team", "act"]:
        if {r[key] for r in train.rows} & {r[key] for r in held.rows}:
            raise ValueError("Overlapping groups")
    scored, sha = {}, {}
    controls = held.controls()
    for label, train_x in train.controls().items():
        scored[label] = estimate(train_x, train.y, controls[label])
    for key, path in [("v5", DEFAULT_CAUSAL_MODEL), *args.model]:
        if key in scored:
            raise ValueError("Duplicate model")
        path = Path(path)
        sha[key] = fingerprint(path)
        train_x, held_x = [features(w, path, ROOT, 64)["linear"] for w in (train, held)]
        scored[key] = estimate(train_x, train.y, held_x)
        shuffled = np.random.default_rng(SPEC["seed"]).permutation(train.y)
        scored[key + "_permuted"] = estimate(train_x, shuffled, held_x)
    result = {"split": split, "protocol": fingerprint(PROTOCOL), "training_sha": train.id, "held_sha": held.id,
              "training_n": len(train.rows), "held_n": len(held.rows), "positive": int(sum(held.y)), "sha": sha}
    for name, strict in [("matched", False), ("duration_matched", True)]:
        pairs = match(held.rows, strict)
        values = np.array(list(scored.values()))
        result[name] = relative(held.rows, pairs, list(scored), values, "person" if args.icsi else "team")
        if args.icsi:
            result["transfer"] = fingerprint(ICSI)
            result[name + "_by_meeting"] = relative(held.rows, pairs, list(scored), values)
        print(name, len(pairs), {k: round(v["accuracy"], 4) for k, v in result[name]["models"].items()}, flush=True)
    result["pooled"] = {k: {"ap": float(average_precision_score(held.y, s)), "auroc": float(roc_auc_score(held.y, s))}
                        for k, s in scored.items()}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    partition = cli.add_mutually_exclusive_group()
    partition.add_argument("--test", action="store_true")
    partition.add_argument("--icsi", action="store_true")
    cli.add_argument("--model", nargs=2, action="append", default=[])
    cli.add_argument("--out", type=Path)
    parsed = cli.parse_args()
    if parsed.icsi and not parsed.out:
        cli.error("Run v6_feedback_icsi.py to prepare inputs or supply --out")
    if parsed.out:
        evaluate(parsed)
    else:
        prepare("test" if parsed.test else "train")
        if not parsed.test:
            prepare("validation")
