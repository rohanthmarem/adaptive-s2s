import argparse
import json
from pathlib import Path

import numpy as np
from v6_focus_confidence import features

from scripts.v6_libri_data import CFG, ROOT, WORK, digest
from scripts.v6_libri_features import FEATURES, HEAD, cached, group, inputs, inventory
from scripts.v6_libri_score import crossfit, metrics, rotate, spans, uncertainty


def alerts(target, codes, lengths, config):
    n, boundaries = spans(lengths, len(target))
    if len(codes) != len(target):
        raise ValueError("Unexpected focus byte count")
    data = {k: [] for k in config}
    for start, size in zip(boundaries, n, strict=True):
        top = features(codes[start:start + size].tolist())
        if top is None:
            continue
        i, values = top
        score = float(target[start + i])
        best = target[start:start + size].max()
        for k, arm in config.items():
            if values[k] > arm["cut"]:
                data[k].append((score, bool(score > 0 and score == best)))
    result = {}
    for name, fired in data.items():
        mass = [x[0] for x in fired]
        hits = sum(x[1] for x in fired)
        result[name] = {"calls": len(fired), "rate": len(fired) / len(n),
                        "among_strongest": hits / len(fired) if fired else None,
                        "mean_vote": float(np.mean(mass)) if fired else None,
                        "no_vote": sum(x == 0 for x in mass), "majority": sum(x > .5 for x in mass),
                        "agreement": hits / len(n)}
    return result


def metadata(table, stems):
    return (np.concatenate([table[k]["target"] for k in stems]),
            np.array([len(table[k]["words"]) for k in stems]),
            np.array([table[k]["listeners"] for k in stems]),
            np.array([table[k]["split"] for k in stems]))


def matrix(reader, name):
    path = FEATURES / "raw" / (reader + ".npz")
    with np.load(path, allow_pickle=False) as archive:
        parts = [archive["shape"]]
        if name != "shape":
            parts.append(archive["duration"])
        if name == "raw":
            parts.append(archive["raw"])
    if name not in ("shape", "duration", "raw"):
        with np.load(FEATURES / name / path.name, allow_pickle=False) as archive:
            parts.append(archive[name])
    return np.column_stack(parts)


def evaluate(groups, arrays, name):
    def read(reader):
        y, n, _, subset = arrays[reader]
        return matrix(reader, name), y, np.repeat(subset == "train", n), n

    return crossfit(list(groups), read, 5 if name == "shape" else 11)


def summarize(groups, arrays, results):
    partial, metrics_by_reader = {}, {}
    for reader in groups:
        y, n, listeners, subset = arrays[reader]
        held = results[reader]["held"]
        metrics_by_reader[reader] = metrics(y, held, n, listeners)
        for key, predictions in results[reader].items():
            take = subset == "test" if key == "authors" else np.ones(len(n), dtype=bool)
            words = np.repeat(take, n)
            partial.setdefault(key, []).append((y[words], predictions[words], n[take], listeners[take]))
    return {"by_reader": metrics_by_reader, **{
        k: metrics(*(np.concatenate(values) for values in zip(*v, strict=True))) for k, v in partial.items()
    }}


def verify(groups, meta, name, chosen):
    _, weights = inputs(name, chosen, ROOT / "out/causal_prosody_v5_rank/student.pt")
    checksums, batch = {}, None
    for reader, stems in groups.items():
        target = FEATURES / name / (reader + ".npz")
        info = json.loads(target.with_suffix(".json").read_bytes())
        if batch is None:
            batch = info["inputs"]["batch"]
        expected = {**meta, "names": stems, "weights": weights, "batch": batch}
        if name != "raw":
            expected["raw"] = digest(FEATURES / "raw" / target.name)
        if not cached(target, expected):
            raise ValueError(f"Stale features for {name}")
        checksums[reader] = info["sha"]
    return {"weights": weights, "features": checksums, "batch": batch}


def frozen(arrays):
    record = ROOT / CFG["frozen_gate_report"]
    result = json.loads(record.read_bytes())
    profile = HEAD.with_name("gate.json")
    if (result["profile"] != digest(profile) or result["code"] != digest(ROOT / "scripts/v6_focus_confidence.py")
            or json.loads(profile.read_bytes())["projection"] != digest(HEAD)):
        raise ValueError("Changed cue rule or projector")
    arms = result["calibration"]["arms"]
    if list(arms) != CFG["gates"]:
        raise ValueError("Missing preselected decisions")
    ratings, peaks, lengths = [], [], []
    predictions = {}
    for reader, (y, n, _, _) in arrays.items():
        with np.load(FEATURES / "alpha157" / f"{reader}.npz", allow_pickle=False) as archive:
            words = archive["focus"]
        if len(words) != len(y):
            raise ValueError("Missing frozen emphasis scores")
        scores = np.maximum(words.astype(float) - 1, 0) / 254
        predictions[reader] = {"held": scores, "authors": scores, "swap": rotate(scores, n)}
        ratings.append(y)
        peaks.append(words)
        lengths.append(n)
    flat = tuple(np.concatenate(parts) for parts in (ratings, peaks, lengths))
    return predictions, {"profile": digest(record), "zero_codes": int((flat[1] == 0).sum()),
                         "decisions": alerts(*flat, arms)}


def run(chosen, output):
    table, _, meta = inventory()
    groups = group(table)
    arrays = {reader: metadata(table, stems) for reader, stems in groups.items()}
    arms = [name for name in CFG["features"] if name != "chosen" or chosen is not None]
    manifest = {name: verify(groups, meta, name, chosen) for name in arms if name not in ("shape", "duration")}
    results = {}
    for name in arms:
        predictions = evaluate(groups, arrays, name)
        summary = summarize(groups, arrays, predictions)
        results[name] = summary
        print(name, *(round(summary[k]["pearson"], 4) for k in ("held", "swap", "authors")), flush=True)
    scores, policy = frozen(arrays)
    results["frozen_gate"] = summarize(groups, arrays, scores)
    control = results[CFG["primary"]["baseline"]]["by_reader"]
    for record in results.values():
        record["paired_v5"] = uncertainty(control, record.pop("by_reader"))
        if (record["held"]["words"] != CFG["words"] or record["held"]["turns"] != CFG["utterances"]
                or record["authors"]["turns"] != CFG["splits"]["test"]):
            raise ValueError("Unscored words")
    report = {"metadata": meta, "code": digest(Path(__file__)), "scoring": digest(Path(__file__).with_name("v6_libri_score.py")),
              "primary": CFG["primary"], "versions": manifest, "cues": policy, "results": results}
    output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(results[CFG["primary"]["candidate"]]["paired_v5"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chosen", type=Path)
    parser.add_argument("--out", type=Path, default=WORK / "listeners.json")
    args = parser.parse_args()
    run(args.chosen, args.out)
