import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from e2v_features import V5, digest
from e2v_study import bootstrap, contrast
from scipy.linalg import solve
from v6_data import aligned
from v6_matched import evaluate, matches

from adaptive_s2s.acoustic_tokens import AcousticUnits
from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.causal_prosody import load_causal_student

PROTOCOL = Path("experiments/encoder_v6/token_affect_protocol.json")
SPEC = json.loads(PROTOCOL.read_text())


def reduce(hidden, lengths, units=None):
    lag = SPEC["lag_ticks"]
    if (lengths.shape != (len(hidden),) or (lengths <= lag).any() or (lengths > hidden.size(1)).any()
            or units is not None and units.lag != lag):
        raise ValueError("Invalid or inconsistent unit duration")
    valid = torch.arange(hidden.size(1))[None] < lengths[:, None]
    mean = hidden[:, lag:].masked_fill(~valid[:, lag:, None], 0).float().sum(1) / (lengths - lag)[:, None]
    values = {"hidden": mean.numpy()}
    if units:
        freq = units.histograms(hidden, valid).numpy()
        values.update(speech=freq[:, 0], delivery=freq[:, 1], both=freq.reshape(len(freq), -1))
    return values


def shuffled(rows):
    rng = np.random.default_rng(SPEC["seed"])
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["corpus"], r["speaker"], r["text"]].append(i)
    order = np.arange(len(rows))
    for group in groups.values():
        order[group] = rng.permutation(group)
    return order


def classifier(data, labels, classes, ridge=SPEC["ridge"]):
    if data.ndim != 2 or labels.shape != (len(data),) or not np.array_equal(np.unique(labels), np.arange(classes)):
        raise ValueError("Incompatible example or label shapes")
    mu = data.mean(0)
    scale = np.maximum(data.std(0), 0.01)
    a = (data - mu) / scale
    gram = a.T @ a / len(a)
    gram.flat[::len(gram) + 1] += ridge
    target = np.eye(classes, dtype=a.dtype)[labels]
    coef = solve(gram, a.T @ target / len(a), assume_a="pos")
    weight = coef.T / scale
    return weight, target.mean(0) - weight @ mu


def fit(x, y, train, held):
    if len(np.intersect1d(train, held)) or not len(train) or not len(held):
        raise ValueError("Expected disjoint nonempty train and evaluation data")
    weight, bias = classifier(x[train], y[train], int(y[train].max()) + 1)
    return x[held] @ weight.T + bias


@torch.inference_mode()
def extract(path, rows, frames, indices):
    units, encoder = None, None
    if path == V5:
        encoder = load_causal_student(path)[0].eval()
    elif path is not None:
        units = AcousticUnits.load(path)
        if units.size != SPEC["vocabulary_size"]:
            raise ValueError("Use identical vocabulary sizes")
        encoder = AffectRuntime.load(path).model
    vectors = defaultdict(list)
    for start in range(0, len(indices), 48):
        ids = indices[start:start+48]
        counts = torch.tensor([rows[i]["n_ticks"] for i in ids])
        x = torch.from_numpy(frames[ids, :4 * int(counts.max())]).float()
        if path == V5:
            h = encoder.encode_ticks(x)
        elif path is not None:
            h = encoder.encode(x)[0]
        else:
            h = x.unflatten(1, (-1, 4)).flatten(2)
        for key, batch in reduce(h, counts, units).items():
            vectors[key].append(batch)
    return {k: np.concatenate(v) for k, v in vectors.items()}


def compare(rows, systems, corpus, split):
    y = np.array([r["label_idx"] for r in rows])
    active = np.array([r["corpus"] == corpus for r in rows])
    train, held = [np.flatnonzero(active & [r["split"] == group for r in rows]) for group in ("train", split)]
    part = [rows[i] for i in held]
    if {rows[i]["speaker"] for i in train} & {r["speaker"] for r in part}:
        raise ValueError("Speaker leakage")
    scores = {k: fit(x, y, train, held) for k, x in systems.items()}
    order = shuffled(part)
    scores.update({k + "_shuffle": score[order] for k, score in list(scores.items()) if k.endswith(("_both", "_tone"))})
    hits = {k: np.equal(z.argmax(1), y[held]) for k, z in scores.items()}
    report, draws = bootstrap(part, hits)
    for key in hits:
        if key != "v5":
            contrast(report, draws, key, "v5")
    result = {"recognition": report, "assignment": evaluate(part, matches(part, corpus), scores)}
    if corpus == "cremad":
        result["listener"] = evaluate(part, matches(part, corpus, True), scores)
    for label, panel in result.items():
        print(corpus, label, {k: round(v["accuracy"], 4) for k, v in panel["models"].items()}, flush=True)
    return result


def run(args):
    torch.set_num_threads(1)
    rows, frames, _ = aligned()
    split = "test" if args.test else "validation"
    ids = np.flatnonzero([r["split"] in ("train", split) for r in rows])
    result = {"protocol": digest(PROTOCOL), "split": split, "source": {"v5": digest(V5)}}
    systems = {k: extract(p, rows, frames, ids)["hidden"] for k, p in [("raw", None), ("v5", V5)]}
    for name, path in args.model:
        if not name.isidentifier() or name in result["source"] or name == "raw":
            raise ValueError("Use distinct identifiers")
        path = Path(path)
        result["source"][name] = [digest(path), digest(path.with_name("units.pt"))]
        for k, matrix in extract(path, rows, frames, ids).items():
            systems[name + "_" + k] = matrix
    for corpus in ("cremad", "ravdess"):
        result[corpus] = compare([rows[i] for i in ids], systems, corpus, split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", nargs=2, action="append", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--test", action="store_true")
    run(parser.parse_args())
