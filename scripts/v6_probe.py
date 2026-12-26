import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from train_v6 import digest
from v6_spans import OUT, Spans

from adaptive_s2s.acoustic_tokens import AcousticUnits
from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.causal_prosody import DEFAULT_CAUSAL_MODEL, STANCE_CUES, UNIT_CUES, load_causal_student
from adaptive_s2s.streaming_affect import ConversationHead

TASKS = UNIT_CUES + STANCE_CUES


def stats(h, valid):
    mask = valid[:, :, None]
    n = mask.sum(1)
    mean = (h * mask).sum(1) / n
    variance = ((h - mean[:, None]).square() * mask).sum(1) / n
    return torch.cat((mean, variance.sqrt()), -1)


@torch.inference_mode()
def features(spans, checkpoint, folder, batch_size):
    base = checkpoint == DEFAULT_CAUSAL_MODEL
    tokens = checkpoint.with_name("units.pt")
    unit_sha = digest(tokens) if checkpoint.stem in ("pretrained", "encoder") and tokens.exists() else ""
    cache = folder / f"{spans.id}_{digest(checkpoint)}_{unit_sha}.npz"
    if cache.exists():
        with np.load(cache) as data:
            return dict(data)
    cues = None
    if base:
        model = load_causal_student(checkpoint)[0].eval()
    else:
        model = AffectRuntime.load(checkpoint).model
        if model.cfg.features != 42:
            raise ValueError("Span cache only contains the 42 causal acoustic channels")
        auxiliary = torch.load(checkpoint, weights_only=True, map_location="cpu").get("conversation")
        if auxiliary is not None:
            cues = ConversationHead(model.cfg.width).eval()
            cues.load_state_dict(auxiliary)
    units = AcousticUnits.load(checkpoint) if unit_sha else None
    vectors = {}
    order = np.argsort(spans.ticks)
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        x, valid = map(torch.from_numpy, spans.batch(idx))
        h = model.encode_ticks(x) if base else model.encode(x)[0]
        fields = {"linear": stats(h, valid)}
        if base:
            heads = (model.unit_head, model.stance_head)
            fields["specialized"] = torch.cat([head.logits_from_spans(h, valid) for head in heads], dim=1)
        elif cues is not None:
            fields["specialized"] = cues(h, valid)
        if units:
            usage = units.histograms(h, valid)
            fields["speech"], fields["delivery"] = usage.unbind(1)
            fields["both"] = usage.flatten(1)
        for key, result in fields.items():
            if key not in vectors:
                vectors[key] = np.empty((len(order), result.shape[1]), np.float32)
            vectors[key][idx] = result.numpy()
    temp = cache.with_suffix(".part.npz")
    np.savez(temp, **vectors)
    temp.replace(cache)
    return vectors


def predictions(training, x, y, model):
    if model == "specialized":
        return y
    scores = []
    for labels in training.labels.T:
        annotated = labels >= 0
        scaler = StandardScaler().fit(x[annotated])
        penalty = {"alpha": 100.0} if "alpha" in LogisticRegression().get_params() else {"C": 0.01}
        probe = LogisticRegression(max_iter=500, **penalty)
        probe.fit(scaler.transform(x[annotated]), labels[annotated])
        scores.append(probe.decision_function(scaler.transform(y)))
    return np.column_stack(scores)


def cluster_auc(y, score, clusters, draws):
    ids = np.unique(clusters, return_inverse=True)[1]
    counts = np.arange(ids.max() + 1)
    pos = [score[(ids == i) & (y == 1)] for i in counts]
    neg = [np.sort(score[(ids == i) & (y == 0)]) for i in counts]
    wins = np.array([[0.5 * sum(n.searchsorted(p, side=side).sum() for side in ("left", "right"))
                      for n in neg] for p in pos])
    weights = np.random.default_rng(20261226).multinomial(len(counts), np.ones(len(counts)) / len(counts), draws)
    total = (weights @ np.array(list(map(len, pos)))) * (weights @ np.array(list(map(len, neg))))
    valid = total > 0
    return ((weights[valid] @ wins) * weights[valid]).sum(1) / total[valid]


def evaluate(held, panels, draws):
    scores = {}
    for i, cue in enumerate(TASKS):
        mask = held.labels[:, i] >= 0
        target = held.labels[mask, i]
        groups = held.groups[mask]
        report = {"examples": int(len(target)), "positives": int(target.sum()), "groups": int(len(set(groups))),
                  "methods": {}}
        scores[cue] = report
        if len(np.unique(target)) != 2:
            continue
        reference = panels["v5_specialized"][mask, i]
        baseline = cluster_auc(target, reference, groups, draws) if report["groups"] > 1 else None
        for name, panel in panels.items():
            pred = panel[mask, i]
            interval = None
            if baseline is not None:
                delta = cluster_auc(target, pred, groups, draws) - baseline
                interval = np.quantile(delta, [0.025, 0.975]).tolist()
            report["methods"][name] = dict(auc=float(roc_auc_score(target, pred)),
                                           ap=float(average_precision_score(target, pred)),
                                           delta_auc_95=interval)
    return scores


def run(args):
    split = "test" if args.test else "validation"
    train, held = (Spans(args.folder, label) for label in ("train", split))
    if set(train.groups) & set(held.groups):
        raise ValueError("Meeting group leakage")
    cache = args.folder / "probe"
    cache.mkdir(exist_ok=True)
    panels = {"duration": predictions(train, np.log(train.length[:, None]), np.log(held.length[:, None]), "duration")}
    hashes = {}
    start = time.perf_counter()
    for path in [DEFAULT_CAUSAL_MODEL, *args.models]:
        name = "v5" if path == DEFAULT_CAUSAL_MODEL else path.parent.name if path.stem in ("pretrained", "encoder") else path.stem
        if name in hashes:
            raise ValueError(f"Repeated model {name}")
        hashes[name] = digest(path)
        x, y = (features(data, path, cache, args.batch) for data in (train, held))
        for method, values in x.items():
            panels[f"{name}_{method}"] = predictions(train, values, y[method], method)
        print("Encoded and fitted", name, round(time.perf_counter() - start, 2), flush=True)
    details = evaluate(held, panels, args.draws)
    macro = {}
    for name in panels:
        metrics = [v["methods"][name] for v in details.values() if v["methods"]]
        row = {key: np.mean([v[key] for v in metrics]).item() for key in ("auc", "ap")}
        macro[name] = row
        print(name, *(round(v, 4) for v in row.values()), flush=True)
    root = args.folder / args.name
    root.mkdir(exist_ok=True, parents=True)
    np.savez(root / f"{split}.npz", keys=held.keys, **panels)
    result = dict(split=split, train_sha=train.id, held_sha=held.id, models=hashes, n_train=len(train.keys),
                  n_held=len(held.keys), groups="SBC conversation or AMI team", cluster_draws=args.draws,
                  linear_pool="mean and std", macro=macro, cues=details)
    (root / f"{split}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path, nargs="*")
    parser.add_argument("--folder", type=Path, default=OUT)
    parser.add_argument("--name", default="reference")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--draws", type=int, default=10000)
    torch.set_num_threads(1)
    run(parser.parse_args())
