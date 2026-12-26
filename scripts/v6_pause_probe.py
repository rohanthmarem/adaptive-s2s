import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, roc_auc_score
from v6_boundaries import CONFIG, PROTOCOL, TICKS, WORK, fingerprint, masks
from v6_probe import stats

from adaptive_s2s.acoustic_tokens import AcousticUnits
from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.causal_prosody import DEFAULT_CAUSAL_MODEL, load_causal_student

PENALTY = {"alpha": 1 / 3} if "alpha" in LogisticRegression().get_params() else {"C": 3.0}


class Pauses:
    def __init__(self, folder, split):
        metadata = folder / f"{split}.json"
        path = folder / f"{split}.f16"
        table = json.loads(metadata.read_text())
        if (table["split"] != split or table["protocol"] != fingerprint(PROTOCOL)
                or table["frames"] != fingerprint(path)
                or table["script"] != fingerprint(Path(__file__).with_name("v6_boundaries.py"))):
            raise ValueError("Rebuild the pause dataset with the current protocol")
        self.sha = fingerprint(metadata)
        self.rows = table["rows"]
        length = np.array([min(TICKS, r["stop"]) for r in self.rows])
        self.ends = np.cumsum(length)
        self.starts = self.ends - length
        self.data = np.memmap(path, mode="r", dtype="<f2").reshape(self.ends[-1], 4, 42)

    def batch(self, start, end):
        rows = slice(start, end)
        pos = self.starts[rows, None] + np.arange(TICKS)
        valid = pos < self.ends[rows, None]
        x = torch.from_numpy(self.data[np.where(valid, pos, 0)]).float()
        x[~torch.from_numpy(valid)] = 0
        return x.flatten(1, 2)


def swap(words):
    rng = np.random.default_rng(CONFIG["seed"])
    order = np.arange(len(words))
    groups = defaultdict(list)
    for i, word in enumerate(words):
        groups[word].append(i)
    for indices in groups.values():
        ids = rng.permutation(indices)
        order[ids] = np.roll(ids, 1)
    return order


def evidence(row):
    prefix = row["prefix"]
    return {f"{i}:{token}": 1 for i, token in enumerate(reversed(prefix))} | {
        "last2:" + " ".join(prefix[-2:]): 1,
        "last3:" + " ".join(prefix[-3:]): 1,
    }


def transform(x, n):
    x = x.astype(np.float32)
    offset = x[:n].mean(0)
    centered = x - offset
    return centered / max(np.sqrt((centered[:n] ** 2).sum(1).mean()), 1e-6)


def contrast(y, scores, ref, teams):
    effects = []
    for team in np.unique(teams):
        group = teams == team
        if np.unique(y[group]).size == 2:
            effects.append(roc_auc_score(y[group], scores[group]) - roc_auc_score(y[group], ref[group]))
    if not effects:
        raise ValueError("No team has both hold and shift outcomes")
    draws = np.random.default_rng(CONFIG["seed"]).choice(effects, (10000, len(effects))).mean(1)
    return dict(delta_team=np.mean(effects).item(), teams=len(effects),
                ci95=np.quantile(draws, [0.025, 0.975]).tolist() if len(effects) > 1 else None)


def unit_features(units, h, aligned):
    labels = units.logits(h).argmax(-1).transpose(1, 2)
    counts = h.new_zeros(len(h), 2, units.size)
    mask = aligned[:, None].expand_as(labels).float()
    counts.scatter_add_(2, labels, mask)
    distribution = counts / mask.sum(2, keepdim=True)
    return dict(speech=distribution[:, 0], delivery=distribution[:, 1], both=distribution.flatten(1))


def probe_layers(model, x, mask, depths):
    hidden = {}
    hooks = []
    try:
        for i in depths:
            if not 1 <= i < model.cfg.layers:
                raise ValueError("Choose intermediate layers by their one-based index")
            def remember(module, args, output, depth=i):
                features = torch.nn.functional.layer_norm(output[0], (model.cfg.width,))
                hidden[f"layer{depth}"] = stats(features, mask)
            hooks.append(model.layers[i - 1].register_forward_hook(remember))
        h = model.encode(x)[0]
    finally:
        for hook in hooks:
            hook.remove()
    return h, hidden


@torch.inference_mode()
def encode(dataset, path, folder, depths=()):
    v5 = path == DEFAULT_CAUSAL_MODEL
    unit_path = path.with_name("units.pt")
    include = path.stem in ("pretrained", "encoder") and unit_path.is_file()
    digest = fingerprint(path)
    units_sha = fingerprint(unit_path) if include else ""
    layers = "" if v5 else "".join(f"_{i}" for i in depths)
    target = folder / f"{dataset.sha}_{digest}_{units_sha}{layers}.npz"
    if target.exists():
        with np.load(target) as data:
            return dict(data)
    model = load_causal_student(path)[0].eval() if v5 else AffectRuntime.load(path).model
    units = AcousticUnits.load(path) if include else None
    chunks = defaultdict(list)
    for start in range(0, len(dataset.rows), 48):
        rows = dataset.rows[start:start + 48]
        x = dataset.batch(start, start + len(rows))
        aligned = torch.from_numpy(masks(rows, 2))
        plain = torch.from_numpy(masks(rows, 0))
        if v5:
            h = model.encode_ticks(x)
        else:
            h, features = probe_layers(model, x, aligned, depths)
            for key, value in features.items():
                chunks[key].append(value)
        chunks["hidden"].append(stats(h, aligned))
        if v5:
            chunks["frames"].append(stats(x.unflatten(1, (TICKS, 4)).mean(2), plain))
        if units:
            for key, block in unit_features(units, h, torch.from_numpy(masks(rows, units.lag))).items():
                chunks[key].append(block)
    fields = {key: torch.cat(values).numpy() for key, values in chunks.items()}
    temp = target.with_suffix(".partial.npz")
    np.savez(temp, **fields)
    temp.replace(target)
    return fields


def classify_word(x, n, words, vocabulary):
    keep = np.isin(words, vocabulary)
    train = keep & (np.arange(len(keep)) < n)
    test = keep & ~train
    model = LogisticRegression(class_weight="balanced", max_iter=500, **PENALTY).fit(x[train], words[train])
    predicted = model.predict(x[test])
    return dict(accuracy=float(accuracy_score(words[test], predicted)),
                balanced=float(balanced_accuracy_score(words[test], predicted)), count=int(test.sum()),
                classes=len(set(words[test])))


def shift_model(x, n, labels, teams, baseline=None, swapped=None):
    model = LogisticRegression(max_iter=500, **PENALTY).fit(x[:n], labels[:n])
    target = labels[n:]
    scores = model.predict_proba(x[n:])[:, 1]
    summary = dict(auc=float(roc_auc_score(target, scores)), nll=float(log_loss(target, scores)))
    if baseline is not None:
        summary["vs_text"] = contrast(target, scores, baseline, teams)
    if swapped is not None:
        control = model.predict_proba(swapped)[:, 1]
        summary["shuffled_auc"] = float(roc_auc_score(target, control))
        summary["vs_shuffled"] = contrast(target, scores, control, teams)
    return scores, summary


def run(args):
    training = Pauses(args.work, "train")
    split = "test" if args.test else "validation"
    held = Pauses(args.work, split)
    for key in ("speaker", "team", "meeting"):
        if {r[key] for r in training.rows} & {r[key] for r in held.rows}:
            raise ValueError(f"Overlapping {key}")
    rows = training.rows + held.rows
    n = len(training.rows)
    words = np.array([r["prefix"][-1] for r in rows])
    y = np.array([r["shift"] for r in rows])
    teams = np.array([r["team"] for r in held.rows])
    duration = transform(np.array([r["word_stop"] - r["word_start"] for r in rows])[:, None], n)
    vocabulary = [str(t) for t, _ in Counter(words[:n]).most_common(16)]
    lexical = DictVectorizer(dtype=np.float32).fit([evidence(r) for r in training.rows])
    text = sparse.hstack([lexical.transform([evidence(r) for r in rows]) / 2, duration], format="csr")
    baseline, reference = shift_model(text, n, y, teams)
    order = swap(words[n:])
    info = dict(protocol=fingerprint(PROTOCOL), split=split, train_sha=training.sha, held_sha=held.sha,
                n=len(held.rows), train=n, speakers=len({r["speaker"] for r in held.rows}),
                teams=len(set(teams)), shifts=int(y[n:].sum()), reassigned=int((order != np.arange(len(order))).sum()),
                vocabulary=vocabulary, model_sha={}, unit_sha={}, word={}, shift={"text_duration": reference})
    fields = {"duration": duration}
    for name, path in [("v5", DEFAULT_CAUSAL_MODEL), *args.model]:
        if name in info["model_sha"]:
            raise ValueError(f"Repeated model {name}")
        path = Path(path)
        info["model_sha"][name] = fingerprint(path)
        a, b = (encode(data, path, args.work, args.layers) for data in (training, held))
        if "delivery" in a:
            info["unit_sha"][name] = fingerprint(path.with_name("units.pt"))
        for field in a:
            label = name if field == "hidden" else f"{name}_{field}" if field != "frames" else field
            if label in fields:
                raise ValueError(f"Repeated field {label}")
            fields[label] = transform(np.concatenate((a[field], b[field])), n)
    for key, x in fields.items():
        info["word"][key] = classify_word(x, n, words, vocabulary)
        _, info["shift"][key] = shift_model(x, n, y, teams)
        if key != "duration":
            joint = sparse.hstack((text, x), format="csr")
            control = sparse.hstack((text[n:], x[n:][order]), format="csr")
            _, info["shift"]["text_" + key] = shift_model(joint, n, y, teams, baseline, control)
        print(key, "word", round(info["word"][key]["balanced"], 4), "shift", round(info["shift"][key]["auc"], 4),
              "with text", round(info["shift"]["text_" + key]["auc"], 4), flush=True)
    args.out.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=WORK)
    p.add_argument("--model", nargs=2, action="append", default=[])
    p.add_argument("--layers", type=int, nargs="+", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--test", action="store_true")
    torch.set_num_threads(1)
    run(p.parse_args())
