import argparse
import hashlib
import json
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from e2v_features import ROOT, V4, V5, datasets, digest, load_features, read_turn
from e2v_study import (
    bootstrap,
    contrast,
    directions,
    earlier_ami_training,
    rank_hits,
    speaker_rows,
    split_indices,
)
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from train_v5_ranking import _fit_convex_axis_weight, _side_tensors, predict_pair_scores
from v6_data import WORK
from v6_evaluate import stem_identity

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.causal_prosody import (
    RANKING_AXES,
    extract_causal_frames,
    load_causal_student,
)

BASELINE = Path("out/ranking_dataset/v4_features_cache_v3.pt")


def baseline(pairs):
    cache = torch.load(BASELINE, map_location="cpu", weights_only=False)
    if cache["v4_fingerprint"] != digest(V4):
        raise ValueError("Unexpected base encoder")
    saved = {r["pair_id"]: r for r in cache["records"]}
    records = []
    for pair in pairs:
        record = saved[pair["pair_id"]]
        if not all(record[k] == pair[k] for k in ("corpus", "meeting", "speaker", "split", "spans")):
            raise ValueError("Cached pair metadata changed")
        records.append(record)
    model = load_causal_student(V5)[0]
    scores = []
    for start in range(0, len(records), 256):
        group = records[start:start + 256]
        a, b = predict_pair_scores(model, _side_tensors(group, "a"), _side_tensors(group, "b"))
        scores.append(np.stack((a, b), axis=1))
    return np.concatenate(scores)


def baseline_scores(pairs, out):
    source = (Path(__file__), Path(__file__).with_name("train_v5_ranking.py"),
              Path(__file__).resolve().parents[1] / "src/adaptive_s2s/causal_prosody.py")
    stamp = hashlib.sha256(json.dumps([digest(BASELINE), digest(V5), digest(V4), pairs, list(RANKING_AXES)],
                                      sort_keys=True, allow_nan=False).encode())
    for path in source:
        stamp.update(path.read_bytes())
    key = stamp.hexdigest()
    cache = out / "base_scores.npz"
    shape = (len(pairs), 2, len(RANKING_AXES))
    if cache.is_file():
        with np.load(cache) as previous:
            if str(previous["key"]) == key:
                sides = previous["scores"]
                if (sides.shape == shape and np.isfinite(sides).all()
                        and hashlib.sha256(sides.tobytes()).hexdigest() == str(previous["digest"])):
                    return sides
    sides = baseline(pairs)
    if sides.shape != shape or not np.isfinite(sides).all():
        raise ValueError("Invalid v5 pair scores")
    with NamedTemporaryFile(dir=out, delete=False) as f:
        np.savez(f, key=key, scores=sides, digest=hashlib.sha256(sides.tobytes()).hexdigest())
    Path(f.name).replace(cache)
    return sides


@torch.inference_mode()
def inputs(keys, runtime, out):
    stamp = stem_identity(runtime) or "acoustics"
    cache = out / f"{stamp}_frames.npz"
    ids = [json.dumps(key) for key in keys]
    with np.load(ROOT / "turns.npz") as teacher:
        if not np.array_equal(teacher["ids"], ids):
            raise ValueError("Teacher ordering mismatch")
        hashes = teacher["hashes"]
    if cache.is_file():
        with np.load(cache) as f:
            if not np.array_equal(f["hashes"], hashes):
                raise ValueError("Wrong cache of acoustic inputs")
            return f["frames"], f["lengths"]
    n = len(keys)
    lengths = np.zeros(n, dtype=int)
    frames = []
    start = time.perf_counter()
    for i, key in enumerate(keys):
        x = read_turn(key)
        if hashlib.sha256(x).hexdigest() != hashes[i]:
            raise ValueError("Teacher waveform differs")
        lengths[i] = len(x) // 1280
        x = x[:lengths[i] * 1280]
        acoustic = extract_causal_frames(x)[0]
        if runtime.stem is not None:
            projected = runtime.stem(torch.from_numpy(x)[None])[0][0].numpy()
            acoustic = np.concatenate((acoustic, projected), axis=1)
        frames.append(acoustic.astype(np.float16))
        if (i + 1) % 500 == 0:
            print("Extracted", i + 1, n, round(time.perf_counter() - start, 2), flush=True)
    flat = np.concatenate(frames)
    np.savez(cache, frames=flat, lengths=lengths, hashes=hashes)
    return flat, lengths


@torch.inference_mode()
def encode(keys, path, out):
    fingerprint = digest(path)
    cache = out / f"{fingerprint}_vectors.npz"
    with np.load(ROOT / "turns.npz") as teacher:
        if not np.array_equal(teacher["ids"], [json.dumps(k) for k in keys]):
            raise ValueError("Teacher ordering mismatch")
        hashes = teacher["hashes"]
    if cache.is_file():
        with np.load(cache) as f:
            if not np.array_equal(f["hashes"], hashes):
                raise ValueError("Wrong pooling cache")
            return f["x"]
    runtime = AffectRuntime.load(path)
    frames, sizes = inputs(keys, runtime, out)
    offsets = np.cumsum(np.r_[0, sizes * 4])
    x = torch.from_numpy(frames)
    h = np.empty((len(keys), 2 * runtime.model.cfg.width), dtype=np.float32)
    order = np.argsort(sizes)
    for start in range(0, len(keys), 16):
        indices = order[start : start + 16]
        batch = torch.nn.utils.rnn.pad_sequence([x[offsets[i]:offsets[i + 1]] for i in indices], batch_first=True)
        mask = torch.arange(batch.size(1) // 4)[None] < torch.from_numpy(sizes[indices])[:, None]
        h[indices] = runtime.model(batch.float(), mask)[2].numpy()
    if not np.isfinite(h).all():
        raise ValueError("Non-finite pooled vectors")
    np.savez(cache, x=h, hashes=hashes)
    return h


def fit(vectors, ids, train, valid, labels):
    selected = np.unique(ids[train])
    scaler = StandardScaler().fit(vectors[selected])
    projections = scaler.transform(vectors)
    reducer = PCA(n_components=128, svd_solver="full").fit(projections[selected])
    x = reducer.transform(projections)[ids].astype(np.float32)
    va = valid[np.isin(labels[valid], ("A", "B"))]
    choices = []
    for reg in (0.005, 0.02, 0.05, 0.12, 0.25, 0.5, 1.0, 5.0, 20.0):
        for tie in (0.0, 0.15):
            w = _fit_convex_axis_weight(x[train, 0], x[train, 1], labels[train], reg, tie)
            margin = (x[va, 0] - x[va, 1]) @ w
            auc = float(roc_auc_score(labels[va] == "A", margin))
            choices.append((auc, reg, tie, w))
    auc, reg, tie, w = max(choices, key=lambda row: row[0])
    direction = ((reducer.components_.T @ w) / scaler.scale_).astype(np.float32)
    offset = float(vectors[selected].mean(0) @ direction)
    delta = (vectors[ids[:, 0]] - vectors[ids[:, 1]]) @ direction
    if np.max(np.abs(delta - (x[:, 0] - x[:, 1]) @ w)) > 0.001:
        raise ValueError("PCA projection failed to collapse")
    return delta, {"regularization": reg, "tie": tie, "validation_auc": auc}, direction, offset


def fusion(old, new, labels, train, valid, retain_base=False):
    va = valid[np.isin(labels[valid], ("A", "B"))]
    if retain_base:
        auc = float(roc_auc_score(labels[va] == "A", old[va]))
        return old.copy(), {"validation_auc": auc, "weight": 0.0, "scale": 1.0}
    ratio = float(np.std(old[train]) / max(1e-6, np.std(new[train])))
    choices = []
    for share in (0.0, 0.125, 0.25, 0.375, 0.50):
        mixed = old * (1 - share) + new * (share * ratio)
        choices.append((float(roc_auc_score(labels[va] == "A", mixed[va])), share, mixed))
    auc, share, delta = max(choices, key=lambda row: row[0])
    return delta, {"validation_auc": auc, "weight": share, "scale": ratio}


def matched_projection(old, pooled, ids, train, direction, recipe):
    share = recipe["weight"]
    if share == 0:
        return {"base": 1.0, "bias": 0.0, "direction": torch.zeros(len(direction), dtype=torch.float32)}
    scores = old[train].astype(np.float64)
    line = direction.astype(np.float64) * (share * recipe["scale"])
    raw = scores * (1 - share) + pooled[ids[train]] @ line
    slope = scores.std() / max(raw.std(), 1e-9)
    if not np.isfinite(slope) or slope <= 0:
        raise ValueError("Cannot match a constant ranking head")
    return {
        "base": float(slope * (1 - share)), "bias": float(scores.mean() - slope * raw.mean()),
        "direction": torch.tensor(line * slope, dtype=torch.float32),
    }


def metrics(pairs, idx, labels, scores):
    selected = idx[np.isin(labels[idx], ("A", "B"))]
    rows = speaker_rows([pairs[i] for i in selected])
    hits = {k: rank_hits(labels[selected], delta[selected]) for k, delta in scores.items()}
    report, draws = bootstrap(rows, hits)
    for name, delta in scores.items():
        report["models"][name]["auc"] = float(roc_auc_score(labels[selected] == "A", delta[selected]))
        if name != "v5":
            contrast(report, draws, name, "v5")
    return report


def run(args):
    _, pairs, turns = datasets()
    train, valid, test = split_indices(pairs)
    ids = directions(pairs, turns)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    sides = baseline_scores(pairs, out)
    axis_baseline = sides[:, 0] - sides[:, 1]
    with np.load(ROOT / "causal_turns.npz") as f, np.load(ROOT / "turns.npz") as teacher:
        if not np.array_equal(f["hashes"], teacher["hashes"]):
            raise ValueError("v5 and teacher waveforms differ")
        features = {"v5_linear": f["x"], "emotion2vec": load_features("turns", turns)}
    tags = {}
    for path in args.models:
        name = f"{path.parent.name}_{path.stem}" if path.stem == "pretrained" else path.stem
        if name in features:
            raise ValueError(f"Duplicate: {name}")
        features[name] = encode(turns, path, out)
        tags[name] = digest(path)
    exposed = earlier_ami_training()
    unseen = np.array([i for i in test if pairs[i]["speaker"] not in exposed])
    phase = "test" if args.test else "validation"
    report = {"phase": phase, "v5": digest(V5), "models": tags, "label_source": "Astra", "retain_v5": args.retain_v5}
    raw = {"ids": [pairs[i]["pair_id"] for i in (test if args.test else valid)]}
    model_state = {k: {"sha256": v} for k, v in tags.items()}
    projections = {k: {"base_sha": digest(V5)} for k in tags}
    for j, axis in enumerate(RANKING_AXES):
        labels = np.array([p[axis] for p in pairs])
        sums = {"v5": axis_baseline[:, j]}
        fits = {}
        for name, vectors in features.items():
            new, config, direction, offset = fit(vectors, ids, train, valid, labels)
            sums[name] = new
            fits[name] = config
            if name in tags:
                mixed, recipe = fusion(sums["v5"], new, labels, train, valid, retain_base=axis in args.retain_v5)
                sums[f"{name}_mixed"] = mixed
                fits[f"{name}_mixed"] = recipe
                model_state[name][axis] = dict(direction=torch.from_numpy(direction), offset=offset, **recipe)
                projections[name][axis] = matched_projection(sides[:, :, j], vectors, ids, train, direction, recipe)
        selected = test if args.test else valid
        report[axis] = metrics(pairs, selected, labels, sums)
        report[axis]["fits"] = fits
        if args.test:
            report[axis]["unexposed"] = metrics(pairs, unseen, labels, sums)
        print(axis, phase, {k: [round(v["accuracy"], 4), round(v["auc"], 4)]
                            for k, v in report[axis]["models"].items()}, flush=True)
        raw.update({axis + "_" + name: diff[selected] for name, diff in sums.items()})
    directory = out / args.name
    directory.mkdir(exist_ok=True, parents=True)
    for name, blob in model_state.items():
        torch.save(blob, directory / f"{name}.pt")
    if args.package:
        for name, path in zip(tags, args.models, strict=True):
            state = torch.load(path, map_location="cpu", weights_only=True)
            if "calibration" not in state or "rank_fusion" in state:
                raise ValueError("Package a calibrated affect checkpoint without a previous ranking projection")
            state["rank_fusion"] = projections[name]
            torch.save(state, directory / f"{name}_mixed.pt")
    np.savez(directory / f"{phase}.npz", **raw)
    (directory / f"{phase}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=WORK / "ranking")
    parser.add_argument("--name", required=True)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--package", action="store_true")
    parser.add_argument("--retain-v5", choices=RANKING_AXES, action="append", default=[])
    torch.set_num_threads(1)
    run(parser.parse_args())
