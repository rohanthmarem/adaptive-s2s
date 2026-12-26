import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import sklearn
import torch
from e2v_causal import pool
from e2v_features import CACHE, ROOT, V5, WEIGHTS, digest
from e2v_study import bootstrap, contrast, probe, split_indices
from v6_data import WORK, aligned
from v6_reference import score

from adaptive_s2s.affect_runtime import load_model


@torch.inference_mode()
def means(path, rows, frames, indices):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if ("pretraining" not in checkpoint or "model" in checkpoint
            or checkpoint["pretraining"].get("base_initialization")):
        raise ValueError("Use independent conversation pretraining checkpoints only")
    if not len(indices) or len(indices) != len(np.unique(indices)) or len(rows) != len(frames):
        raise ValueError("Expected at least one unique aligned clip")
    model = load_model(checkpoint)
    blocks = []
    for start in range(0, len(indices), 48):
        ids = indices[start:start + 48]
        n = torch.tensor([rows[i]["n_ticks"] for i in ids])
        if int(n.min()) <= 0 or int(n.max()) * 4 > frames.shape[1]:
            raise ValueError("Invalid tick count")
        x = torch.from_numpy(frames[ids, :int(n.max()) * 4]).float()
        hidden = model.encode(x)[0]
        valid = torch.arange(hidden.size(1))[None] < n[:, None]
        blocks.append(pool(hidden, valid).numpy())
    out = np.concatenate(blocks)
    if not np.isfinite(out).all() or len(out) != len(indices):
        raise ValueError("Wrong feature matrix")
    return out


def predict(rows, vectors, test):
    y = np.array([r["label_idx"] for r in rows])
    predictions = {}
    for corpus in ("cremad", "ravdess"):
        ids = np.flatnonzero([r["corpus"] == corpus for r in rows])
        train, valid, held = [ids[i] for i in split_indices([rows[i] for i in ids])]
        if not test and len(held):
            raise ValueError("Unexpected held-out features")
        active = held if test else valid
        p, info = probe(vectors, y, train, valid, active)
        predictions[corpus] = (p, score(y[active], p) | info)
    return predictions


def cached(directory, key, rows, obtain, test):
    id_hash = hashlib.sha256(json.dumps([(r["id"], r["split"], r["label_idx"]) for r in rows]).encode()).hexdigest()
    code = [Path(__file__).with_name(name) for name in ["v6_linear.py", "e2v_study.py", "e2v_causal.py", "v6_reference.py"]]
    code.append(Path("src/adaptive_s2s/streaming_affect.py"))
    version = [key, id_hash, test, sklearn.__version__, str(torch.__version__), *map(digest, code)]
    path = directory / (hashlib.sha256(json.dumps(version).encode()).hexdigest() + ".json")
    if not path.exists():
        pred = predict(rows, obtain(), test)
        payload = {name: {"pred": p.tolist(), "metrics": info} for name, (p, info) in pred.items()}
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps({"sources": version, "corpora": payload}, allow_nan=False))
        tmp.replace(path)
    data = json.loads(path.read_text())
    if data["sources"] != version:
        raise ValueError("Wrong probe cache")
    return data["corpora"]


def run(args):
    rows, frames, teacher = aligned()
    include = np.flatnonzero([args.test or r["split"] != "test" for r in rows])
    selected = [rows[i] for i in include]
    directory = WORK / "frozen"
    directory.mkdir(exist_ok=True)
    check = json.loads(Path("experiments/encoder_v6/basecheck.json").read_text())
    v5 = ROOT / "causal_affect.npz"
    if check["checkpoint"] != digest(V5) or check["affect"]["cache_sha256"] != digest(v5):
        raise ValueError("Recheck the v5 cache")
    with np.load(v5) as data:
        vectors = data["x"][include]
    sources = {"v5": digest(V5), "emotion2vec_base": WEIGHTS}
    inputs = {
        "v5": check["affect"]["cache_sha256"], "emotion2vec_base": digest(ROOT / "affect.npz"),
        "student": digest(CACHE / "affect_x20_f16.npy"),
    }
    results = {
        "v5": cached(directory, [sources["v5"], inputs["v5"]], selected, lambda: vectors, args.test),
        "emotion2vec_base": cached(directory, [WEIGHTS, inputs["emotion2vec_base"]], selected,
                                   lambda: teacher[include], args.test),
    }
    for path in args.models:
        name = path.parent.name
        if name in results:
            raise ValueError("Duplicate encoder name")
        sources[name] = digest(path)
        results[name] = cached(directory, [sources[name], inputs["student"]], selected,
                               lambda p=path: means(p, rows, frames, include), args.test)
        print(name, *(round(r["metrics"]["WA"], 4) for r in results[name].values()), flush=True)
    split = "test" if args.test else "validation"
    summary = {"split": split, "pooling": "mean", "selection": "validation_log_loss", "encoders": sources, "inputs": inputs}
    for corpus in ("cremad", "ravdess"):
        part = [r for r in selected if r["split"] == split and r["corpus"] == corpus]
        labels = np.array([r["label_idx"] for r in part])
        hits = {k: (np.asarray(v[corpus]["pred"]) == labels).astype(float) for k, v in results.items()}
        table, draws = bootstrap(part, hits)
        for name, values in results.items():
            row = table["models"][name]
            row.update(values[corpus]["metrics"])
            for other in ("v5", "emotion2vec_base"):
                if name != other:
                    contrast(table, draws, name, other)
        summary[corpus] = table
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("models", type=Path, nargs="+")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--test", action="store_true")
    torch.set_num_threads(1)
    run(cli.parse_args())
