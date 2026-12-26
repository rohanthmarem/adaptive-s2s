import argparse
import hashlib
import io
import json
import re
import shutil
import tarfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path("out/encoder_v6")
ROOT = BASE / "pragsim"
PROTOCOL = Path("experiments/encoder_v6/pragsim_protocol.json")
CFG = json.loads(PROTOCOL.read_text())


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def archive(name, fetch=False):
    path = ROOT / name
    if fetch and not path.exists():
        tmp = path.with_suffix(".partial")
        with urllib.request.urlopen(CFG["mirror"] + name, timeout=20) as source, tmp.open("wb") as f:
            shutil.copyfileobj(source, f)
        if sha(tmp) != CFG["archives"][name]:
            raise ValueError("Unexpected archive")
        tmp.replace(path)
    if sha(path) != CFG["archives"][name]:
        raise ValueError("Unexpected PragSim release")
    return path


def sheets(name):
    from openpyxl import load_workbook

    with tarfile.open(archive(name)) as data:
        for member in data:
            if not member.isfile() or not member.name.endswith(".xlsx"):
                continue
            book = load_workbook(io.BytesIO(data.extractfile(member).read()), read_only=True, data_only=True)
            yield Path(member.name).stem, list(book.active.values)[2:]
            book.close()


def panel():
    sources, rows = {}, []
    for name, data in sheets("metadata.tgz"):
        if "source-conversations" in name:
            for entry in data:
                if entry[0]:
                    prefix = entry[0].strip()
                    if prefix.startswith(("MMT", "PS", "WG")):
                        prefix = re.sub(r"_\d+$", "", prefix)
                    sources[prefix] = name[:2] + "/" + entry[1].strip()
    for name, data in sheets("judgment-data.tgz"):
        lang = name[:2]
        session = "EN" + name[-1] if lang == "EN" else "ES"
        removed = 0
        for record in data:
            seed = record[2].strip()
            view = record[3].strip().lstrip("_")
            if not view.startswith("M"):
                removed += 1
                continue
            if not re.fullmatch(r"M[1-6][a-z]_.+\.wav", view) or view[4:] != seed:
                raise ValueError("Mismatched source and reading")
            raw = np.asarray(record[4:], dtype=float)
            if len(raw) != {"EN1": 9, "EN2": 8, "ES": 6}[session] or not np.all((1 <= raw) & (raw <= 5)):
                raise ValueError("Incomplete listener votes")
            rows.append({"seed": f"{lang}-seeds/{seed}", "other": f"{lang}-reenactments/_{view}",
                             "group": sources[seed.rsplit("_", 1)[0]], "session": session,
                             "reader": view[2], "method": int(view[1]), "rating": float(raw.mean()), "judges": len(raw)})
        if removed != CFG["drop_child_stimuli_per_session"]:
            raise ValueError("Changed adult subset")
    if Counter(r["session"] for r in rows) != CFG["retained"] or len({r["other"] for r in rows}) != len(rows):
        raise ValueError("Unexpected stimulus count or repeated reading")
    return rows


def pairs(rows):
    source, partner = CFG["matched"]["methods"]
    grouped = defaultdict(dict)
    for i, r in enumerate(rows):
        key = tuple(r[part] for part in CFG["matched"]["key"])
        if r["method"] in grouped[key]:
            raise ValueError("Duplicate method")
        grouped[key][r["method"]] = i
    return [(d[source], d[partner]) for d in grouped.values() if source in d and partner in d
            and abs(rows[d[source]]["rating"] - rows[d[partner]]["rating"]) > 1e-8]


def permute(sessions, seeds):
    rng = np.random.default_rng(CFG["seed"])
    order = np.empty(len(seeds), dtype=int)
    for session in np.unique(sessions):
        ids = np.flatnonzero(sessions == session)
        keys, inverse, counts = np.unique(seeds[ids], return_inverse=True, return_counts=True)
        if len(keys) < 2 or 2 * counts.max() > len(ids):
            raise ValueError("No within-session derangement")
        idx = ids[np.argsort(rng.permutation(len(keys))[inverse], kind="stable")]
        order[idx] = np.roll(idx, int(rng.integers(counts.max(), len(idx) - counts.max() + 1)))
    return order


def summarize(x):
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid frame matrix")
    counts = np.minimum(4, len(x) - np.arange(0, len(x), 4))
    chunks = np.add.reduceat(x, np.arange(0, len(x), 4), axis=0) / counts[:, None]
    return np.stack((x.mean(0), x.std(0), x[:4].mean(0), x[-4:].mean(0), chunks.mean(0)))


def transfer(deltas, train, target, groups):
    out = np.full(len(groups), np.nan)
    for held in np.unique(groups[~train]):
        fit = train & (groups != held)
        predict = ~train & (groups == held)
        x = deltas[fit]
        mean, sd = x.mean(0), x.std(0).clip(1e-6)
        x = (x - mean) / sd
        test = (deltas[predict] - mean) / sd
        y = target[fit]
        dual = np.linalg.solve((x @ x.T) / x.shape[1] + CFG["fits"]["ridge"] * np.eye(len(y)), y - y.mean())
        out[predict] = y.mean() + (test @ x.T) @ dual / x.shape[1]
    return out


def correlations(y, systems, groups, reference):
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    systems = np.asarray(systems, dtype=float)
    if not np.isfinite(systems).all() or not np.isfinite(y).all() or len(y) != len(groups):
        raise ValueError("Missing similarity judgments")
    groups, inverse = np.unique(groups, return_inverse=True)
    membership = np.eye(len(groups))[inverse].T
    draws = np.random.default_rng(CFG["seed"]).multinomial(len(groups), np.full(len(groups), 1 / len(groups)),
                                                          size=CFG["draws"])
    weights = np.vstack([np.ones(len(groups)), draws])
    factors = weights / (weights @ membership.sum(1, keepdims=True))

    def aggregate(x):
        return factors @ (membership @ x)

    a, b = aggregate(y), aggregate(systems)
    cov = aggregate(y * systems) - a * b
    var = (aggregate(y ** 2) - a ** 2) * (aggregate(systems ** 2) - b ** 2)
    if np.any(var[0] <= 1e-15):
        raise ValueError("Degenerate similarity score")
    values = cov / np.sqrt(np.where(var > 1e-15, var, np.nan))
    valid = values[1:][np.isfinite(values[1:]).all(1)]
    if len(valid) < CFG["draws"] * .9:
        raise ValueError("Too few non-degenerate draws")
    limits = np.quantile(valid, [.025, .975], axis=0)
    changes = np.quantile(valid - valid[:, [reference]], [.025, .975], axis=0)
    return [{"pearson": float(r), "ci95": limits[:, i].tolist(), "vs_v5": float(r - values[0, reference]),
                 "vs_v5_ci95": changes[:, i].tolist(), "valid_draws": len(valid)} for i, r in enumerate(values[0])]


def cosine(a, b):
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    if (norm <= 0).any():
        raise ValueError("Zero embedding")
    return (a * b).sum(1) / norm


def clips(rows):
    return sorted({r[k] for r in rows for k in ("seed", "other")})


def prepare(rows):
    import soundfile as sf
    import soxr

    from adaptive_s2s.causal_prosody import extract_causal_frames

    wanted = set(clips(rows))
    durations, frames = {}, {}
    for name in CFG["archives"]:
        if not name.startswith(("EN-", "ES-")):
            continue
        with tarfile.open(archive(name)) as tar:
            for entry in tar:
                key = entry.name
                if not entry.isfile() or key not in wanted:
                    continue
                if key in frames:
                    raise ValueError("Duplicate source audio")
                wave, rate = sf.read(io.BytesIO(tar.extractfile(entry).read()), dtype="float32", always_2d=True)
                durations[key] = len(wave) / rate
                mono = soxr.resample(wave.mean(1), rate, CFG["sample_rate"])
                steps = len(mono) // CFG["step"]
                if not steps:
                    raise ValueError("Audio shorter than one tick")
                frames[key] = extract_causal_frames(mono[:steps * CFG["step"]])[0]
    if set(frames) != wanted:
        raise ValueError("Missing adult stimuli")
    keys = sorted(frames)
    np.savez(ROOT / "inputs.npz", ids=keys, seconds=[durations[k] for k in keys],
             lengths=[len(frames[k]) for k in keys], frames=np.concatenate([frames[k] for k in keys]),
             protocol=sha(PROTOCOL), frontend=sha(Path("src/adaptive_s2s/causal_prosody.py")))
    print(len(keys), len(rows), sum(r["judges"] for r in rows), round(sum(durations.values()), 2), len(pairs(rows)))


def embedding(model, path, arrays):
    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.causal_prosody import load_causal_student

    cached = ROOT / f"{model}.npz"
    identity = [sha(Path(__file__)), sha(path), sha(ROOT / "inputs.npz")]
    if not cached.exists():
        encode = load_causal_student(path)[0].eval().encode_ticks if model == "v5" else AffectRuntime.load(path).model.encode
        output = []
        with torch.inference_mode():
            for arr in arrays:
                vector = encode(torch.from_numpy(arr)[None])
                if model != "v5":
                    vector = vector[0]
                output.append(summarize(vector[0].numpy()))
        np.savez(cached, data=np.stack(output), identity=identity)
    with np.load(cached) as data:
        if data["identity"].tolist() != identity or len(data["data"]) != len(arrays):
            raise ValueError(f"Stale {model} cache")
        return data["data"]


def models(rows, paths):
    from adaptive_s2s.causal_prosody import DEFAULT_CAUSAL_MODEL

    manifest = dict(paths)
    if len(manifest) != len(paths) or not manifest.keys() <= set(CFG["encoders"]):
        raise ValueError("Undeclared system")
    with np.load(ROOT / "inputs.npz") as data:
        keys = data["ids"].tolist()
        if (keys != clips(rows) or str(data["protocol"]) != sha(PROTOCOL)
                or str(data["frontend"]) != sha(Path("src/adaptive_s2s/causal_prosody.py"))):
            raise ValueError("Unexpected evaluation inputs")
        index = {k: i for i, k in enumerate(keys)}
        a, b = (np.array([index[r[k]] for r in rows]) for k in ("seed", "other"))
        seconds = data["seconds"]
        frames = np.split(data["frames"], np.cumsum(data["lengths"])[:-1])
    sessions = np.array([r["session"] for r in rows])
    order = permute(sessions, a)
    train = sessions == CFG["fits"]["reference"]
    rating = np.array([r["rating"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    delta = abs(np.log(seconds[a]) - np.log(seconds[b]))
    scores = {"cosine": {"seconds": -abs(seconds[a] - seconds[b])}, "uniform": {}, "shuffled": {}, "fit": {}}
    weights = {}
    for name, path in (("frames", None), ("v5", DEFAULT_CAUSAL_MODEL), *paths):
        if path:
            features = embedding(name, Path(path), frames)
            weights[name] = sha(path)
        else:
            features = np.stack([summarize(x.reshape(-1, 4, x.shape[1]).mean(1)) for x in frames])
        scores["cosine"][name] = same = cosine(features[a, 0], features[b, 0])
        scores["uniform"][name] = cosine(features[a, 4], features[b, 4])
        scores["shuffled"][name] = cosine(features[a[order], 0], features[b, 0])
        d = abs(features[a, :4] - features[b, :4]).reshape(len(a), -1)
        scores["fit"][name] = transfer(np.column_stack((delta, same, d)), train, rating, groups)
        print(name, features.shape, flush=True)
    return scores, weights, sessions, groups, rating


def comparison(rows, scores, ratings):
    left, right = np.asarray(pairs(rows)).T
    votes = np.sign(ratings[left] - ratings[right])
    groups, ids = np.unique([rows[i]["group"] for i in left], return_inverse=True)
    reference = list(scores).index("v5")
    systems = np.column_stack(list(scores.values()))
    success = (1 + np.sign(systems[left] - systems[right]) * votes[:, None]) / 2
    counts = np.eye(len(groups))[ids].T
    sample = np.random.default_rng(CFG["seed"]).multinomial(len(groups), np.full(len(groups), 1 / len(groups)),
                                                         size=CFG["draws"])
    total = sample @ (counts @ success) / (sample @ counts.sum(1, keepdims=True))
    low, high = np.quantile(total, [.025, .975], axis=0)
    versus = np.quantile(total - total[:, [reference]], [.025, .975], axis=0)
    return {"sources": len(groups), "pairs": len(votes), "vote_for_imitation": int((votes > 0).sum()),
            "models": {name: {"accuracy": float(success[:, i].mean()), "ci95": [float(low[i]), float(high[i])],
                              "vs_v5_ci95": versus[:, i].tolist()} for i, name in enumerate(scores)}}


def evaluate(rows, paths):
    scores, weights, sessions, groups, y = models(rows, paths)
    report = {"protocol": sha(PROTOCOL), "code": sha(__file__), "encoders": weights, "pairs": len(pairs(rows)),
              "sessions": {}, "matched": {}, "clips": len(clips(rows)), "ratings": sum(r["judges"] for r in rows)}
    method = np.array([r["method"] for r in rows])
    for session in CFG["retained"]:
        mask = sessions == session
        total = report["sessions"][session] = {"n": int(mask.sum()), "sources": len(np.unique(groups[mask]))}
        for variant, table in scores.items():
            if variant == "fit" and session == CFG["fits"]["reference"]:
                continue
            selections = {"all": mask}
            if variant in ("cosine", "fit"):
                selections.update(human=mask & (method != 6), same_script=mask & np.isin(method, [1, 2, 5, 6]),
                                  different=mask & np.isin(method, [3, 4]))
            total[variant] = {}
            for key, use in selections.items():
                stats = correlations(y[use], np.column_stack(list(table.values()))[use], groups[use], list(table).index("v5"))
                total[variant][key] = {"n": int(use.sum()), "models": dict(zip(table, stats, strict=True))}
        print(session, {k: round(r["pearson"], 3) for k, r in total["cosine"]["all"]["models"].items()})
    for key, table in scores.items():
        if key != "fit":
            report["matched"][key] = comparison(rows, table, y)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--model", nargs=2, action="append", default=[])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.fetch:
        for file in CFG["archives"]:
            archive(file, True)
    data = panel()
    if args.prepare:
        prepare(data)
    if args.out:
        import torch

        torch.set_num_threads(1)
        result = evaluate(data, args.model)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
