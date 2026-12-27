import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts.v6_cache import digest
from scripts.v6_final import REPORTS, WORK, read

DESIGN = REPORTS / "vab_protocol.json"
SPEC = read(DESIGN)
ROOT = WORK / "vab"
MANIFEST = ROOT / "manifest.json"
SCORES = ROOT / "scores"
REPO = SPEC["url"]
SUPPORT = (
    "LICENSE",
    "data/metadata.jsonl",
    "data/predictions.csv",
    "data/leaderboard-summary.csv",
)


def matches(spec, blob):
    if len(blob) != spec["size"]:
        return False
    if "lfs" in spec:
        return hashlib.sha256(blob).hexdigest() == spec["lfs"]["sha256"]
    actual = hashlib.sha1(b"blob %d\0" % len(blob) + blob, usedforsecurity=False)
    return actual.hexdigest() == spec["blobId"]


def inventory(manifest):
    if manifest["sha"] != SPEC["revision"]:
        raise ValueError("Wrong dataset revision")
    files = {}
    for record in manifest["siblings"]:
        name = record["rfilename"]
        if name not in SUPPORT and not re.fullmatch(r"audio/[a-zA-Z0-9_-]+\.wav", name):
            continue
        if name in files:
            raise ValueError("Duplicate clip")
        files[name] = record
    if len(files) != len(SUPPORT) + SPEC["clips"] or not files.keys() >= set(SUPPORT):
        raise ValueError("Incomplete manifest")
    return files


def fetch(name, spec):
    import requests

    target = ROOT / name
    if target.exists() and matches(spec, target.read_bytes()):
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(3):
        try:
            url = f"{REPO}/resolve/{SPEC['revision']}/{name}"
            resp = requests.get(
                url, params={"download": "true"} if attempt else {}, timeout=(5, 22)
            )
            resp.raise_for_status()
            if not matches(spec, resp.content):
                raise OSError(f"Corrupt response {name}")
            temp = target.with_suffix(target.suffix + ".partial")
            temp.write_bytes(resp.content)
            temp.replace(target)
            return
        except OSError as err:
            if attempt == 2:
                raise OSError(f"Could not fetch {name}") from err


def prepare():
    import requests

    ROOT.mkdir(parents=True, exist_ok=True)
    if not MANIFEST.exists():
        repo = REPO.replace("/datasets/", "/api/datasets/")
        meta = requests.get(
            f"{repo}/revision/{SPEC['revision']}?blobs=true", timeout=(5, 20)
        )
        meta.raise_for_status()
        inventory(meta.json())
        MANIFEST.write_bytes(meta.content)
    files = inventory(read(MANIFEST))
    for name in SUPPORT:
        fetch(name, files.pop(name))
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(fetch, name, files[name]) for name in sorted(files)]
        for i, f in enumerate(jobs, 1):
            f.result()
            if i % 20 == 0:
                print(i, "verified", flush=True)


def restrict(labels, values):
    values = np.asarray(values, dtype=float)
    if (
        len(set(labels)) != len(labels)
        or values.ndim != 2
        or values.shape[1] != len(labels)
    ):
        raise ValueError("Incorrect output classes")
    sub = values[:, [labels.index(x) for x in SPEC["classes"]]]
    total = sub.sum(1, keepdims=True)
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(total <= 0):
        raise ValueError("Invalid class weights")
    return sub / total


def combine(values, sizes):
    if len(values) != len(sizes) or min(sizes) <= 0:
        raise ValueError("Incomplete windows")
    return np.average(values, axis=0, weights=sizes)


def labels(rows, ids, *, per_class=SPEC["per_class"]):
    lookup = {row["audio_id"]: row["required_emotion"] for row in rows}
    if len(set(ids)) != len(ids) or len(lookup) != len(rows) or set(lookup) != set(ids):
        raise ValueError("Missing or duplicate audio")
    target = np.array([SPEC["classes"].index(lookup[k]) for k in ids])
    if per_class is not None and not np.all(
        np.bincount(target, minlength=len(SPEC["classes"])) == per_class
    ):
        raise ValueError("Incomplete classes")
    return target


def verify_files():
    files = inventory(read(MANIFEST))
    for name in SUPPORT:
        if not matches(files[name], (ROOT / name).read_bytes()):
            raise ValueError("Modified benchmark files")
    return {
        Path(name).stem: files[name] for name in sorted(files) if name not in SUPPORT
    }


def systems():
    from scripts.v6_final import LOCK, REFERENCE, check

    for path, sha in SPEC["source"].items():
        if digest(Path(path)) != sha:
            raise ValueError(f"Changed inference source {path}")
    decision = check()
    if decision["family"] in ("v5", "labels_medium"):
        raise ValueError("Unexpected baseline identity")
    expected = {"v5": read(REFERENCE)["v5"]}
    expected.update(
        {name: row["sha256"] for name, row in decision["checkpoints"].items()}
    )
    if not set(SPEC["controls"][2:]) <= set(expected):
        raise ValueError("Missing frozen controls")
    return decision, expected, digest(LOCK)


def continuous_frames(padded, block):
    from adaptive_s2s.causal_prosody import extract_causal_frames
    from adaptive_s2s.delivery_model import SAMPLES

    if not len(padded) or len(padded) % SAMPLES or block < 1:
        raise ValueError("Expected full acoustic ticks")
    width = block * SAMPLES
    parts = []
    state = None
    for start in range(0, len(padded), width):
        x, _, state = extract_causal_frames(padded[start : start + width], state)
        parts.append(x)
    return np.concatenate(parts)


def inferencer(name, locked):
    import soundfile as sf
    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.causal_prosody import (
        AFFECT_LABELS,
        load_causal_student,
    )
    from adaptive_s2s.delivery_model import RATE, SAMPLES

    if name == "v5":
        model, q, identity = load_causal_student()
        model.eval()
        if identity != read(REPORTS / "reference.json")["v5"]:
            raise ValueError("Wrong live v5")
        bias = torch.tensor(q.affect_logit_bias or (0,) * len(AFFECT_LABELS))

        def predict(x):
            z = model.encode_ticks(x)
            logits = model.affect_head.forward_spans(
                z, torch.ones(z.shape[:2], dtype=torch.bool)
            )[0]
            return torch.stack(
                (logits[0] / max(q.affect_temperature, 0.1) + bias, logits[0])
            ).softmax(-1)
    else:
        runtime = AffectRuntime.load(Path(locked["checkpoints"][name]["path"]))
        if runtime.stem is not None:
            raise ValueError("Unexpected additional waveform features")

        def predict(x):
            hidden = runtime.model.encode(x)[0]
            mask = torch.ones(hidden.shape[:2], dtype=torch.bool)
            z = runtime.model.pool(hidden, mask)
            actor = runtime.model.head(z)
            live = runtime.probabilities(hidden, mask)
            return torch.stack((live[0], actor[0].softmax(-1)))

    def classify(pcm):
        padded = np.pad(pcm, (0, (-len(pcm)) % SAMPLES))
        x = continuous_frames(padded, 48)
        scores = predict(torch.from_numpy(x).unsqueeze(0))
        return restrict(AFFECT_LABELS, scores.numpy())

    @torch.inference_mode()
    def predict_file(path):
        pcm, rate = sf.read(path, dtype="float32")
        if rate != RATE or pcm.ndim != 1 or not pcm.size or not np.isfinite(pcm).all():
            raise ValueError("Invalid recording")
        main = classify(pcm)
        width = SPEC["secondary"]["independent_windows_ticks"] * SAMPLES
        pieces = [pcm[i : i + width] for i in range(0, len(pcm), width)]
        independent = combine(
            [classify(chunk) for chunk in pieces], list(map(len, pieces))
        )
        return np.stack((main, independent))

    return predict_file


def stored(path, tag):
    with np.load(path, allow_pickle=False) as record:
        if str(record["tag"]) != tag:
            raise ValueError("Outdated predictions")
        probs = record["probs"]
        if (
            probs.shape != (2, 2, len(SPEC["classes"]))
            or not np.isfinite(probs).all()
            or np.any(probs < 0)
            or not np.allclose(probs.sum(axis=-1), 1)
        ):
            raise ValueError("Invalid saved probabilities")
        return probs


def recordings(name, files, sha, freeze):
    source = digest(Path(__file__))
    prefix = f"{freeze}:{digest(DESIGN)}:{digest(MANIFEST)}:{source}:{sha}"
    for uid, item in files.items():
        filename = ROOT / item["rfilename"]
        wav_sha = item["lfs"]["sha256"]
        if digest(filename) != wav_sha:
            raise ValueError(f"Changed speech file {uid}")
        yield filename, SCORES / name / (uid + ".npz"), f"{prefix}:{uid}:{wav_sha}"


def infer(name):
    import torch

    torch.set_num_threads(1)
    decision, expected, freeze = systems()
    if name not in expected:
        raise ValueError(f"Select from {list(expected)}")
    run = inferencer(name, decision)
    files = verify_files()
    (SCORES / name).mkdir(parents=True, exist_ok=True)
    for i, (audio, dest, tag) in enumerate(
        recordings(name, files, expected[name], freeze), 1
    ):
        if not dest.exists():
            temp = dest.with_suffix(".partial.npz")
            np.savez(temp, probs=run(audio), tag=tag)
            stored(temp, tag)
            temp.replace(dest)
        else:
            stored(dest, tag)
        if i % 20 == 0:
            print(name, i, flush=True)


def observed(ids):
    import csv

    rows = [
        json.loads(line)
        for line in (ROOT / SUPPORT[1]).read_text().splitlines()
        if line
    ]
    truth = labels(rows, ids)
    totals = {}
    with (ROOT / SUPPORT[3]).open() as file:
        for record in csv.DictReader(file):
            totals[record["model_name"]] = record
    preds = {name: {} for name in totals}
    with (ROOT / SUPPORT[2]).open() as file:
        for row in csv.DictReader(file):
            group = preds[row["model_name"]]
            uid = row["audio_id"]
            if uid in group:
                raise ValueError("Duplicate published prediction")
            group[uid] = row
    out = {}
    for name, group in preds.items():
        if set(group) != set(ids) or not np.array_equal(
            labels(list(group.values()), ids), truth
        ):
            raise ValueError("Mismatched published sample")
        observed = []
        for pos, uid in enumerate(ids):
            row = group[uid]
            if row["error"]:
                if row["mapped_label"] or row["correct"]:
                    raise ValueError("Scored an error")
                observed.append(-1)
                continue
            result = SPEC["classes"].index(row["mapped_label"])
            if str(bool(result == truth[pos])).lower() != row["correct"]:
                raise ValueError("Inconsistent published prediction")
            observed.append(result)
        pred = np.array(observed)
        counts = (len(ids), int((pred >= 0).sum()), int((pred == truth).sum()))
        if counts != tuple(
            int(totals[name][k]) for k in ("total", "scored", "correct")
        ):
            raise ValueError("Incorrect published totals")
        out[name] = pred
    return truth, out


def summary(truth, pred, primary, config):
    if truth.shape != pred.shape or truth.shape != primary.shape or (primary < 0).any():
        raise ValueError("Expected complete primary predictions and paired IDs")
    score = pred >= 0
    truth, pred, primary = truth[score], pred[score], primary[score]
    correct = (truth == pred).astype(float)
    d = (truth == primary) - correct
    rng = np.random.default_rng(config["seed"])
    draws = np.zeros((config["draws"], 2))
    recall = {}
    for j, label in enumerate(SPEC["classes"]):
        indices = np.flatnonzero(truth == j)
        if not len(indices):
            raise ValueError("Missing class")
        sample = rng.choice(indices, size=(len(draws), len(indices)))
        draws[:, 0] += correct[sample].sum(1)
        draws[:, 1] += d[sample].sum(1)
        recall[label] = float(correct[indices].mean())
    ci = np.quantile(draws / len(truth), (0.025, 0.975), axis=0)
    return {
        "scored": len(pred),
        "correct": int(correct.sum()),
        "accuracy": float(correct.mean()),
        "ci95": ci[:, 0].tolist(),
        "recall": recall,
        "agree_primary": float((primary == pred).mean()),
        "primary_minus_arm": float(d.mean()),
        "paired95": ci[:, 1].tolist(),
        "wins": int((d > 0).sum()),
        "losses": int((d < 0).sum()),
    }


def score():
    import datetime

    files = verify_files()
    selection, models, freeze = systems()
    estimates = {}
    checksums = {}
    for name, sha in models.items():
        rows = list(recordings(name, files, sha, freeze))
        probs = np.stack([stored(path, tag) for _, path, tag in rows])
        checksums[name] = hashlib.sha256(probs.tobytes()).hexdigest()
        for i, window in enumerate(("full", "windows")):
            for j, head in enumerate(("live", "raw")):
                estimates[f"{name}_{head}_{window}"] = probs[:, i, j, :].argmax(1)
    truth, published = observed(list(files))
    key = selection["family"] + "_live_full"
    primary = estimates[key]

    def evaluate(records):
        return {
            k: summary(truth, pred, primary, SPEC["bootstrap"])
            for k, pred in records.items()
        }

    return {
        "design": digest(DESIGN),
        "source": digest(Path(__file__)),
        "manifest": digest(MANIFEST),
        "selection": freeze,
        "primary": key,
        "clips": len(truth),
        "date_utc": str(datetime.datetime.now(datetime.UTC).date()),
        "revision": SPEC["revision"],
        "parameters": "vab_protocol.json",
        "speaker_ids_available": False,
        "utterance_only_intervals": True,
        "models": models,
        "scores": checksums,
        "local": evaluate(estimates),
        "published": evaluate(published),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("prepare", "audit", "infer", "score"))
    p.add_argument("--arm")
    p.add_argument("--out", type=Path, default=ROOT / "results.json")
    args = p.parse_args()
    if args.mode == "prepare":
        prepare()
    elif args.mode == "audit":
        files = verify_files()
        y, baselines = observed(list(files))
        print(
            "clips",
            len(y),
            "published",
            len(baselines),
            "scored",
            sum((r >= 0).sum() for r in baselines.values()),
        )
    elif args.mode == "infer":
        if not args.arm:
            p.error("Choose one frozen encoder")
        infer(args.arm)
    else:
        report = score()
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(report["primary"], report["local"][report["primary"]])
