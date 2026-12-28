import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts import v6_innovation_bank as bank
from scripts import v6_language_fit as fit
from scripts import v6_language_score as metrics
from scripts import v6_surrey as data
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

FEATURES = data.PROTOCOL.with_name("surrey_features.json")
ARMS = data.PLAN["arms"]
N = data.PLAN["rows"]
REPEATS = range(len(data.PLAN["seeds"]))
SAMPLE_SIZE = bank.language.RATE


def store_once(path, meta, factory):
    if cached(path, meta):
        return False
    if path.exists() or path.with_suffix(".json").exists():
        raise ValueError(f"Changed inputs or incomplete pass at {path}")
    save(path, meta, factory())
    return True


def wave_receipt(values, n):
    if len(values) != n or any(
        x.dtype != np.float32 or x.ndim != 1 or len(x) < 1280 or not np.isfinite(x).all()
        for x in values
    ):
        raise ValueError("Invalid PCM inventory")
    hashes = [hashlib.sha256(x.astype("<f4", copy=False).tobytes()).digest() for x in values]
    if len(set(hashes)) != n:
        raise ValueError("Duplicate normalized wave")
    return {"samples": list(map(len, values)), "pcm": hashlib.sha256(b"".join(hashes)).hexdigest()}


def speech():
    import pyarrow.parquet as pq

    values = {}
    for batch in pq.ParquetFile(data.source()).iter_batches(
        batch_size=16, columns=["file", "emotion", "audio"], use_threads=False
    ):
        for item in batch.to_pylist():
            key = data.identify(item)
            if key in values:
                raise ValueError("Duplicate spoken line")
            values[key] = bank.panel.decode(item)
    if sorted(values) != data.expected():
        raise ValueError("Missing actor or script")
    return [values[k] for k in sorted(values)]


def audit(arm, item, samples):
    if arm not in ARMS or set(item) != {"parity", "states", "lengths"}:
        raise ValueError("Invalid feature bank")
    n = np.array(samples)
    expected = (
        (n - 400) // 320 + 1 if arm == bank.TEACHER else n // 1280 * (4 if arm == bank.RAW else 1)
    )
    lengths, x, parity = item["lengths"], item["states"], item["parity"]
    if (
        lengths.dtype.kind not in "iu"
        or not np.array_equal(lengths, expected)
        or not len(n)
        or min(n) < 1280
        or x.shape != (int(expected.sum()), bank.WIDTH[arm])
        or x.dtype != np.float16
        or not np.isfinite(x).all()
        or parity.shape != ()
        or not 0 <= float(parity) <= data.PLAN["representation"]["max_causal_disagreement"]
    ):
        raise ValueError("Invalid frame coverage or streaming parity")
    return {"rows": len(n), "frames": len(x), "width": x.shape[1], "parity": float(parity)}


def source_info():
    if (
        committed(data.PROTOCOL) != data.PLAN
        or fit.RECIPE != data.PLAN["head"]
        or SAMPLE_SIZE != 16000
    ):
        raise ValueError("Unregistered readout or sampling rate")
    return {
        "plan": digest(data.PROTOCOL),
        "training": digest(bank.job.LOCK),
        "resolution": digest(bank.previous.job.LOCK),
        "code": {
            p.name: digest(p)
            for p in map(
                Path,
                (
                    __file__,
                    data.__file__,
                    data.previous.__file__,
                    data.previous.PLAN,
                    bank.__file__,
                    bank.panel.__file__,
                    bank.seal.__file__,
                    bank.previous.__file__,
                    bank.language.__file__,
                    fit.__file__,
                    metrics.__file__,
                    "src/adaptive_s2s/causal_prosody.py",
                    "src/adaptive_s2s/innovation.py",
                    "src/adaptive_s2s/resolution.py",
                    "scripts/e2v_features.py",
                ),
            )
        },
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }


def feature(arm):
    if arm not in ARMS:
        raise ValueError("Unregistered encoder")
    return data.ROOT / "features" / (arm + ".npz")


def inputs(arm):
    stamp = source_info() | {"arm": arm}
    if arm == bank.TEACHER:
        expected = bank.language.data.SPEC["models"][arm]
        if digest(bank.language.TEACHER) != expected:
            raise ValueError("Teacher weights changed")
        stamp.update(
            teacher=expected, config=digest(bank.language.TEACHER.with_name("config.yaml"))
        )
    if arm != bank.RAW:
        stamp["source"] = digest(feature(bank.RAW))
        stamp["origin"] = digest(feature(bank.RAW).with_suffix(".json"))
    return stamp


def raw_info():
    path = feature(bank.RAW)
    source = json.loads(path.with_suffix(".json").read_bytes())["inputs"]["waves"]
    if not cached(path, inputs(bank.RAW) | {"waves": source}) or len(source["samples"]) != N:
        raise ValueError("Unverified acoustic frames")
    return source


def evaluate(arm, waves):
    if arm == bank.RAW:
        item = bank.language.acoustics(waves)
        return {**item, "parity": np.array(0.0)}
    if arm == bank.TEACHER:
        item = bank.language.teacher_states(bank.language.model_fn(arm), waves)
        return {**item, "parity": np.array(0.0)}
    with np.load(feature(bank.RAW), allow_pickle=False) as src:
        x, n, delta = bank.causal(bank.network(arm), src["states"], src["lengths"])
    return {"states": x, "lengths": n, "parity": np.array(delta)}


@torch.inference_mode()
def extract(arm):
    data.checked()
    bank.seal.sealed()
    path = feature(arm)
    meta = inputs(arm)
    waves = speech() if arm in (bank.RAW, bank.TEACHER) else None
    if arm == bank.RAW:
        source = wave_receipt(waves, N)
        meta["waves"] = source
    else:
        source = raw_info()
        if waves is not None and wave_receipt(waves, N) != source:
            raise ValueError("Teacher input does not match causal inputs")

    def compute():
        obj = evaluate(arm, waves)
        audit(arm, obj, source["samples"])
        return obj

    store_once(path, meta, compute)
    with np.load(path, allow_pickle=False) as f:
        return audit(arm, f, source["samples"])


def split_id(cuts):
    return hashlib.sha256(
        json.dumps([[i.tolist() for i in group] for group in cuts]).encode()
    ).hexdigest()


def feature_manifest():
    keys, counts = data.checked()
    bank.seal.sealed()
    source = raw_info()
    features = {}
    for arm in ARMS:
        path = feature(arm)
        if arm != bank.RAW and not cached(path, inputs(arm)):
            raise ValueError("Changed frame bank")
        with np.load(path, allow_pickle=False) as f:
            features[arm] = audit(arm, f, source["samples"]) | {
                "sha": digest(path),
                "marker": digest(path.with_suffix(".json")),
            }
    splits = {
        mode: [split_id(data.cuts(keys, mode, i)) for i in REPEATS]
        for mode in data.PLAN["protocols"]
    }
    return source_info() | {
        "inventory": counts,
        "seconds": sum(source["samples"]) / SAMPLE_SIZE,
        "pcm": source["pcm"],
        "features": features,
        "splits": splits,
    }


def check_predictions(payload, cuts):
    if (
        set(payload) != {"held", "fit", "probs"}
        or payload["held"].dtype.kind not in "iu"
        or payload["fit"].dtype.kind not in "iu"
        or payload["probs"].dtype.kind != "f"
        or not np.array_equal(np.sort(payload["held"]), np.arange(N))
    ):
        raise ValueError("Incomplete or unregistered predictions")
    metrics.check(payload, cuts, len(data.CLASSES))


def predict(path, keys, mode, repeat):
    x = fit.load_frames(path)
    if len(x.segments) != len(keys):
        raise ValueError("Feature order changed")
    labels = torch.tensor([k.label for k in keys])
    torch.manual_seed(fit.RECIPE["init"])
    rng = torch.Generator().manual_seed(fit.RECIPE["init"])
    held, records, probs = [], [], []
    cuts = list(data.cuts(keys, mode, repeat))
    for group in cuts:
        epoch, correct, p = fit.train(x, labels, group, len(data.CLASSES), rng)
        records.append([epoch, correct, len(group[1]), len(group[2])])
        probs.append(p.numpy())
        held.append(group[2])
    item = {"held": np.concatenate(held), "fit": np.array(records), "probs": np.concatenate(probs)}
    check_predictions(item, cuts)
    return item


def schedule(arm, lock):
    keys = data.expected()
    path = feature(arm)
    if lock["features"][arm]["sha"] != digest(path) or any(
        lock[k] != v for k, v in source_info().items()
    ):
        raise ValueError("Changed features or reader")
    root = data.ROOT / "predictions" / arm
    for mode in data.PLAN["protocols"]:
        for i in REPEATS:
            cuts = list(data.cuts(keys, mode, i))
            if split_id(cuts) != lock["splits"][mode][i]:
                raise ValueError("Split drift")
            yield (
                root / f"{mode}-{i}.npz",
                {"lock": digest(FEATURES), "arm": arm, "mode": mode, "repeat": i},
                cuts,
            )


def train(arm, seconds):
    start = time.monotonic()
    lock = committed(FEATURES)
    for path, stamp, cuts in schedule(arm, lock):
        if time.monotonic() - start > seconds:
            print("Paused", arm, path.stem, flush=True)
            return
        store_once(
            path,
            stamp,
            lambda s=stamp: predict(feature(arm), data.expected(), s["mode"], s["repeat"]),
        )
        with np.load(path, allow_pickle=False) as saved:
            check_predictions(saved, cuts)
        print(arm, path.stem, round(time.monotonic() - start, 2), flush=True)


def ledger():
    lock = committed(FEATURES)
    if lock != feature_manifest():
        raise ValueError("Feature manifest drift")
    records = {}
    for arm in ARMS:
        for path, stamp, cuts in schedule(arm, lock):
            if not cached(path, stamp):
                raise ValueError("Missing prediction or unexpected input")
            with np.load(path, allow_pickle=False) as saved:
                check_predictions(saved, cuts)
                records[f"{arm}/{path.stem}"] = {"sha": digest(path), "rows": len(saved["held"])}
    return {
        "features": digest(FEATURES),
        "rows": sum(r["rows"] for r in records.values()),
        "files": records,
    }


def verified():
    result = committed(data.LOCK)
    if result != ledger():
        raise ValueError("Prediction archive drift")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("extract", "freeze", "train", "seal", "verify"))
    parser.add_argument("arm", choices=ARMS, nargs="?")
    parser.add_argument("--seconds", type=int, default=1800)
    args = parser.parse_args()
    if (args.action in ("train", "extract")) != (args.arm is not None) or args.seconds < 1:
        parser.error("Expected exactly one arm for extract or train")
    torch.set_num_threads(1)
    if args.action == "extract":
        print(args.arm, extract(args.arm))
    elif args.action == "freeze":
        result = feature_manifest()
        write_once(FEATURES, result)
        print(result["inventory"], result["seconds"], digest(FEATURES))
    elif args.action == "train":
        train(args.arm, args.seconds)
    else:
        if args.action == "seal":
            result = ledger()
            write_once(data.LOCK, result)
        else:
            result = verified()
        print(result["rows"], len(result["files"]), digest(data.LOCK))


if __name__ == "__main__":
    main()
