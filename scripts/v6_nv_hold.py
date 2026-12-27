import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from scripts.run_v6_nv import GROWTH, SPEC, WORK, sources
from scripts.v6_cache import digest
from scripts.v6_nv_report import compare, development, labels

DEV = GROWTH.with_name("nv_dev.json")
LOCK = GROWTH.with_name("nv_selected.json")
RESULT = GROWTH.with_name("nv_hold.json")
PACK = WORK / "packs/hold"
SCORES = WORK / "hold_scores"


def selection(report):
    rows = report["all"]["arms"]
    if (
        report["phase"] != "dev"
        or report["supervision"] != "automatic"
        or report["protocol"] != digest(GROWTH)
        or report["primary"] != SPEC["evaluation"]["primary"]
        or rows.keys() != SPEC["arms"].keys()
        or not all(-1 <= item["score"] <= 1 for item in rows.values())
    ):
        raise ValueError("Expected the complete development comparison")
    entries = {}
    for name in rows:
        filename = name + ".pt"
        candidates = [
            {"job": job, "sha": data["outputs"][filename]}
            for job, data in report["studies"].items()
            if filename in data["outputs"]
        ]
        if len(candidates) != 1:
            raise ValueError("Missing or duplicate checkpoint")
        entries[name] = candidates[0]
    return {
        "selected": min(rows, key=lambda k: (-rows[k]["score"], k)),
        "criterion": SPEC["evaluation"]["selection"],
        "protocol": digest(GROWTH),
        "checkpoints": entries,
    }


def write_once(path, value):
    data = json.dumps(value, allow_nan=False, indent=2) + "\n"
    if path.exists():
        if json.loads(path.read_bytes()) != value:
            raise ValueError("Refusing to replace locked selection or scores")
        return
    with path.open("x") as stream:
        stream.write(data)


def locked(freeze=False):
    report = json.loads(DEV.read_bytes())
    if freeze and report != development(list(report["studies"])):
        raise ValueError("Published scores differ from replay")
    lock = {
        **selection(report),
        "report": digest(DEV),
        "program": digest(Path(__file__)),
    }
    if freeze:
        write_once(LOCK, lock)
    if json.loads(LOCK.read_bytes()) != lock:
        raise ValueError("Development lock mismatch")
    return report, lock


def load_scores(path, n, tags):
    with np.load(path, allow_pickle=False) as file:
        y = file["pred"]
        if (
            json.loads(file["tags"].tobytes()) != tags
            or y.shape != (n, 3)
            or not np.isfinite(y).all()
        ):
            raise ValueError("Changed prediction inputs")
        return y


def save_scores(path, pred, tags):
    tmp = path.with_suffix(".partial.npz")
    np.savez(
        tmp, pred=pred, tags=np.frombuffer(json.dumps(tags).encode(), dtype=np.uint8)
    )
    load_scores(tmp, len(pred), tags)
    tmp.replace(path)


def inputs():
    index = json.loads((PACK / "index.json").read_bytes())
    meta = json.loads(GROWTH.with_name("nv_index.json").read_bytes())["partitions"][
        "hold"
    ]
    dev = json.loads((WORK / "packs/dev/index.json").read_bytes())
    shards = index["shards"]
    if (
        index["phase"] != "hold"
        or index["inputs"] != dev["inputs"]
        or sum(s["clips"] for s in shards) != meta["clips"]
        or any(
            s["name"] != f"hold_{i:03}.npz" or digest(PACK / s["name"]) != s["sha"]
            for i, s in enumerate(shards)
        )
    ):
        raise ValueError("Invalid held set")
    return index, meta


def checkpoint(name, lock, report, folder):
    import torch

    from scripts.v6_nv_gpu import restore

    saved = lock["checkpoints"][name]
    path = WORK / "studies" / saved["job"] / (name + ".pt")
    if digest(path) != saved["sha"]:
        raise ValueError("Checkpoint changed")
    snap = torch.load(path, map_location="cpu", weights_only=True)
    if (
        snap["arm"] != name
        or snap["epoch"] != report["training"][name]["epoch"]
        or not torch.all(torch.isfinite(snap["center"]))
        or not torch.all(snap["scale"] > 0)
    ):
        raise ValueError("Bad checkpoint")
    return restore(snap, SPEC, folder, "cpu"), snap["center"], snap["scale"]


def records(name, index):
    for shard in index["shards"]:
        path = SCORES / name / shard["name"]
        yield shard, path, {"arm": name, "lock": digest(LOCK), "inputs": shard["sha"]}


def infer(name, report, lock, batch):
    import torch

    from scripts.v6_nv_gpu import Clips, estimate

    if batch <= 0:
        raise ValueError("Need positive batch")
    torch.set_num_threads(1)
    index, _ = inputs()
    (SCORES / name).mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as folder:
        for key, source in sources([name])[2].items():
            if key.endswith(".pt"):
                (Path(folder) / key).symlink_to(source.resolve())
        model, center, scale = checkpoint(name, lock, report, Path(folder))
        for shard, path, tags in records(name, index):
            if path.exists():
                load_scores(path, shard["clips"], tags)
                continue
            clips = Clips({"shards": [shard]}, PACK, "cpu")
            predicted = estimate(model, clips, center, scale, batch)
            if len(predicted) != shard["clips"]:
                raise ValueError("Incomplete held prediction")
            save_scores(path, predicted, tags)
            print(name, shard["name"], len(predicted), flush=True)


def score(lock):
    index, meta = inputs()
    estimates = {}
    for name in lock["checkpoints"]:
        estimates[name] = np.concatenate(
            [load_scores(p, s["clips"], t) for s, p, t in records(name, index)]
        )
    target, groups, seen = labels(PACK, index)
    if (
        len(np.unique(groups)) != meta["documents"]
        or seen.dtype != bool
        or int(seen.sum()) != meta["seen_unlabeled"]
    ):
        raise ValueError("Mismatched held groups")
    e = SPEC["evaluation"]
    result = {
        "phase": "hold",
        "supervision": "automatic",
        "lock": digest(LOCK),
        "data": digest(PACK / "index.json"),
        "selected": lock["selected"],
        "primary": e["primary"],
        "dimensions": ["valence", "arousal", "dominance"],
        "resample": e["resample"],
        "draws": e["draws"],
    }
    for key, mask in (("all", np.ones_like(seen)), ("unseen_utterances", ~seen)):
        result[key] = compare(
            target[mask],
            groups[mask],
            {k: y[mask] for k, y in estimates.items()},
            e["min_examples"],
            e["primary"],
            e["draws"],
        )
    write_once(RESULT, result)
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["freeze", "pack", "infer", "score"])
    cli.add_argument("--model", choices=SPEC["arms"])
    cli.add_argument("--batch", default=12, type=int)
    args = cli.parse_args()
    report, lock = locked(args.action == "freeze")
    if args.action == "freeze":
        print(lock["selected"], digest(LOCK))
    elif args.action == "pack":
        from scripts.v6_nv_pack import run

        run(["hold"])
        inputs()
    elif args.action == "infer":
        if not args.model:
            cli.error("--model is required for inference")
        infer(args.model, report, lock, args.batch)
    else:
        print(score(lock)["all"]["primary"])


if __name__ == "__main__":
    main()
