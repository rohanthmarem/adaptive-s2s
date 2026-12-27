import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from scripts import v6_continuous_data as ami
from scripts import v6_continuous_delivery as delivery
from scripts import v6_continuous_score as scoring
from scripts import v6_continuous_train as fit
from scripts import v6_detroit as data
from scripts import v6_detroit_cache as cache
from scripts.v6_cache import digest

ROOT = data.ROOT / "heads"
LOCK = data.PLAN.with_name("detroit_dev.json")


def track(row, hidden, targets):
    n = row["ticks"]
    if (
        n <= data.LAG
        or len(hidden) != n
        or targets.shape != (n, 2)
        or not np.isin(targets, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid AMI targets or features")
    return fit.Track(row["meeting"], row["team"], hidden, targets)


def tracks(split, name, sha):
    if name in ami.MODELS:
        if sha != ami.MODELS[name]["sha"]:
            raise ValueError("Changed AMI control")
        return fit.tracks(split, name)
    result = []
    for row in ami.sessions(split):
        target = Path(row["folder"]) / "events" / (row["meeting"] + ".npy")
        result.append(track(row, cache.load_hidden(name, row, sha), np.load(target)))
    return result


def check_fit(record):
    selection = record["scores"]
    if (
        len(selection) != fit.TRAIN["epochs"]
        or not np.isfinite(selection).all()
        or record["selected_epoch"] != int(np.argmax(selection)) + 1
        or len(record["by_team"]) != ami.PLAN["data"]["teams"]
        or not math.isclose(fit.validation_score(record["by_team"]), max(selection))
        or len(record["thresholds"]) != len(fit.CUES)
        or any(
            c not in ami.PLAN["selection"]["thresholds"] for c in record["thresholds"]
        )
    ):
        raise ValueError("Invalid validation selection")


def verify():
    data.require_inputs()
    ami.verify()
    if data.LAG != fit.LAG or tuple(fit.CUES) != ("laugh", "filled_pause"):
        raise ValueError("Wrong event clock or order")
    for path, sha in delivery.POLICY["inputs"].items():
        if digest(Path(path)) != sha:
            raise ValueError(f"Changed delivery inputs {path}")


def sources():
    return {
        "plan": digest(data.PLAN),
        "cache": digest(Path(cache.__file__)),
        "fit": digest(Path(__file__)),
        "protocol": digest(Path(data.__file__)),
        "replay": digest(scoring.LOCK),
        "delivery": digest(delivery.FREEZE),
    }


def save_head(root, net, metadata):
    root.mkdir(parents=True, exist_ok=True)
    path = root / (metadata["arm"] + ".pt")
    tmp = path.with_suffix(".tmp")
    payload = {
        "meta": metadata,
        "width": len(net.center),
        "state": net.state_dict(),
    }
    torch.save(payload, tmp)
    if path.exists():
        if digest(tmp) != digest(path):
            raise ValueError("A different trained head is already present")
        tmp.unlink()
    else:
        tmp.replace(path)
    return {**metadata, "sha": digest(path)}


def reload(root, record):
    path = root / (record["arm"] + ".pt")
    if digest(path) != record["sha"]:
        raise ValueError("Head weights changed")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (payload["meta"] | {"sha": record["sha"]}) != record:
        raise ValueError("Training metadata changed")
    head = fit.CueHead(payload["width"], "temporal", fit.TRAIN["channels"])
    head.load_state_dict(payload["state"])
    return head.eval()


def control(name):
    rows = json.loads(scoring.LOCK.read_bytes())["arms"]
    scoring.validate_freeze(rows)
    key = name + "_temporal"
    row = rows[key]
    thresholds = json.loads(delivery.FREEZE.read_bytes())["results"][key]
    check_fit(row)
    return scoring.restore(row), {
        "arm": name,
        "sha": row["sha"],
        "encoder": row["model"],
        "train": row["train"],
        "dev": row["dev"],
        "by_team": row["by_team"],
        "thresholds": row["thresholds"],
        "cuts": {key: item["cut"] for key, item in thresholds.items()},
    }


def delivery_cuts(scored):
    return {
        cue: delivery.select([(k, y[:, i], p[:, i]) for k, y, p in scored], data.LAG)[
            "cut"
        ]
        for i, cue in enumerate(fit.CUES)
    }


def training(name):
    if name not in cache.NEW or LOCK.exists():
        raise ValueError("Only new encoders may be fitted before the lock")
    encoder, sha = cache.restore(name)
    del encoder
    train = tracks("train", name, sha)
    validation = tracks("validation", name, sha)
    if {r.team for r in train} & {r.team for r in validation}:
        raise ValueError("Train and validation teams overlap")
    head, chosen = fit.fit("temporal", train, validation)
    check_fit(chosen)
    record = save_head(
        ROOT,
        head,
        {
            "arm": name,
            "encoder": sha,
            "train": fit.fingerprint(train),
            "dev": fit.fingerprint(validation),
            "sources": sources(),
            **chosen,
            "cuts": delivery_cuts(fit.evaluate(head, validation)),
        },
    )
    scoring.write_once(ROOT / f"{name}.json", record)
    print(
        name,
        chosen["selected_epoch"],
        max(chosen["scores"]),
        record["cuts"],
        flush=True,
    )


def selection(name):
    if name in ami.MODELS:
        head, row = control(name)
    else:
        row = json.loads((ROOT / f"{name}.json").read_bytes())
        if row["sources"] != sources() or row["arm"] != name:
            raise ValueError("Stale development cache")
        check_fit(row)
        head = reload(ROOT, row)
    return head, row


def freeze():
    result = {}
    for name in data.SPEC["models"]:
        head, row = selection(name)
        dev = tracks("validation", name, row["encoder"])
        scores = fit.evaluate(head, dev)
        if (
            fit.fingerprint(dev) != row["dev"]
            or fit.team_ap(scores) != row["by_team"]
            or fit.calibrate(scores) != row["thresholds"]
            or delivery_cuts(scores) != row["cuts"]
        ):
            raise ValueError(f"Failed to reproduce validation for {name}")
        result[name] = row
        print(name, fit.validation_score(row["by_team"]), row["cuts"], flush=True)
    scoring.write_once(LOCK, {"sources": sources(), "models": result})


def selected(name):
    lock = json.loads(LOCK.read_bytes())
    head, record = selection(name)
    if (
        lock["sources"] != sources()
        or set(lock["models"]) != set(data.SPEC["models"])
        or record != lock["models"][name]
    ):
        raise ValueError("Development lock does not match")
    return head, record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", *cache.NEW])
    args = parser.parse_args()
    torch.set_num_threads(1)
    verify()
    if args.action == "freeze":
        freeze()
    else:
        training(args.action)
