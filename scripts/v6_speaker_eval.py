import argparse
import time
from pathlib import Path

import numpy as np

from scripts import run_v6_speaker as train
from scripts import v6_listener_inputs as inputs
from scripts import v6_listener_predict as prior
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

LOCK = train.PLAN.with_name("speaker_predictions.json")


def sources():
    _, panel, _ = prior.manifest()
    root, runs = train.sources()
    if set(runs) != set(train.names()):
        raise ValueError("Missing fitted arms")
    return panel, (root, runs)


def cases(paths):
    files = [
        Path(__file__),
        Path(inputs.__file__),
        inputs.LOCK,
        Path(prior.__file__),
        Path("scripts/v6_evaluate.py"),
        Path(train.report.__file__),
    ]
    deps = {str(p): digest(p) for p in files}
    root, runs = paths
    lock = digest(train.LOCK)
    for name in train.names():
        if digest(root / (name + ".pt")) != runs[name]["weights"]:
            raise ValueError("Changed selected model")
        for domain, count in inputs.COUNTS.items():
            target = root / "held" / name / (domain + ".npz")
            yield (
                root,
                runs,
                name,
                domain,
                count,
                target,
                {"inference": deps, "lock": lock, "model": name, "domain": domain},
            )


def predict(seconds):
    start = time.monotonic()
    panel, paths = sources()
    model = None
    current = None
    for root, runs, name, domain, n, target, stamp in cases(paths):
        if cached(target, stamp):
            continue
        if LOCK.exists():
            raise ValueError("Cannot alter locked predictions")
        if time.monotonic() - start >= seconds:
            return
        if name != current:
            del model
            model, calibrations = train.report.load(root, name, runs[name])
            calibration = calibrations[12]
            current = name
        out = prior.forecast(model, calibration, inputs.load(domain, panel))
        prior.validate(out, n)
        save(target, stamp, out)
        print(name, domain, n, round(time.monotonic() - start, 2), flush=True)


def inventory():
    panel, paths = sources()
    for domain in panel:
        inputs.load(domain, panel)
    items = {}
    for _, _, name, domain, n, target, stamp in cases(paths):
        if not cached(target, stamp):
            raise ValueError("Incomplete prediction grid")
        with np.load(target, allow_pickle=False) as z:
            prior.validate(dict(z), n)
        items.setdefault(name, {})[domain] = digest(target)
    return {
        "development": digest(train.LOCK),
        "job": paths[0].name,
        "models": items,
        "panel": digest(inputs.LOCK),
        "inference": digest(Path(__file__)),
    }


def verified():
    manifest = committed(LOCK)
    if manifest != inventory():
        raise ValueError("Changed prediction panel")
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["predict", "freeze"])
    cli.add_argument("--seconds", type=int, default=320)
    args = cli.parse_args()
    if args.stage == "predict":
        predict(args.seconds)
    else:
        record = inventory()
        write_once(LOCK, record)
        print(len(record["models"]), list(inputs.COUNTS.values()))
