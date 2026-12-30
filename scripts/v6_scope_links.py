import argparse
import hashlib
import json
import os
import platform
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from scripts import v6_scope_links_data as data
from scripts import v6_scope_links_model as model
from scripts import v6_scope_router_tables as packets


PLAN = Path("experiments/encoder_v6/scope_links_plan.json")
PROTOCOL = "7add9d5c551159db9a2cb89eea78248a15a0506e726e667c6bb852f2303144c5"
STUDY = "P55-scope-links-v1"
SOURCES = (
    "scripts/v6_scope_links.py", "scripts/v6_scope_links_data.py",
    "scripts/v6_scope_links_model.py", "scripts/v6_scope_links_report.py",
    "tests/v6_scope_links_test.py",
)
P53 = Path("out/encoder_v6/scope_router")
WORK = P53.parent
CHECKPOINT = WORK / "v6_scope_links_weights.json"
PREDICTIONS = WORK / "v6_scope_links_predictions.npz"
STAGES = ("audit", "fit", "predict", "replay", "score")
PANELS = ("p48", "fresh")
THREADS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
)


def receipt(stage):
    return PLAN.with_name(f"scope_links_{stage}.json")


def _path(path):
    if path.resolve() != path.absolute():
        raise ValueError(f"Redirected asset {path}")
    return path


def digest(path, limit=4_000_000):
    if not 0 < _path(path).stat().st_size <= limit:
        raise ValueError(f"Invalid size for {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def committed(path):
    actual = digest(path, 32_000_000)
    reference = subprocess.check_output(["git", "show", f"HEAD:{path.as_posix()}"], timeout=10)
    if actual != hashlib.sha256(reference).hexdigest():
        raise ValueError(f"Commit {path} before proceeding")
    return actual


def _json(path, payload):
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    with _path(path).open("x") as out:
        out.write(raw + "\n")


def signature():
    if committed(PLAN) != PROTOCOL:
        raise ValueError("Changed P55 registration")
    spec = json.loads(PLAN.read_bytes())
    if (
        spec["study"] != STUDY or spec["promotion"] is not False
        or tuple(spec["selector"]["arms"]) != model.ARMS
        or tuple(spec["process"]["order"]) != STAGES
        or tuple(spec["held"]["panels"]) != PANELS
        or spec["held"]["transforms"] != [data.REJECT.replace("{}", "{other}"), data.MENTION.replace("{}", "{other}")]
        or spec["train"]["iterations"] != model.STEPS or spec["train"]["max_features"] != model.LIMIT
    ):
        raise ValueError("Inconsistent P55 protocol")
    for name, expected in spec["pins"].items():
        if committed(Path(name)) != expected:
            raise ValueError(f"Changed upstream source {name}")
    old = json.loads(PLAN.with_name("scope_router_predictions.json").read_bytes())
    inputs = json.loads(PLAN.with_name("scope_router_inputs.json").read_bytes())
    cache = spec["cache"]
    if (
        old["job"] != cache["job"] or old["record"]["seeds"] != cache["p53_seeds"]
        or old["record"]["outputs"]["margins.npz"] != cache["margins.npz"]
        or old["inputs"] != spec["pins"][str(PLAN.with_name("scope_router_inputs.json"))]
        or any(inputs["tables"][k]["sha"] != cache[k] for k in ("train", *PANELS))
    ):
        raise ValueError("Broken P53 cache lineage")
    return {
        "study": STUDY, "protocol": PROTOCOL, "promotion": False,
        "sources": {name: committed(Path(name)) for name in SOURCES},
        "python": platform.python_version(), "numpy": np.__version__,
    }, cache


def history(stage, signature):
    prior, hashes = {}, {}
    for name in STAGES[:STAGES.index(stage)]:
        path = receipt(name)
        pin = committed(path)
        item = json.loads(path.read_bytes())
        if (
            item["stage"] != name or item["signature"] != signature or item["previous"] != hashes
            or item["peak_bytes"] > 768 * 2**20 or item["seconds"] > 300
        ):
            raise ValueError(f"Invalid P55 {name} seal")
        hashes[name] = pin
        prior[name] = item["record"]
    return prior, hashes


def _table(cache, panel):
    if panel not in ("train", *PANELS):
        raise ValueError("Unregistered P53 panel")
    path = P53 / "inputs" / f"{panel}.npz"
    if digest(path, 44_000_000) != cache[panel]:
        raise ValueError(f"Changed P53 {panel} inputs")
    return packets.read(path, panel)


def _training(cache):
    return data.training(_table(cache, "train"))


def _held(cache, panel):
    if panel not in PANELS:
        raise ValueError("Unregistered cache member")
    path = P53 / "runs" / cache["job"] / "margins.npz"
    if digest(path, 8_000_000) != cache["margins.npz"]:
        raise ValueError("Unsealed P53 margins")
    key = panel + "_values"
    with np.load(path, allow_pickle=False) as archive:
        if archive.files.count(key) != 1:
            raise ValueError("Ambiguous P53 value bank")
        values = archive[key]
    return data.held(panel, _table(cache, panel), values)


def audit(cache):
    data.fresh.check_splits()
    rows, train = _training(cache)
    seen = {tuple(sorted(r[0])) for r in rows}
    report = {"train": train}
    for panel in PANELS:
        frames, _, report[panel] = _held(cache, panel)
        keys = {tuple(sorted(f.prior)) for f in frames}
        if seen.intersection(keys):
            raise ValueError("Overlapping train or evaluation memories")
        seen.update(keys)
    return report


def fit(cache, prior):
    records, summary = _training(cache)
    if summary != prior["audit"]["train"]:
        raise ValueError("Changed training surface or witnesses")
    weights = model.fit(records)
    model.Selector(weights)
    _json(CHECKPOINT, weights)
    return {
        "checkpoint": digest(CHECKPOINT), "examples": len(records), "steps": model.STEPS,
        "features": {k: len(w) for k, w in weights.items()},
    }


def selected_values(addresses, bank):
    if (
        addresses.dtype != np.int8 or addresses.ndim < 2 or addresses.shape[1] != len(bank)
        or bank.dtype != np.float32 or bank.ndim != 4 or bank.shape[1:3] != (3, 3)
        or addresses.min() < -1 or addresses.max() >= bank.shape[-1] or not np.isfinite(bank).all()
    ):
        raise ValueError("Invalid address or frozen value axis")
    index = np.arange(len(bank)).reshape((1, -1) + (1,) * (addresses.ndim - 2))
    chosen = bank.transpose(0, 3, 1, 2)[index, np.maximum(addresses, 0)]
    chosen[addresses < 0] = 0
    return chosen


def predict_panel(selector, frames, bank):
    locations = np.empty((len(model.ARMS), len(frames), len(data.FACTORS)), np.int8)
    for i, frame in enumerate(frames):
        for j, text in enumerate(data.requests(frame)):
            prediction = selector.predict(frame.prior, text)
            if tuple(prediction) != model.ARMS:
                raise ValueError("Missing or reordered selector")
            locations[:, i, j] = list(prediction.values())
    addresses = locations.reshape(len(model.ARMS), len(frames), 2, 2, 2, 2, 2)
    linked, one, bag, _, crossed, lexical, _ = addresses
    if (
        not np.array_equal(crossed, linked[..., ::-1, :])
        or not np.array_equal(linked, np.flip(linked, axis=3))
        or not np.array_equal(one, np.flip(one, axis=4))
        or any((x != x[:, :, :1, :1, :1, :1]).any() for x in (bag, lexical))
    ):
        raise ValueError("Invalid attachment intervention or word-only control")
    return {"address": addresses, "values": selected_values(addresses, bank)}


def predict(cache, prior):
    if digest(CHECKPOINT) != prior["fit"]["checkpoint"]:
        raise ValueError("Changed P55 checkpoint")
    selector = model.Selector(json.loads(CHECKPOINT.read_bytes()))
    arrays = {}
    for panel in PANELS:
        frames, bank, info = _held(cache, panel)
        if info != prior["audit"][panel]:
            raise ValueError("Changed held challenge")
        for key, value in predict_panel(selector, frames, bank).items():
            arrays[panel + "_" + key] = value
    return arrays


def _verify(path, arrays):
    with np.load(path, allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(arrays):
            raise ValueError("Changed archive members")
        for name, original in arrays.items():
            raw = archive[name]
            if raw.dtype != original.dtype or raw.shape != original.shape or raw.tobytes() != original.tobytes():
                raise ValueError(f"Replay mismatch in {name}")


def capture(cache, prior):
    arrays = predict(cache, prior)
    with _path(PREDICTIONS).open("xb") as stream:
        np.savez(stream, **arrays)
    _verify(PREDICTIONS, arrays)
    return {
        "archive": digest(PREDICTIONS, 8_000_000),
        "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()},
    }


def _sealed(prior):
    pin = digest(PREDICTIONS, 8_000_000)
    if pin != prior["predict"]["archive"]:
        raise ValueError("Changed P55 archive")
    return pin


def replay(cache, prior):
    pin = _sealed(prior)
    _verify(PREDICTIONS, predict(cache, prior))
    return {"archive": pin, "exact": True}


def score(cache, prior):
    if prior["replay"] != {"archive": _sealed(prior), "exact": True}:
        raise ValueError("Missing exact replay")
    from scripts import v6_scope_links_report as report

    sealed = json.loads(PLAN.with_name("scope_router_validation.json").read_bytes())
    result = {}
    with np.load(PREDICTIONS, allow_pickle=False) as archive:
        for panel in PANELS:
            frames, bank, info = _held(cache, panel)
            choices = archive[panel + "_address"]
            values = archive[panel + "_values"]
            if info != prior["audit"][panel] or (
                choices.shape != (len(model.ARMS), 160, 2, 2, 2, 2, 2)
                or values.shape != (*choices.shape, 3, 3) or values.dtype != np.float32
                or selected_values(choices, bank).tobytes() != values.tobytes()
            ):
                raise ValueError("Invalid selected values or coverage at join")
            result[panel] = report.grade(panel, frames, bank, choices, values, sealed["result"][panel])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    stage = parser.parse_args().stage
    if (
        sys.platform != "darwin" or platform.machine() != "arm64" or sys.byteorder != "little"
        or any(os.environ.get(k) != "1" for k in THREADS)
    ):
        raise ValueError("P55 requires a single-threaded Apple Silicon process")
    start = time.monotonic()

    def guard(*_):
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        elapsed = time.monotonic() - start
        if peak > 768 * 2**20 or elapsed > 300:
            raise RuntimeError("P55 exceeded registered memory or time")
        return {"peak_bytes": peak, "seconds": elapsed}

    signal.signal(signal.SIGALRM, guard)
    signal.setitimer(signal.ITIMER_REAL, 0.5, 0.5)
    path = _path(receipt(stage))
    if any(_path(receipt(k)).exists() for k in STAGES[STAGES.index(stage):]):
        raise FileExistsError("Existing P55 receipt at or after requested stage")
    if stage == "fit" and _path(CHECKPOINT).exists() or stage == "predict" and _path(PREDICTIONS).exists():
        raise FileExistsError("Existing P55 artifact")
    bound, cache = signature()
    prior, hashes = history(stage, bound)
    if stage == "audit":
        record = audit(cache)
    else:
        record = {"fit": fit, "predict": capture, "replay": replay, "score": score}[stage](cache, prior)
    result = {"signature": bound, "previous": hashes, "stage": stage, "record": record, **guard()}
    _json(path, result)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(stage, digest(path, 32_000_000), result["peak_bytes"], round(result["seconds"], 3), flush=True)


if __name__ == "__main__":
    main()
