import argparse
import time
from pathlib import Path

import numpy as np
import torch

from scripts import v6_intonation as data
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_prosem_metrics as metrics
from scripts import v6_prosem_probe as probe
from scripts import v6_prosem_report as report

SPEC = data.SPEC
ARMS = SPEC["candidates"]


def pins():
    if any(SPEC[k] != metrics.DESIGN[k] for k in ("seed", "replicates")):
        raise ValueError("The predicate resampling plan has changed")
    return {
        "inputs": ps.committed(data.receipt("inputs")),
        "source": {
            name: ps.committed(Path(f"scripts/{name}.py"))
            for name in (
                "v6_intonation_probe",
                "v6_prosem_probe",
                "v6_prosem_metrics",
                "v6_prosem_report",
                "policy_prosem",
            )
        },
    }


def folder(arm, reader):
    if arm not in ARMS or reader not in ps.SPEAKERS:
        raise ValueError("Unregistered arm or reader")
    return data.ROOT / "heads" / arm / reader


def validate(record, expected, field):
    if (
        record["stamp"] != expected
        or set(record) != {"stamp", field}
        or set(record[field]) != set(ARMS)
        or any(set(rows) != set(ps.SPEAKERS) for rows in record[field].values())
    ):
        raise ValueError("Arm inventory or source provenance does not match")


def values(inputs, arm, speaker, part, keys):
    width, mode = ARMS[arm]
    packet, codec = data.load(inputs, width, speaker, part)
    return data.decode(packet, keys, codec, mode)


def fit(arm, source, stamp, inputs, receipt):
    folder_path = folder(arm, source)
    path = folder_path / "fit.json"
    start = time.monotonic()
    dev_keys, panel = probe.development(source, "dev", receipt)
    dev = values(inputs, arm, source, "dev", dev_keys)
    tag = {"pins": stamp, "arm": arm, "source": source}
    if not path.is_file():
        keys, train = probe.development(source, "train", receipt)
        x = values(inputs, arm, source, "train", keys)
        summary, weights, logits = probe.fit(x, train.y, dev, panel, probe.CFG)
        summary["weights"] = audio.publish(folder_path / "weights.npz", weights)
        summary["dev"] = audio.publish(
            folder_path / "dev.npz", {"keys": dev_keys, "logits": logits}
        )
        ps.write_json(path, {"stamp": tag, "selection": summary})
    item = ps.checked(path, ps.digest(path))
    if item["stamp"] != tag:
        raise ValueError("Prior fit does not match the lock")
    summary = item["selection"]
    logits = probe.replay(folder_path / "weights.npz", summary["weights"], dev, probe.CFG["seeds"])
    saved = report.verify_logits(audio.load(folder_path / "dev.npz", summary["dev"]), dev_keys)
    if not np.allclose(logits, saved, rtol=0, atol=1e-6):
        raise ValueError("Development predictions did not reproduce")
    verify_rank(summary, probe.quality(panel, logits, summary["epoch"]), probe.CFG["epochs"])
    print(arm, source, summary["epoch"], round(time.monotonic() - start, 2), flush=True)
    return {
        "fit": ps.digest(path),
        "epoch": summary["epoch"],
        "weights": summary["weights"],
        "dev": summary["dev"],
        "scores": metrics.summarize(panel, logits),
    }


def verify_rank(record, actual, epochs):
    ranks = [(row["macro_f1"], row["ordered"], -i) for i, row in enumerate(record["curve"], 1)]
    if (
        len(ranks) != epochs
        or not np.isfinite(ranks).all()
        or max(ranks) != actual
        or record["epoch"] != -actual[-1]
    ):
        raise ValueError("Invalid development epoch selection")


def train(seconds):
    start = time.monotonic()
    stamp = pins()
    inputs = data.sealed("inputs")
    receipt = ps.read("audio")
    fits = {}
    for arm in ARMS:
        fits[arm] = {}
        for source in ps.SPEAKERS:
            if time.monotonic() - start >= seconds:
                print("paused", arm, source, flush=True)
                return
            fits[arm][source] = fit(arm, source, stamp, inputs, receipt)
    info = {"stamp": stamp, "fits": fits}
    validate(info, pins(), "fits")
    data.seal("dev", info)


def predictions(arm, target):
    return folder(arm, ps.other(target)) / "test.npz"


def prior():
    dev = data.sealed("dev")
    validate(dev, pins(), "fits")
    return dev["fits"], {
        "dev": ps.committed(data.receipt("dev")),
        "predictions": ps.committed(ps.receipt("predictions")),
    }


def predict():
    fits, stamp = prior()
    inputs = data.sealed("inputs")
    receipt = ps.read("audio")
    outputs = {}
    for arm in ARMS:
        outputs[arm] = {}
        for source in ps.SPEAKERS:
            target = ps.other(source)
            keys = np.array([x["key"] for x in ps.meta("waves", target, "test", receipt["files"])])
            x = values(inputs, arm, target, "test", keys)
            weights = folder(arm, source) / "weights.npz"
            logits = probe.replay(weights, fits[arm][source]["weights"], x, probe.CFG["seeds"])
            outputs[arm][target] = audio.publish(
                predictions(arm, target), {"keys": keys, "logits": logits}
            )
    info = {"stamp": stamp, "files": outputs}
    validate(info, stamp, "files")
    data.seal("predictions", info)


def requirements(readers, comparisons):
    effect = comparisons["small_mix_vs_pq"]["both"]
    positive = effect["ci95"][0] > 0
    material = effect["difference"] >= SPEC["minimum_gain"]
    stable = all(row["small_mix"]["both"] >= row["pq"]["both"] for row in readers.values())
    return {
        "packet_improved": positive and material and stable,
        "confidence": positive,
        "minimum_gain": material,
        "consistent": stable,
        "credit_learned": comparisons["small_mix_vs_pitch"]["both"]["ci95"][0] > 0,
    }


def score():
    _, stamp = prior()
    lock = data.sealed("predictions")
    validate(lock, stamp, "files")
    baseline, source = report.prediction_set()
    if baseline != ps.read("predictions")["artifacts"]:
        raise ValueError("Existing baselines changed")
    outputs = {}
    receipt = ps.read("audio")
    for speaker in ps.SPEAKERS:
        keys = np.array([x["key"] for x in ps.meta("waves", speaker, "test", receipt["files"])])
        outputs[speaker] = {k: source[speaker][k] for k in SPEC["baseline"]}
        for arm in ARMS:
            entry = audio.load(predictions(arm, speaker), lock["files"][arm][speaker])
            outputs[speaker][arm] = report.verify_logits(entry, keys)
    ids, panels = report.truth()
    readers = {
        s: {arm: report.audited(ids[s], panels[s], y) for arm, y in rows.items()}
        for s, rows in outputs.items()
    }
    panel = metrics.Panel.merge([panels[s] for s in ps.SPEAKERS])
    pooled = report.merge(outputs)
    comparisons = report.comparison_table(panel, pooled, [SPEC["primary"], *SPEC["secondary"]])
    result = {
        "predictions": ps.committed(data.receipt("predictions")),
        "readers": readers,
        "pooled": {k: metrics.summarize(panel, v) for k, v in pooled.items()},
        "comparisons": comparisons,
        "criteria": requirements(readers, comparisons),
    }
    data.seal("test", result)
    print(result["criteria"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("train", "predict", "score"))
    p.add_argument("--seconds", type=float, default=3600)
    options = p.parse_args()
    torch.set_num_threads(1)
    if options.stage == "train":
        train(options.seconds)
    elif options.stage == "predict":
        predict()
    else:
        score()
