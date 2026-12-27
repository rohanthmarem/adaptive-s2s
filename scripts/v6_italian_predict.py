import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from scripts import v6_italian_data as data
from scripts.v6_cache import cached, digest, save

STAGES = data.SPEC["zero_shot"]["stages"]
ADAPT = data.EXP / "adaptation_plan.json"
ROOT = data.ROOT / "zero_shot"


def names(stage):
    if stage not in STAGES:
        raise ValueError("Unknown evaluation stage")
    if stage != "adaptation":
        return STAGES[stage]
    plan = json.loads(ADAPT.read_bytes())
    return [
        f"{k}.{mode}.{seed}"
        for k in STAGES[stage]
        for mode in plan["train_modes"]
        for seed in plan["train"]["seeds"]
    ]


def seven(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 8 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("Expected finite eight-class logits")
    result = x[:, [0, 1, 2, 3, 4, 5, 7]]
    result[:, 4] = np.logaddexp(x[:, 4], x[:, 6])
    return result


def collate(hidden, ticks):
    if len(hidden) != len(ticks) or any(
        h is None or h.ndim != 2 or len(h) != n
        for h, n in zip(hidden, ticks, strict=True)
    ):
        raise ValueError("Misaligned states")
    return np.concatenate(hidden, axis=0).astype(np.float16)


def keep(arm):
    return arm in data.SPEC["supervised"]["models"]


def validate(shard, files, states):
    for key in ("actor", "listener"):
        a = shard[key]
        if a.shape != (len(files), 7) or not np.isfinite(a).all():
            raise ValueError("Invalid score array")
    ticks = shard["ticks"]
    if ticks.dtype.kind not in "iu" or ticks.shape != (len(files),) or ticks.min() < 1:
        raise ValueError("Invalid tick support")
    if states:
        if "states" not in shard:
            raise ValueError("Missing states")
        values = shard["states"]
        if (
            values.ndim != 2
            or len(values) != ticks.sum()
            or not np.isfinite(values).all()
        ):
            raise ValueError("Mismatched state cache")
    return len(files)


def checkpoint(arm):
    if arm == "v5":
        return Path("out/causal_prosody_v5_rank/student.pt")
    if arm in names("adaptation"):
        from scripts.v6_adaptation_score import pinned

        name, mode, seed = arm.split(".")
        return pinned(name, mode, int(seed))
    from scripts import v6_transfer_score

    return v6_transfer_score.checkpoint(arm)


def load(path, arm):
    import torch

    from adaptive_s2s.affect_runtime import load_model
    from adaptive_s2s.causal_prosody import AFFECT_LABELS, load_causal_student

    if tuple(AFFECT_LABELS) != (
        "angry",
        "disgusted",
        "fearful",
        "happy",
        "neutral",
        "sad",
        "calm",
        "surprised",
    ):
        raise ValueError("Unknown label order")
    if arm == "v5":
        model = load_causal_student(path)[0].eval()
        if model.affect_head is None:
            raise ValueError("v5 affect readout missing")
        return model, None
    weights = torch.load(path, map_location="cpu", weights_only=True)
    return load_model(weights), weights["calibration"]


def predict(model, calibration, raw, retain):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    ticks = raw["ticks"]
    splits = torch.from_numpy(raw["frames"]).split((ticks * 4).tolist())
    actor = np.empty((len(ticks), 8), np.float32)
    listener = np.empty_like(actor)
    hidden = [None] * len(ticks)
    order = np.argsort(ticks, kind="stable")
    for offset in range(0, len(order), 16):
        idx = order[offset : offset + 16]
        x = pad_sequence([splits[i] for i in idx], batch_first=True)
        mask = (
            torch.arange(x.shape[1] // 4)[None, :]
            < torch.from_numpy(ticks[idx])[:, None]
        )
        if calibration is None:
            h = model.encode_ticks(x)
            a, _ = model.affect_head.forward_spans(h, mask)
            b = a
        else:
            h, _ = model.encode(x)
            pool = model.pool(h, mask)
            a, b = model.head(pool), model.listener(pool)
        actor[idx] = a.numpy()
        listener[idx] = b.numpy()
        if retain:
            for i, state in zip(idx, h, strict=True):
                hidden[i] = state[: ticks[i]].numpy().copy()
    if calibration is not None:
        from v6_evaluate import calibrated

        listener = calibrated(actor, listener, calibration)
    output = {"actor": seven(actor), "listener": seven(listener), "ticks": ticks}
    if retain:
        output["states"] = collate(hidden, ticks)
    return output


def batches(arm, files, weights):
    for path, items, meta in data.source(files):
        attrs = meta | {
            "encoder": arm,
            "weights": weights,
            "program": digest(Path(__file__)),
            "frames": digest(path),
            "calibrate": digest(Path("scripts/v6_evaluate.py")),
            "architecture": digest(Path("src/adaptive_s2s/streaming_affect.py")),
            "reader": digest(Path("src/adaptive_s2s/affect_runtime.py")),
        }
        yield ROOT / arm / path.name, path, items, attrs


def run(arm, seconds):
    import torch

    started = time.monotonic()
    torch.set_num_threads(1)
    path = checkpoint(arm)
    weights = digest(path)
    model = None
    with data.archive() as z:
        files = data.order(z)
    for i, (out, frames, block, attrs) in enumerate(batches(arm, files, weights)):
        if cached(out, attrs):
            continue
        if seconds is not None and time.monotonic() - started >= seconds:
            return
        if model is None:
            model, calibration = load(path, arm)
        with torch.inference_mode(), np.load(frames) as raw:
            out_data = predict(model, calibration, raw, keep(arm))
        validate(out_data, block, keep(arm))
        save(out, attrs, out_data)
        print(arm, i, len(block), round(time.monotonic() - started, 1), flush=True)


def receipt(stage, files):
    marks = {}
    for arm in names(stage):
        weights = digest(checkpoint(arm))
        hashes = hashlib.sha256()
        count = 0
        for out, path, items, attrs in batches(arm, files, weights):
            if not cached(out, attrs):
                raise ValueError(f"Missing or changed predictions {out}")
            with np.load(out) as current, np.load(path) as raw:
                count += validate(current, items, keep(arm))
                if not np.array_equal(raw["ticks"], current["ticks"]):
                    raise ValueError("Changed tick order")
            hashes.update(bytes.fromhex(digest(out)))
            hashes.update(bytes.fromhex(digest(out.with_suffix(".json"))))
        if count != data.SPEC["partition"]["recordings"]:
            raise ValueError("Incomplete zero-shot coverage")
        marks[arm] = {"n": count, "predictions": hashes.hexdigest(), "weights": weights}
    return {
        "stage": stage,
        "inventory": data.key(files),
        "plan": digest(data.PLAN),
        "arms": marks,
    }


def seal(stage):
    with data.archive() as z:
        value = receipt(stage, data.order(z))
    path = data.EXP / f"italian_{stage}_predictions.json"
    if path.exists() and json.loads(path.read_bytes()) != value:
        raise ValueError("Refusing to replace frozen predictions")
    if not path.exists():
        path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(path, digest(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "name", choices=[arm for k in STAGES for arm in names(k)] + list(STAGES)
    )
    parser.add_argument("--seconds", type=float)
    args = parser.parse_args()
    if args.name in STAGES:
        seal(args.name)
    else:
        run(args.name, args.seconds)
