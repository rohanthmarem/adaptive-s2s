import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.v6_map_audio import (
    BASE,
    ROOT,
    acoustics,
    encode,
    model_path,
    network,
    pool,
)

ACTIONS = {"tentative": "clarify", "firm": "confirm_soft"}


def design(rows):
    by_id = defaultdict(dict)
    scripts = {}
    cells = set()
    files = set()
    for i, row in enumerate(rows):
        name = row["script_id"]
        delivery = row["delivery"]
        cell = (row["speaker"], name, delivery)
        pair = by_id[row["pair_id"]]
        content = (row["script_text"], row["history"])
        if (
            cell in cells
            or delivery not in ACTIONS
            or row["allowed_action"] != ACTIONS[delivery]
            or row["split"] != "train"
            or content != scripts.setdefault(name, content)
            or row["audio_path"] in files
            or delivery in pair
        ):
            raise ValueError("Unexpected script, recording or label")
        pair[delivery] = i
        cells.add(cell)
        files.add(row["audio_path"])
    slots = {r["speaker"] for r in rows}
    if (
        len(slots) < 2
        or len(scripts) < 2
        or len(cells) != len(scripts) * len(slots) * 2
        or len({text for text, _ in scripts.values()}) != len(scripts)
    ):
        raise ValueError("Expected distinct scripts crossed with recording slots")
    pairs = []
    for group in by_id.values():
        if group.keys() != ACTIONS.keys():
            raise ValueError("Need one take of each delivery")
        a, b = (group[k] for k in ACTIONS)
        if any(rows[a][k] != rows[b][k] for k in ("script_id", "speaker")):
            raise ValueError("Unmatched pair")
        pairs.append((a, b))
    return pairs


def folds(rows, pairs):
    for a, _ in pairs:
        yield [
            i
            for i, r in enumerate(rows)
            if r["speaker"] != rows[a]["speaker"]
            and r["script_id"] != rows[a]["script_id"]
        ]


def crossed(rows, pairs, features):
    x = np.asarray(features, dtype="d").reshape(len(rows), -1)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite features")
    target = np.array([r["delivery"] == "tentative" for r in rows])
    margin = np.empty(len(rows))
    for (a, b), train in zip(pairs, folds(rows, pairs), strict=True):
        fit = x[train]
        positive = fit[target[train]].mean(0)
        negative = fit[~target[train]].mean(0)
        margin[[a, b]] = (x[[a, b]] - (positive + negative) / 2) @ (positive - negative)
    return margin


def accuracy(pairs, margin):
    x = np.asarray(margin)[pairs]
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite scores")
    gap = x[:, 0] - x[:, 1]
    tentative = x[:, 0] > 0
    firm = x[:, 1] <= 0
    return {
        "clips_right": int(tentative.sum() + firm.sum()),
        "strict_both": int((tentative & firm).sum()),
        "both_wrong": int((~tentative & ~firm).sum()),
        "rank": float(((gap > 0).sum() + (gap == 0).sum() * 0.5) / len(x)),
        "ties": int((gap == 0).sum()),
    }


def active_frames(samples):
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("Require finite mono recordings")
    frames = samples[: len(samples) // 320 * 320].reshape(-1, 320)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    active = (rms > 0) & (rms >= 0.08 * rms.max())
    return frames, active


def windows(samples):
    if len(samples) < 25600:
        raise ValueError("Require at least 1600 ms")
    frames, active = active_frames(samples)
    if active.sum() < 40:
        raise ValueError("Insufficient active frames for a matched excerpt")
    onset = np.flatnonzero(active)[0]

    def match(signal):
        return signal * (0.05 / np.sqrt(np.mean(signal**2)))

    return {
        "full": samples[: len(samples) // 1280 * 1280],
        "prefix1600": samples[:25600],
        "onset800": match(frames[onset : onset + 40].reshape(-1)),
        "active800": match(frames[active][:40].reshape(-1)),
    }


def read(rows):
    import soundfile as sf

    waves, seen = [], set()
    for r in rows:
        path = (ROOT / r["audio_path"]).resolve()
        if not path.is_relative_to(ROOT / "data/phase6_wiring"):
            raise ValueError("Require local wiring audio")
        samples, sr = sf.read(path, dtype="float32")
        code = hashlib.sha256(samples.tobytes()).digest()
        if sr != 16000 or code in seen:
            raise ValueError("Require distinct 16 kHz recordings")
        waves.append(samples)
        seen.add(code)
    return waves


def external_head(name):
    from scripts.maptask_download import checksum
    from scripts.v6_map_fit import OUTPUT, models

    record = json.loads(
        (ROOT / "experiments/encoder_v6/map_bridge_lock.json").read_text()
    )
    head = OUTPUT / "fit" / "target" / (name + ".pt")
    if record["weights_and_scores"]["dev"]["target"][name]["head"] != checksum(head):
        raise ValueError("Require frozen external head")
    return models("target", name)[0]


def transfer(data, hidden, name, fitted):
    from adaptive_s2s.map_bridge import prepare
    from scripts.v6_map_fit import Ragged, predict

    matrix, valid = prepare(data, hidden, name)
    chunks = Ragged(matrix[valid].numpy(), valid.sum(1).numpy())
    return np.mean([predict(m, chunks) for m in fitted], axis=0)


def evaluate(rows, waves, models):
    import torch

    from scripts.maptask_download import checksum

    torch.set_num_threads(1)
    pairs = design(rows)
    if len(pairs) != 16 or len(waves) != len(rows):
        raise ValueError("Expect all 16 pairs")
    segments = [windows(x) for x in waves]
    base = {k: acoustics([s[k] for s in segments]) for k in segments[0]}
    results = {
        "recording_slots": len({r["speaker"] for r in rows}),
        "distinct_people_verified": False,
        "scripts": len({r["script_id"] for r in rows}),
        "source": "scripted_train_only",
        "pairs": len(pairs),
        "fit": "other_recording_slot_and_other_scripts_centroid",
        "target": "tentative_vs_firm",
        "held_out_test": False,
        "models": {},
        "active_threshold_relative_rms": 0.08,
        "offline_windows": ["onset800", "active800"],
        "external_task": "check_or_align_vs_acknowledge",
        "views": {k: {"crossed": {}, "external": {}} for k in base},
    }
    controls = {name: external_head(name) for name in ("frames", "timing", "prosody20")}
    for view, data in base.items():
        print("controls", view, flush=True)
        block = results["views"][view]

        def add(key, values, results_for_view=block):
            results_for_view["crossed"][key] = accuracy(
                pairs, crossed(rows, pairs, values)
            )

        add("text_only", np.zeros(len(rows)))
        samples = [s[view] for s in segments]
        add("duration", [len(w) for w in (waves if view == "full" else samples)])
        add("rms", [round(float(np.sqrt(np.mean(w**2))), 6) for w in samples])
        add(
            "active_frames",
            [
                int(active_frames(w)[1].sum())
                for w in (waves if view == "full" else samples)
            ],
        )
        add("frames", pool(data["frames"], data["length"] * 4))
        add("contour", pool(data["frames"][:, 32:], data["length"] * 4))
        for name, head in controls.items():
            block["external"][name] = accuracy(pairs, transfer(data, None, name, head))
    for name, path in models.items():
        print("encoder", name, flush=True)
        head = (
            external_head(name)
            if name in ("v5", "medium232", "unit232", "alpha157")
            else None
        )
        model, width = network(name, path)
        results["models"][name] = checksum(
            path / "ticks.onnx" if path.is_dir() else path
        )
        for view, data in base.items():
            hidden = encode(model, data, width)
            block = results["views"][view]
            block["crossed"][name] = accuracy(
                pairs, crossed(rows, pairs, pool(hidden, data["length"]))
            )
            if head is not None:
                block["external"][name] = accuracy(
                    pairs, transfer(data, hidden, name, head)
                )
        del model
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", type=Path, default=ROOT / "out/phase6/voice_probe.json"
    )
    args = parser.parse_args()
    rows = [
        json.loads(s)
        for s in (ROOT / "out/phase6/wiring_32.jsonl").read_text().splitlines()
    ]
    models = {
        key: model_path(key, None) for key in ("v5", "medium232", "unit232", "alpha157")
    }
    models = {"scale232": BASE / "scale232/pretrained.pt", **models}
    scores = evaluate(rows, read(rows), models)
    args.out.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    for view, group in scores["views"].items():
        for scope, results in group.items():
            print(view, scope, {k: v["strict_both"] for k, v in results.items()})


if __name__ == "__main__":
    main()
