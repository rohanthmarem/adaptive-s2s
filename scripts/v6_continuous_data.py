import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.causal_prosody import EVENT_LABELS, load_causal_student
from adaptive_s2s.continuous_events import blocked_encode
from scripts.v6_cache import cached, digest

ROOT = Path("out/encoder_v6/continuous")
PLAN_PATH = Path("experiments/encoder_v6/continuous_events_plan.json")
PLAN = json.loads(PLAN_PATH.read_bytes())
MODELS = PLAN["inputs"]
EXTRACTORS = [
    Path(v)
    for v in (
        "src/adaptive_s2s/continuous_events.py",
        "src/adaptive_s2s/streaming_affect.py",
        "src/adaptive_s2s/causal_prosody.py",
        "scripts/v6_continuous_data.py",
    )
]


def verify():
    for key, sha in PLAN["source"].items():
        if digest(Path(key)) != sha:
            raise ValueError(f"Modified conversation source {key}")
    for record in MODELS.values():
        if digest(Path(record["path"])) != record["sha"]:
            raise ValueError(f"Modified model {record['path']}")
    if EVENT_LABELS != ("laugh", "filler"):
        raise ValueError("Unexpected event order")


def sessions(split, source=None):
    real = source is None
    if real:
        from v6_spans import checked_entries

        source = checked_entries()
    corpus = "sbc" if split == "sbc" else "ami_scenario"
    key = "test" if split == "sbc" else split
    rows = [r for r in source if r["split"] == key and r["source"] == corpus]
    if len({r["meeting"] for r in rows}) != len(rows):
        raise ValueError("Duplicate recordings")
    if real:
        expected = {"train": 83, "sbc": 11, "validation": 20, "test": 20}
        if len(rows) != expected[split]:
            raise ValueError(f"Unexpected {split} population of {len(rows)}")
        if split in ("validation", "test") and len({r["team"] for r in rows}) != 5:
            raise ValueError("Unexpected number of teams")
    return sorted(rows, key=lambda r: r["meeting"])


class Baseline:
    def __init__(self):
        self.model = load_causal_student(Path(MODELS["v5"]["path"]))[0].eval()

    def encode(self, x):
        return self.model.encode_ticks(x), None


def backbone(name):
    if name == "v5":
        return Baseline()
    model = AffectRuntime.load(Path(MODELS[name]["path"]))
    if model.stem:
        raise ValueError("This comparison only accepts causal acoustic frames")
    return model.model.eval()


def files(row, name, root):
    frames = Path(row["folder"]) / "causal" / (row["meeting"] + ".npy")
    saved = root / name / frames.name
    meta = {
        "encoder": MODELS[name]["sha"],
        "frames": digest(frames),
        "ticks": row["ticks"],
        "plan": digest(PLAN_PATH),
        "inputs": [digest(p) for p in EXTRACTORS],
    }
    return frames, saved, meta


def load_signal(row, name, root=ROOT):
    _, path, meta = files(row, name, root)
    if not cached(path, meta):
        raise ValueError(f"Missing or stale feature cache at {path}")
    data = np.load(path, mmap_mode="c")
    if data.ndim != 2 or data.shape[0] != row["ticks"] or data.dtype != np.float16:
        raise ValueError(f"Malformed feature cache at {path}")
    return data


@torch.inference_mode()
def cache_signal(row, name, model, root=ROOT):
    frames, path, meta = files(row, name, root)
    if cached(path, meta):
        return False
    x = np.load(frames)
    if x.shape != (4 * row["ticks"], 42) or not np.isfinite(x).all():
        raise ValueError(f"Unexpected frames {frames} {x.shape}")
    hidden = blocked_encode(model, torch.from_numpy(x).float()).half().numpy()
    if (
        hidden.shape[0] != row["ticks"]
        or hidden.ndim != 2
        or not np.isfinite(hidden).all()
    ):
        raise ValueError("Invalid hidden trajectory")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.save(handle, hidden, allow_pickle=False)
    tmp.replace(path)
    tmp.write_text(
        json.dumps({"inputs": meta, "sha": digest(path)}, sort_keys=True) + "\n"
    )
    tmp.replace(path.with_suffix(".json"))
    return True


def extract(args):
    torch.set_num_threads(1)
    verify()
    start = time.monotonic()
    rows = [r for split in args.splits for r in sessions(split)]
    model = backbone(args.model)
    for i, row in enumerate(rows, 1):
        if args.budget > 0 and time.monotonic() - start > args.budget:
            print("Saved resume point", i - 1, len(rows), flush=True)
            return
        if cache_signal(row, args.model, model) or i == len(rows):
            print(
                args.model,
                i,
                len(rows),
                row["ticks"],
                round(time.monotonic() - start, 2),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS)
    p.add_argument("splits", nargs="+", choices=["train", "validation", "test", "sbc"])
    p.add_argument("--budget", type=int, default=0)
    extract(p.parse_args())
