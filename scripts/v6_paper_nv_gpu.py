import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

if __package__:
    from scripts.v6_attribute_gpu import load, materialize, sha
else:
    from v6_attribute_gpu import load, materialize, sha


@torch.inference_mode()
def extract(model, frames, batch, arm, device):
    model.to(device).eval()
    parts = []
    for start in range(0, len(frames), batch):
        x = torch.from_numpy(frames[start : start + batch]).to(
            device, dtype=torch.float32
        )
        if arm == "v5":
            h = model.backbone.encode_ticks(x)
        elif hasattr(model, "blocks"):
            (v, a), _ = model.encode(x)
            h = torch.cat([v, a], dim=2) if arm == "fork" else v
        else:
            h = model.body.encode(x)[0]
        if tuple(h.shape[:2]) != (len(x), x.shape[1] // 4):
            raise ValueError("Encoder changed the 80 ms clock")
        parts.append(h.half())
    return torch.cat(parts, dim=0)


def features(root, data, arm, cfg, device):
    if arm == "emotion2vec_base":
        path = root / "reference.pt"
        snap = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if sha(path) != cfg["e2v"] or snap["clip_hash"] != cfg["identity"]:
            raise ValueError("Changed emotion2vec frames")
        x, lengths = snap["x"], snap["lengths"]
    else:
        trial = json.loads((root / "nv_paths.json").read_bytes())
        growth = json.loads((root / "nv_growth.json").read_bytes())
        model = load(root, arm, trial, growth)
        x = extract(model, data["x"], 48, arm, device)
        lengths = torch.from_numpy(data["lengths"])
    if (
        len(x) != len(data["labels"])
        or x.dtype != torch.float16
        or x.shape[1] != int(lengths.max())
        or lengths.min() < 1
        or not x.isfinite().all()
    ):
        raise ValueError("Invalid frame representation")
    mask = torch.arange(x.shape[1])[None] < lengths[:, None]
    weights = (mask.float() / lengths[:, None]).to(device)
    return x.to(device, dtype=torch.float32), weights


def evaluate(root, target, job, device):
    from paper_protocol import clip_folds, run_fold, speaker_folds

    request = root / "request.json"
    sent = json.loads(request.read_bytes())
    if sent["job"] != job:
        raise ValueError("Wrong study")
    for name, hash_ in sent["files"].items():
        materialize(root / name, hash_)
    cfg = json.loads((root / "nv_paper_plan.json").read_bytes())
    repeat = json.loads((root / "repeat_protocol.json").read_bytes())
    seeds = [repeat["first_observed"], *repeat["additional_fold_seeds"]]
    if device != "cuda" or not torch.cuda.is_available():
        raise ValueError("CUDA readout protocol required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    target.mkdir(parents=True, exist_ok=True)
    with np.load(root / "speech.npz") as f:
        data = dict(f)
    y = torch.from_numpy(data["labels"]).to(device)
    if len(y) != 1440 or y.dtype != torch.long or len(np.unique(data["actors"])) != 24:
        raise ValueError("RAVDESS Speech inputs only")
    receipt = {
        "job": job,
        "request": sha(request),
        "device": device,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "outputs": {},
    }
    for arm in cfg["primary"] + cfg["controls"]:
        start = time.monotonic()
        x, weights = features(root, data, arm, cfg, device)
        record = {
            "job": job,
            "arm": arm,
            "width": x.size(2),
            "steps": x.size(1),
            "scores": [],
        }
        for seed in seeds:
            for stage in cfg["stages"]:
                torch.manual_seed(repeat["head_seed"])
                splits = (
                    clip_folds(len(y), seed)
                    if stage == "clip"
                    else speaker_folds(data["actors"], seed)
                )
                group = {"stage": stage, "seed": seed, "folds": []}
                for indices in splits:
                    report, pred = run_fold(x, weights, y, indices, repeat["epochs"])
                    group["folds"].append(
                        report | {"ids": indices[-1].tolist(), "pred": pred.tolist()}
                    )
                record["scores"].append(group)
                accuracy = np.mean([fold["WA"] for fold in group["folds"]])
                print(
                    arm,
                    stage,
                    seed,
                    round(accuracy, 4),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        del x, weights
        record["elapsed"] = time.monotonic() - start
        dest = target / f"{arm}.json"
        dest.write_text(json.dumps(record, allow_nan=False) + "\n")
        receipt["outputs"][arm] = sha(dest)
    (target / "complete.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    evaluate(Path.cwd(), Path.cwd() / "results", parser.parse_args().job, "cuda")
