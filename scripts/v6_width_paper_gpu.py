import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

if __package__:
    from scripts.v6_attribute_gpu import load, materialize, sha
    from scripts.v6_nv_width_gpu import reconstruct
    from scripts.v6_paper_nv_gpu import extract
else:
    from v6_attribute_gpu import load, materialize, sha
    from v6_nv_width_gpu import reconstruct
    from v6_paper_nv_gpu import extract


def frames(model, data, arm, device):
    x = extract(model, data["x"], 48, arm, device)
    lengths = torch.from_numpy(data["lengths"])
    if (
        x.shape != (len(lengths), int(lengths.max()), 768 if arm == "wide" else 384)
        or lengths.min() < 1
        or x.dtype != torch.float16
        or not x.isfinite().all()
    ):
        raise ValueError("Invalid representation or frame clock")
    mask = torch.arange(x.shape[1])[None] < lengths[:, None]
    return x.float(), (mask.float() / lengths[:, None]).to(device)


def probe(values, weights, y, actors, repeat):
    from paper_protocol import clip_folds, run_fold, speaker_folds

    records = []
    for seed in [repeat["first_observed"], *repeat["additional_fold_seeds"]]:
        for stage in repeat["splits"]:
            torch.manual_seed(repeat["head_seed"])
            splits = (
                clip_folds(len(y), seed)
                if stage == "clip"
                else speaker_folds(actors, seed)
            )
            folds = []
            for row in splits:
                stats, pred = run_fold(values, weights, y, row, repeat["epochs"])
                folds.append(stats | {"ids": row[-1].tolist(), "pred": pred.tolist()})
            records.append({"stage": stage, "seed": seed, "folds": folds})
            print(stage, seed, len(folds), flush=True)
    return records


def evaluate(root, target, job):
    request = root / "request.json"
    plan = json.loads(request.read_bytes())
    if plan["job"] != job or not torch.cuda.is_available():
        raise ValueError("Unexpected GPU run")
    for name, expected in plan["files"].items():
        materialize(root / name, expected)
    receipt = {
        "job": job,
        "device": "cuda",
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "request": sha(request),
        "outputs": {},
    }
    if receipt["gpu"] != plan["gpu"] or receipt["torch"] != plan["torch"]:
        raise ValueError("Readout must run on the reference hardware and PyTorch build")
    settings = json.loads((root / "nv_width.json").read_bytes())
    repeat = json.loads((root / "repeat_protocol.json").read_bytes())
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    target.mkdir(parents=True, exist_ok=True)
    with np.load(root / "speech.npz") as f:
        data = dict(f)
    labels = torch.from_numpy(data["labels"]).to("cuda")
    if (
        len(labels) != 1440
        or labels.dtype != torch.long
        or len(np.unique(data["actors"])) != 24
    ):
        raise ValueError("Unexpected reference dataset")
    parent = load(
        root,
        settings["parent"],
        json.loads((root / "nv_paths.json").read_bytes()),
        json.loads((root / "nv_growth.json").read_bytes()),
    ).eval()
    for arm in plan["arms"]:
        start = time.monotonic()
        model = (
            parent
            if arm == settings["parent"]
            else reconstruct(parent, arm, settings, root)
        )
        values, weights = frames(model, data, arm, "cuda")
        model.cpu()
        scores = probe(values, weights, labels, data["actors"], repeat)
        record = {
            "arm": arm,
            "job": job,
            "steps": values.size(1),
            "width": values.size(2),
            "scores": scores,
            "elapsed": time.monotonic() - start,
        }
        output = target / (arm + ".json")
        output.write_text(json.dumps(record, allow_nan=False) + "\n")
        receipt["outputs"][arm] = sha(output)
        print(arm, round(record["elapsed"], 1), flush=True)
        del model, values, weights
    (target / "complete.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    evaluate(Path.cwd(), Path.cwd() / "results", parser.parse_args().job)
