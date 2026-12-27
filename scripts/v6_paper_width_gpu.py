import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

if __package__:
    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
    from scripts.v6_cache import digest
else:
    from streaming_affect import EncoderConfig, StreamingAffect
    from v6_cache import digest


def restore_file(path, expected):
    if not path.is_file():
        parts = sorted(path.parent.glob(path.name + ".part*"))
        if not parts or any(
            piece.name != f"{path.name}.part{i:03}" for i, piece in enumerate(parts)
        ):
            raise ValueError("Incomplete model shards")
        with path.open("xb") as out:
            for p in parts:
                with p.open("rb") as stream:
                    shutil.copyfileobj(stream, out)
    if digest(path) != expected:
        raise ValueError("GPU asset differs from manifest")


@torch.no_grad()
def encode(path, data, config, device, batch):
    frames, lengths = data["x"], data["lengths"]
    if (
        batch < 1
        or frames.ndim != 3
        or not len(frames)
        or frames.shape[2] != 42
        or len(frames) != len(lengths)
        or lengths.ndim != 1
        or not np.issubdtype(lengths.dtype, np.integer)
        or lengths.min() < 1
        or frames.shape[1] != lengths.max() * 4
        or not np.isfinite(frames).all()
        or digest(path) != config["sha256"]
    ):
        raise ValueError("Invalid frame panel or checkpoint")
    snapshot = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model = StreamingAffect(EncoderConfig(**snapshot["config"]))
    if model.cfg.width != config["width"]:
        raise ValueError("Encoder width mismatch")
    model.load_state_dict(snapshot["weights"], strict=True)
    model.to(device).eval().requires_grad_(False)
    states = []
    for lo in range(0, len(frames), batch):
        part = torch.from_numpy(frames[lo : lo + batch]).to(device, dtype=torch.float32)
        states.append(model.encode(part)[0].half())
    x = torch.cat(states, 0)
    if x.shape != (len(frames), int(lengths.max()), model.cfg.width) or not torch.isfinite(x).all():
        raise ValueError("Invalid encoder output")
    size = torch.from_numpy(lengths).long()
    weights = (torch.arange(x.shape[1])[None] < size[:, None]).float() / size[:, None]
    return x.float(), weights.to(device)


def evaluate(root, target, job):
    request = root / "request.json"
    spec = json.loads(request.read_bytes())
    if spec["job"] != job:
        raise ValueError("Different job")
    for name, sha in spec["files"].items():
        restore_file(root / name, sha)
    import paper_protocol as protocol

    config = json.loads((root / "paper_width_plan.json").read_bytes())
    repeat = json.loads((root / "repeat_protocol.json").read_bytes())
    seeds = [repeat["first_observed"], *repeat["additional_fold_seeds"]]
    with np.load(root / "speech.npz", allow_pickle=False) as z:
        data = dict(z)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda"
    y = torch.from_numpy(data["labels"]).to(device)
    if (
        len(y) != config["cases"]
        or len(np.unique(data["actors"])) != config["speakers"]
        or y.dtype != torch.long
        or "T4" not in torch.cuda.get_device_name()
    ):
        raise ValueError("Wrong speech membership or device")
    receipt = {
        "job": job,
        "device": device,
        "gpu": torch.cuda.get_device_name(),
        "request": digest(request),
        "outputs": {},
        "torch": torch.__version__,
    }
    target.mkdir(parents=True, exist_ok=True)
    for name in config["compare"]:
        start = time.monotonic()
        item = config["conditions"][name]
        x, w = encode(root / (name + ".pt"), data, item, device, config["compute"]["max_batch"])
        rows = []
        for seed in seeds:
            for stage in repeat["splits"]:
                torch.manual_seed(repeat["head_seed"])
                splits = (
                    protocol.clip_folds(len(y), seed)
                    if stage == "clip"
                    else protocol.speaker_folds(data["actors"], seed)
                )
                results = []
                for indices in splits:
                    report, pred = protocol.run_fold(x, w, y, indices, repeat["epochs"])
                    results.append(report | {"ids": indices[-1].tolist(), "pred": pred.tolist()})
                rows.append({"stage": stage, "seed": seed, "folds": results})
                print(
                    name, seed, stage, len(results), round(time.monotonic() - start, 3), flush=True
                )
        out = target / f"{name}.json"
        record = {
            "arm": name,
            "job": job,
            "encoder": item["sha256"],
            "width": x.shape[2],
            "steps": x.shape[1],
            "scores": rows,
            "elapsed": time.monotonic() - start,
        }
        out.write_text(json.dumps(record, allow_nan=False) + "\n")
        receipt["outputs"][name] = digest(out)
        del x, w
    (target / "complete.json").write_text(json.dumps(receipt, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    evaluate(Path.cwd(), Path.cwd() / "results", parser.parse_args().job)
