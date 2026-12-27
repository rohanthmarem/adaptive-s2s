import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

if __package__:
    from scripts.v6_nv_gpu import restore, sha
    from scripts.v6_paths_gpu import origin, rebuild
else:
    from v6_nv_gpu import restore, sha
    from v6_paths_gpu import origin, rebuild


def materialize(path, expected):
    if not path.is_file():
        pieces = sorted(path.parent.glob(path.name + ".part*"))
        if not pieces or any(
            p.name != f"{path.name}.part{i:03}" for i, p in enumerate(pieces)
        ):
            raise ValueError("Missing snapshot fragment")
        with path.open("xb") as output:
            for piece in pieces:
                with piece.open("rb") as source:
                    shutil.copyfileobj(source, output)
    if sha(path) != expected:
        raise ValueError("Snapshot or worker source differs from manifest")


def load(root, arm, trial, growth):
    path = root / ("partial12.pt" if arm == "partial12" else "fit_" + arm + ".pt")
    snap = torch.load(path, map_location="cpu", weights_only=True)
    if arm in trial["paths"]:
        if snap["path"] != arm:
            raise ValueError("Wrong path")
        parent, _, _ = origin(root, trial)
        return rebuild(parent, snap, trial)
    if snap["arm"] != arm:
        raise ValueError("Wrong base")
    return restore(snap, growth, root, "cpu")


@torch.inference_mode()
def predict(model, path, part, batch, device):
    if path.name != part["name"] or sha(path) != part["sha"] or batch < 1:
        raise ValueError("Unexpected transfer shard")
    with np.load(path) as z:
        if set(z.files) != {"x", "ticks"}:
            raise ValueError("Only frame arrays and lengths can be scored")
        x, ticks = z["x"], z["ticks"]
    if (
        x.shape != (part["ticks"] * 4, 42)
        or ticks.shape != (part["clips"],)
        or np.any(ticks <= 0)
        or ticks.dtype.kind not in "iu"
        or ticks.sum() != part["ticks"]
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid transfer frames")
    indices = np.argsort(ticks, kind="stable")
    rows = torch.from_numpy(x).to(device).split((4 * ticks).tolist())
    out = []
    for start in range(0, len(indices), batch):
        where = indices[start : start + batch]
        frames = torch.nn.utils.rnn.pad_sequence(
            [rows[i] for i in where], batch_first=True
        ).float()
        valid = torch.arange(frames.size(1) // 4, device=device)[
            None, :
        ] < torch.as_tensor(ticks[where, None], device=device)
        out.append(model(frames, valid))
    values = torch.cat(out).float().cpu().numpy()[np.argsort(indices)]
    if values.shape != (len(ticks), 3) or not np.isfinite(values).all():
        raise ValueError("Bad transfer outputs")
    return values


def run(root, target, job, device):
    request = root / "request.json"
    plan = json.loads(request.read_bytes())
    if plan["job"] != job:
        raise ValueError("Request mismatch")
    for name, checksum in plan["files"].items():
        materialize(root / name, checksum)
    trial = json.loads((root / "nv_paths.json").read_bytes())
    growth = json.loads((root / "nv_growth.json").read_bytes())
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    target.mkdir(parents=True, exist_ok=True)
    tables = {name: {} for name in plan["splits"]}
    durations = {}
    for arm in list(growth["arms"]) + trial["paths"]:
        start = time.monotonic()
        model = load(root, arm, trial, growth).to(device).eval()
        for key, split in plan["splits"].items():
            if arm not in split["arms"]:
                continue
            values = [
                predict(model, root / p["name"], p, plan["batch"], device)
                for p in split["shards"]
            ]
            tables[key][arm] = np.concatenate(values)
        del model
        durations[arm] = time.monotonic() - start
        print(arm, round(durations[arm], 1), flush=True)
    files = {}
    for key, results in tables.items():
        if set(results) != set(plan["splits"][key]["arms"]):
            raise ValueError("Missing transfer arm")
        dest = target / (key + ".npz")
        np.savez(dest, **results)
        files[dest.name] = sha(dest)
    trained = torch.load(root / "partial12.pt", map_location="cpu", weights_only=True)
    receipt = {
        "center": trained["center"].tolist(),
        "scale": trained["scale"].tolist(),
        "job": job,
        "request": sha(request),
        "outputs": files,
        "seconds": durations,
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "torch": str(torch.__version__),
    }
    (target / "complete.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--job", required=True)
    run(Path.cwd(), Path.cwd() / "results", cli.parse_args().job, "cuda")
