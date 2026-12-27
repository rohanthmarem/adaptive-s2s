import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore(path, expected):
    if not path.exists():
        parts = sorted(path.parent.glob(path.name + ".part*"))
        if not parts or any(
            p.name != f"{path.name}.part{i:03d}" for i, p in enumerate(parts)
        ):
            raise ValueError("Incomplete input")
        with path.open("xb") as stream:
            for part in parts:
                with part.open("rb") as src:
                    shutil.copyfileobj(src, stream)
    if digest(path) != expected:
        raise ValueError("Invalid worker input")


def normalize(x, sizes, n_train):
    if (
        x.ndim != 2
        or sizes.ndim != 1
        or sizes.dtype.kind not in "iu"
        or not 0 < n_train < len(sizes)
        or sizes.min() <= 0
        or sizes.sum() != len(x)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid packed input")
    cut = sizes[:n_train].sum()
    center = x[:cut].mean(axis=0, dtype=np.float64)
    ss = np.zeros(x.shape[1], np.float64)
    for offset in range(0, cut, 4096):
        ss += np.square(x[offset : min(offset + 4096, cut)] - center).sum(0)
    z = x.astype(np.float32)
    z -= center
    z /= np.maximum(np.sqrt(ss / cut), 1e-5)
    return z


def targets(expressed, mass):
    if (
        expressed.ndim != 1
        or expressed.dtype.kind not in "iu"
        or mass.shape != (len(expressed), 7)
        or len(expressed) == 0
        or expressed.min() < 0
        or expressed.max() >= 7
        or mass.min() < 0
        or not np.allclose(mass.sum(1), 1, rtol=0, atol=1e-6)
        or not np.allclose(mass * 5, np.rint(mass * 5), rtol=0, atol=1e-6)
    ):
        raise ValueError("Expected seven labels and five judgments per clip")
    eye = np.eye(7, dtype=np.float32)
    return {
        "expressed": eye[expressed],
        "plurality": eye[mass.argmax(1)],
        "distribution": mass.astype(np.float32),
    }


def select(logits, q, label):
    if (
        logits.ndim != 3
        or logits.shape[0] < 1
        or logits.shape[1:] != q.shape
        or q.ndim != 2
        or q.shape[1] != 7
        or not np.isfinite(logits).all()
        or not np.isfinite(q).all()
        or label not in ("expressed", "plurality", "distribution")
    ):
        raise ValueError("Unexpected validation trajectory")
    z = logits.astype(np.float64)
    z -= z.max(2, keepdims=True)
    z -= np.log(np.exp(z).sum(2, keepdims=True))
    risk = -(z * q[None]).sum(2).mean(1)
    accuracy = (z.argmax(2) == q.argmax(1)).mean(1)
    best = int(np.argmin(risk) if label == "distribution" else np.argmax(accuracy))
    return {"epoch": best + 1, "accuracy": accuracy.tolist(), "loss": risk.tolist()}


def orders(n, seed, epochs):
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(n) for _ in range(epochs)])


def model(width):
    import torch
    from torch import nn

    class Dense(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(width, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU()
            )
            self.output = nn.Linear(256, 7)

        def forward(self, frames, weights):
            hidden = self.layers(frames)
            return self.output(torch.bmm(weights[:, None], hidden).squeeze(1))

    return Dense()


class Inputs:
    def __init__(self, packed, sizes, counts, device):
        import torch

        if len(counts) != 3 or min(counts) <= 0 or sum(counts) != len(sizes):
            raise ValueError("Incorrect split support")
        self.train, self.valid, self.test = map(int, counts)
        self.data = torch.from_numpy(normalize(packed, sizes, self.train)).to(device)
        self.width = packed.shape[1]
        self.device = device
        lengths = torch.as_tensor(sizes, dtype=torch.long, device=device)
        cut = lengths.cumsum(0) - lengths
        steps = torch.arange(int(sizes.max()), device=device)[None, :]
        mask = steps < lengths[:, None]
        self.weights = mask.float() / lengths[:, None]
        self.positions = (cut[:, None] + steps).masked_fill(~mask, 0)

    def gather(self, ids):
        return self.data[self.positions[ids]], self.weights[ids]

    def evaluate(self, net, batch_size, test=False):
        import torch

        start = self.train + self.valid if test else self.train
        end = start + (self.test if test else self.valid)
        with torch.inference_mode():
            return (
                torch.cat(
                    [
                        net(*self.gather(slice(i, min(i + batch_size, end))))
                        for i in range(start, end, batch_size)
                    ]
                )
                .cpu()
                .numpy()
            )


def fit(features, q, seed, label, settings):
    import torch

    if q.shape != (features.train + features.valid, 7):
        raise ValueError("The worker accepts training and development labels only")
    batch = settings["batch_size"]
    torch.manual_seed(seed)
    params = model(features.width).to(features.device)
    optimizer = torch.optim.Adam(
        params.parameters(), lr=settings["adam_lr"], fused=features.device == "cuda"
    )
    perms = orders(features.train, seed, settings["epochs"])
    y = torch.from_numpy(q[: features.train]).to(features.device)
    predictions = []
    weights = []
    for order in torch.from_numpy(perms).to(features.device):
        params.train()
        for ids in order.split(batch):
            optimizer.zero_grad(set_to_none=True)
            logits = params(*features.gather(ids))
            loss = torch.nn.functional.cross_entropy(logits, y[ids])
            loss.backward()
            optimizer.step()
        params.eval()
        predictions.append(features.evaluate(params, batch))
        weights.append({k: v.detach().clone() for k, v in params.state_dict().items()})
    valid = np.stack(predictions)
    choice = select(valid, q[features.train :], label)
    selected = weights[choice["epoch"] - 1]
    params.load_state_dict(selected)
    final = features.evaluate(params, batch, test=True)
    return (
        choice | {"order": hashlib.sha256(perms.tobytes()).hexdigest()},
        {"valid": valid, "test": final}
        | {k: v.cpu().numpy() for k, v in selected.items()},
    )


def task_name(label, seed):
    return f"{label}.{seed}"


def run(root, folder, job):
    import torch

    path = root / "request.json"
    request = json.loads(path.read_bytes())
    if job != request["job"] or not torch.cuda.is_available():
        raise ValueError("Unexpected GPU trial")
    for key, sha in request["files"].items():
        restore(root / key, sha)
    spec = json.loads((root / "italian_plan.json").read_bytes())
    settings = spec["supervised"]
    with np.load(root / "authority.npz", allow_pickle=False) as a:
        if set(a.files) != {"expressed", "distribution", "counts"}:
            raise ValueError("Unexpected label array")
        counts = a["counts"].tolist()
        labels = targets(a["expressed"], a["distribution"])
    if (
        counts != [spec["partition"][k][0] for k in ("train", "dev", "test")]
        or len(labels["expressed"]) != sum(counts[:2])
        or list(labels) != settings["labels"]
    ):
        raise ValueError("Unexpected label inventory")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    receipt = {
        "job": job,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "request": digest(path),
        "outputs": {},
    }
    folder.mkdir(parents=True, exist_ok=True)
    for name in settings["models"]:
        with np.load(root / (name + ".npz"), allow_pickle=False) as a:
            if set(a.files) != {"x", "lengths"}:
                raise ValueError("Unrecognized input file")
            features = Inputs(a["x"], a["lengths"], counts, "cuda")
        if features.width != request["widths"][name]:
            raise ValueError("Changed probe width")
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        outputs = {}
        runs = {}
        for seed in settings["seeds"]:
            for label, q in labels.items():
                key = task_name(label, seed)
                runs[key], values = fit(features, q, seed, label, settings)
                if not all(np.isfinite(a).all() for a in values.values()):
                    raise ValueError("Invalid prediction")
                outputs.update({f"{key}.{k}": x for k, x in values.items()})
                print(
                    name,
                    key,
                    runs[key]["epoch"],
                    round(time.monotonic() - started, 1),
                    flush=True,
                )
        destination = folder / (name + ".npz")
        np.savez(destination, **outputs)
        receipt["outputs"][name] = {
            "runs": runs,
            "weights_and_scores": digest(destination),
            "seconds": time.monotonic() - started,
            "peak": torch.cuda.max_memory_allocated(),
        }
        tmp = folder / "receipt.next"
        tmp.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        tmp.replace(folder / "receipt.json")
        del features, outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    run(Path.cwd(), Path("results"), parser.parse_args().job)
