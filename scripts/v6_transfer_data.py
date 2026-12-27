import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from scripts import v6_transfer_body as body
from scripts.v6_cache import cached, digest, save

PLAN = Path("experiments/encoder_v6/release_plan.json")
SPEC = json.loads(PLAN.read_bytes())
BASE = Path("out/encoder_v6")
WORK = BASE / "release"
DEV = BASE / "development.npz"
CONTROL = {
    "scale232": BASE / "scale232/pretrained.pt",
    "guided_medium232": BASE / "guided_medium232_dev/guided_medium232_29.pt",
}


def require_inputs():
    if any(digest(Path(name)) != target for name, target in SPEC["pins"].items()):
        raise ValueError("Release dependency changed")


def restore(name):
    from adaptive_s2s.affect_runtime import load_model
    from scripts import run_v6_attribute_transfer as transfer
    from scripts import v6_width_transfer as extended
    from scripts.v6_attribute_gpu import load

    if name in CONTROL:
        path = CONTROL[name]
        return load_model(
            torch.load(path, map_location="cpu", weights_only=True)
        ), digest(path)
    if name == "joint":
        files = transfer.common_sources()
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            for key, path in files.items():
                if "/" not in key:
                    (root / key).symlink_to(path.resolve())
            trial = json.loads((root / "nv_paths.json").read_bytes())
            growth = json.loads((root / "nv_growth.json").read_bytes())
            model = load(root, name, trial, growth).eval()
            return model, digest(files["fit_joint.pt"])
    if name not in ("wide", "continued"):
        raise ValueError("Unknown streaming model")
    files, root, receipt = extended.selected()
    return extended.restore(files, root, name).eval(), receipt["outputs"][name + ".pt"]


def development(data=DEV):
    with np.load(data, allow_pickle=False) as z:
        lengths = z["ticks"]
        frames = z["frames"]
        if (
            lengths.ndim != 1
            or lengths.dtype.kind not in "iu"
            or lengths.shape != z["train"].shape
            or not len(lengths)
            or lengths.min() < 1
            or frames.dtype != np.int8
            or frames.shape != (lengths.sum() * 4, 42)
            or z["train"].dtype.kind != "b"
            or not z["train"].any()
            or z["train"].all()
        ):
            raise ValueError("Mismatched development frames")
        end = np.cumsum(lengths, dtype=np.int64) * 4
        return [frames[a:b] for a, b in zip([0, *end[:-1]], end, strict=True)]


@torch.inference_mode()
def read_features(model, readers, rows, batch_ticks=900):
    if model.training or batch_ticks < 1 or not rows or not readers:
        raise ValueError("Frozen features need a model in evaluation and nonempty data")
    pools = {k: body.pooled(model, k) for k in readers}
    width = model.norm.weight.numel()
    out = {k: np.empty((len(rows), width * 2), np.float32) for k in pools}
    lengths = np.array([len(r) // 4 for r in rows])
    order = np.argsort(lengths, kind="stable")
    start = 0
    while start < len(rows):
        stop = start + 1
        while (
            stop < len(rows)
            and lengths[order[stop]] * (stop + 1 - start) <= batch_ticks
        ):
            stop += 1
        ids = order[start:stop]
        selected = [torch.from_numpy(rows[i]) for i in ids]
        x = torch.nn.utils.rnn.pad_sequence(selected, batch_first=True).float() / 31.75
        mask = (
            torch.arange(x.size(1) // 4)[None, :]
            < torch.from_numpy(lengths[ids])[:, None]
        )
        hidden, _ = model.encode(x)
        if isinstance(hidden, tuple):
            if hidden[0] is not hidden[1]:
                raise ValueError("Multiple encoders for a single readout")
            hidden = hidden[0]
        for key, pool in pools.items():
            out[key][ids] = pool(hidden, mask).numpy()
        start = stop
    return out


def provenance(name, source):
    return {
        "name": name,
        "weights": source,
        "plan": digest(PLAN),
        "extractor": digest(Path(__file__)),
        "conversion": digest(Path(body.__file__)),
    }


def features(name, model, source, *, reuse=True):
    path = WORK / name / "pools.npz"
    pins = provenance(name, source)
    if not cached(path, pins):
        if reuse:
            raise ValueError("Missing release features for this model")
        data = read_features(model, SPEC["pools"][name], development())
        save(path, pins, data)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=SPEC["models"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    require_inputs()
    source, signature = restore(args.arm)
    location = features(args.arm, source, signature, reuse=False)
    print(args.arm, location.stat().st_size, digest(location))
