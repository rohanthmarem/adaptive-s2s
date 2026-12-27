import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch


def signature(*parts):
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, Path):
            with part.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            part = str(part), digest
        if isinstance(part, torch.Tensor):
            part = part.detach().numpy()
        if isinstance(part, np.ndarray):
            if part.dtype.hasobject:
                raise ValueError("Expected dense numerical arrays")
            h.update(json.dumps([part.dtype.str, part.shape]).encode())
            h.update(memoryview(np.ascontiguousarray(part)).cast("B"))
        else:
            h.update(json.dumps(part, sort_keys=True, allow_nan=False).encode())
        h.update(b"\0")
    return h.hexdigest()


def study(source, data, x, weights, labels, epochs, seed):
    if x.device.type != "cpu" or torch.get_num_threads() != 1:
        raise ValueError("Fold replay requires a single CPU thread")
    return signature(
        source,
        Path(__file__),
        data,
        x,
        weights,
        labels,
        epochs,
        seed,
        torch.__version__,
        np.__version__,
    )


def execute(path, identity, split, train):
    target = path.with_suffix(".npz")
    initial = torch.get_rng_state()
    key = signature(identity, *split, initial)
    if target.exists():
        with np.load(target, allow_pickle=False) as item:
            if str(item["key"]) != key:
                raise ValueError(f"Fold state mismatch at {target}")
            pred = item["prediction"]
            state = item["state"]
            info = json.loads(str(item["info"]))
            if (
                str(item["checksum"]) != signature(key, pred, state, info)
                or state.shape != tuple(initial.shape)
                or state.dtype != np.uint8
            ):
                raise ValueError(f"Corrupt fold replay at {target}")
        torch.set_rng_state(torch.from_numpy(state))
    else:
        info, pred = train()
        state = torch.get_rng_state().numpy()
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
            np.savez(
                f,
                key=key,
                info=json.dumps(info, allow_nan=False),
                prediction=pred,
                state=state,
                checksum=signature(key, pred, state, info),
            )
        Path(f.name).replace(target)
    if (
        pred.shape != (len(split[-1]),)
        or not np.issubdtype(pred.dtype, np.integer)
        or np.any((pred < 0) | (pred >= 8))
    ):
        raise ValueError("Invalid fold prediction")
    return info, pred
