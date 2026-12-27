import argparse
import hashlib
from pathlib import Path

import numpy as np

from scripts import v6_transition_data as data
from scripts import v6_zed as zed
from scripts.v6_cache import digest

ROOT = zed.WORK / "development"
ARMS = ("raw", "elapsed", "v5", "guided_medium232", "unit232", "scale232", "grow18")
LOCAL = 16


def load_block(path, tag, split, offset, amount):
    with np.load(path, allow_pickle=False) as f:
        if (str(f["tag"]), str(f["split"]), int(f["offset"])) != (tag, split, offset):
            raise ValueError("Transition identity mismatch")
        x, y, n = f["x"], f["y"], f["n"]
    validate(x, n)
    lengths = y.sum(1)
    end = np.cumsum(n) - 1
    durations = np.full(len(y), zed.HOP)
    durations[end] = lengths[end]
    if (
        len(n) != amount
        or y.shape != (int(n.sum()), len(zed.LABELS))
        or not np.isfinite(y).all()
        or (y < 0).any()
        or (lengths <= 0).any()
        or (lengths > zed.HOP + 1e-8).any()
        or not np.allclose(lengths, durations, atol=1e-8)
    ):
        raise ValueError("Invalid transition supervision")
    return x, y, n


def validate(x, n):
    n = np.asarray(n)
    if (
        n.ndim != 1
        or not len(n)
        or n.dtype.kind not in "iu"
        or min(n) < 1
        or x.shape != (int(n.sum()) * 4, 42)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected four complete acoustic frames per tick")
    return n


def load_encoder(arm, spec):
    if arm not in ARMS:
        raise ValueError("Unknown encoder")
    if arm in ("raw", "elapsed"):
        return None, None
    path = Path(spec["inputs"][arm]["path"])
    if digest(path) != spec["inputs"][arm]["sha256"]:
        raise ValueError(f"Modified {arm}")
    if arm == "v5":
        from adaptive_s2s.causal_prosody import load_causal_student

        model, q, _ = load_causal_student(path)
        return model.eval(), q
    from adaptive_s2s.affect_runtime import AffectRuntime

    runtime = AffectRuntime.load(path)
    if runtime.stem is not None:
        raise ValueError("Transition study requires a common acoustic input")
    runtime.model.eval()
    return runtime, None


def project_panel(arm, runtime, x, n, *, batch=6):
    n = validate(x, n)
    if arm == "raw":
        return x.reshape(-1, 4, 42).mean(1).astype(np.float32)
    if arm == "elapsed":
        elapsed = np.concatenate([np.arange(1, int(i) + 1) for i in n]) * zed.HOP
        return np.column_stack((np.log1p(elapsed), np.minimum(elapsed, 8))).astype(
            np.float32
        )
    import torch
    from torch.nn.utils.rnn import pad_sequence

    frames = torch.from_numpy(x).float().split((4 * n).tolist())
    output = []
    with torch.inference_mode():
        for i in range(0, len(n), batch):
            lengths = n[i : i + batch]
            inputs = pad_sequence(frames[i : i + batch], batch_first=True)
            h = (
                runtime.encode_ticks(inputs)
                if arm == "v5"
                else runtime.model.encode(inputs)[0]
            )
            if h.ndim != 3 or h.shape[:2] != (len(lengths), max(lengths)):
                raise ValueError("Incorrect encoder stride")
            output.extend(
                block[:size].float().numpy()
                for size, block in zip(lengths, h, strict=True)
            )
    result = np.concatenate(output)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite output")
    return result


def reference_scores(arm, runtime, hidden, width, calibration=None):
    import torch

    from adaptive_s2s.causal_prosody import AFFECT_LABELS

    indices = [AFFECT_LABELS.index(k) for k in zed.LABELS]
    spans = [(max(0, end - (width or end)), end) for end in range(1, len(hidden) + 1)]
    h = torch.as_tensor(hidden, dtype=torch.float32)
    with torch.inference_mode():
        if arm == "v5":
            scores = []
            for i in range(0, len(h), 32):
                first, end = torch.tensor(spans[i : i + 32]).T
                ticks = first[:, None] + torch.arange(int((end - first).max()))
                mask = ticks < end[:, None]
                logits = runtime.affect_head.forward_spans(
                    h[ticks.masked_fill(~mask, 0)], mask
                )[0]
                if calibration is not None:
                    bias = calibration.affect_logit_bias or (0,) * len(AFFECT_LABELS)
                    logits = logits / max(
                        calibration.affect_temperature, 0.1
                    ) + torch.tensor(bias)
                scores.append(logits[:, indices].softmax(-1))
            return torch.cat(scores).numpy()
        scores = runtime.window_probabilities(h, spans)[:, indices]
        return (scores / scores.sum(1, keepdim=True)).numpy()


def identity(arm, source):
    return hashlib.sha256(
        (digest(Path(__file__)) + digest(data.RECIPE) + arm + digest(source)).encode()
    ).hexdigest()


def features(arm, split, offset):
    return ROOT / "features" / arm / split / f"{offset:05}.npz"


def read_cache(path, tag, n):
    with np.load(path, allow_pickle=False) as f:
        if str(f["tag"]) != tag:
            raise ValueError(f"Stale features {path}")
        h = f["h"]
    if h.ndim != 2 or h.shape[0] != n.sum() or not np.isfinite(h).all():
        raise ValueError("Mismatched cached states")
    return h


def build(arms):
    import torch

    torch.set_num_threads(1)
    spec = data.recipe()
    panels = {split: data.panel(split) for split in ("validation", "train")}
    for arm in arms:
        model, q = load_encoder(arm, spec)
        for split, items in panels.items():
            for offset in range(0, len(items), 24):
                source = ROOT / split / f"{offset:05}.npz"
                x, _, n = load_block(
                    source,
                    digest(data.RECIPE),
                    split,
                    offset,
                    len(items[offset : offset + 24]),
                )
                key = identity(arm, source)
                path = features(arm, split, offset)
                if not path.exists():
                    h = project_panel(arm, model, x, n)
                    path.parent.mkdir(exist_ok=True, parents=True)
                    temp = path.with_suffix(".partial.npz")
                    np.savez(temp, tag=key, h=h.astype(np.float16))
                    temp.replace(path)
                read_cache(path, key, n)
                if offset % 240 == 0:
                    print(arm, split, offset, len(items), flush=True)
        del model, q


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arms", nargs="+", choices=ARMS)
    build(cli.parse_args().arms)
