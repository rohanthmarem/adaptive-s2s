import argparse
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.signal import find_peaks

from scripts import ears_voice_data as data
from scripts import v6_language_features as source
from scripts.v6_cache import cached, digest, save

ARMS = ("energy", "causal42", *data.SPEC["backbones"])
EVENTS = ("v5", "small", "large")


class Cues(NamedTuple):
    rate: float
    span: float
    gap: float
    periodic: float
    variability: float


def measure(frames, *, energy=False):
    loudness = frames[:, 32].astype(np.float32) * 12
    keep = loudness >= max(-17.0, np.percentile(loudness, 95) - 21)
    indices = np.flatnonzero(keep)
    if not indices.size:
        return Cues(0, 0, 0, 0, 0)
    voiced = keep if energy else keep & (frames[:, 36] > 0)
    active = loudness[indices[0] : indices[-1] + 1]
    contour = np.convolve(
        np.pad(active, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid"
    )
    peaks, _ = find_peaks(contour, distance=4, prominence=2)
    peaks += indices[0]
    peaks = peaks[voiced[peaks]]
    rate = len(peaks) * 50.0 / (indices[-1] - indices[0] + 1)
    gap = max(0, np.diff(indices).max(initial=0) - 1) * 0.02
    if gap < 0.1:
        gap = 0.0
    span = 0
    if not energy and voiced.sum() >= 4:
        span = np.diff(np.percentile(frames[voiced, 33].astype(float), [10, 90]))[0] * 9
    return Cues(
        float(rate),
        float(span),
        float(gap),
        float(voiced.sum() / len(indices)),
        float(loudness[keep].std()),
    )


def pooled(states, lengths):
    sizes = np.asarray(lengths)
    if sizes.sum() != len(states) or np.any(sizes < 1):
        raise ValueError("Unaligned pooling")
    cuts = np.r_[0, sizes.cumsum()[:-1]]
    x = states.astype(np.float32)
    mean = np.add.reduceat(x, cuts, axis=0, dtype=np.float64) / sizes[:, None]
    moment = np.add.reduceat(x * x, cuts, axis=0, dtype=np.float64) / sizes[:, None]
    return np.hstack((mean, np.sqrt(np.maximum(0.0, moment - mean**2)))).astype(
        np.float32
    )


def confirmed(prob):
    return float(np.minimum(prob[1:], prob[:-1]).max(initial=0.0))


def event_path(name):
    return Path("out/encoder_v6/continuous/heads") / f"{name}_temporal.pt"


def cue_head(arm):
    import torch

    from adaptive_s2s.continuous_events import CueHead

    raw = torch.load(
        data.validated(event_path(arm)), weights_only=True, map_location="cpu"
    )
    if raw["meta"]["model"] != data.SPEC["hashes"][data.SPEC["backbones"][arm]]:
        raise ValueError("Event head and encoder mismatch")
    model = CueHead(**raw["config"])
    model.load_state_dict(raw["state"], strict=True)
    return model.eval()


def features(arm, encode, head, frames, lengths):
    import torch

    chunks = np.split(frames, np.cumsum(lengths)[:-1])
    acoustic = np.array(
        [measure(x, energy=arm == "energy") for x in chunks], np.float32
    )
    events = np.zeros((len(lengths), 2), np.float32)
    if encode is not None:
        cache = source.local_states(encode, frames, lengths)
        hidden, sizes = cache["states"], cache["lengths"]
        if head is not None:
            for i, x in enumerate(np.split(hidden, np.cumsum(sizes)[:-1])):
                prob = head(torch.from_numpy(x).float()[None])[0, 2:].sigmoid().numpy()
                events[i] = [confirmed(cue) for cue in prob.T]
    else:
        hidden = frames[:, [32, 39]] if arm == "energy" else frames
        sizes = lengths
    return {
        "features": pooled(hidden, sizes),
        "measure": acoustic,
        "events": events,
        "lengths": lengths,
    }


def locations(name, arm):
    raw = data.path(data.ROOT, name)
    if not cached(raw, data.signature(name)):
        raise ValueError(f"Stale input bank for {name}")
    return data.ROOT / arm / f"{name}.npz", {
        "bank": digest(raw),
        "encoder": arm,
        "source": digest(Path(__file__)),
        "extract": digest(Path(source.__file__)),
    }


def load(arm):
    from scripts import v6_continuous_data as events

    if arm not in data.SPEC["backbones"]:
        return None, None
    filename = data.validated(Path(data.SPEC["backbones"][arm]))
    if arm in EVENTS:
        if Path(events.MODELS[arm]["path"]) != filename:
            raise ValueError("Changed event backbone")
        model = events.backbone(arm)
        return lambda x: model.encode(x)[0], cue_head(arm)
    if source.checkpoint(arm) != filename:
        raise ValueError("Unexpected release weights")
    return source.model_fn(arm), None


def prepare(arm, corpora):
    import torch

    torch.set_num_threads(1)
    with torch.inference_mode():
        loaded = None
        for name in corpora:
            target, key = locations(name, arm)
            if cached(target, key):
                continue
            _, frames, lengths = data.unpack(data.ROOT, name, data.signature(name))
            if loaded is None:
                loaded = load(arm)
            t0 = time.monotonic()
            payload = features(arm, *loaded, frames, lengths)
            elapsed = time.monotonic() - t0
            save(target, key, payload)
            print(arm, name, len(lengths), round(elapsed, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["reference", data.TEST])
    parser.add_argument("arms", nargs="+", choices=ARMS)
    args = parser.parse_args()
    for arm in args.arms:
        prepare(arm, data.SOURCES if args.stage == "reference" else (data.TEST,))
