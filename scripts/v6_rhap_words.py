import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts import v6_french_events as fe
from scripts import v6_rhapsodie as rh
from scripts.v6_cache import digest
from scripts.v6_final import check

DESIGN = rh.ROOT / "word_disfluency_protocol.json"
SPEC = json.loads(DESIGN.read_bytes())
WORK = rh.WORK / "words"
MODELS = SPEC["models"]


def sources():
    for path, sha in SPEC["protocols"].items():
        if digest(Path(path)) != sha:
            raise ValueError(f"Changed study input {path}")
    decision = check()
    if decision["family"] != MODELS[-1] or MODELS[0] != "v5":
        raise ValueError("Wrong encoder comparison")
    rh.verify()
    with (
        ZipFile(rh.WORK / "Rhap-meta.zip") as meta,
        ZipFile(rh.WORK / "Rhap-proso-all-textgrids.zip") as grids,
        ZipFile(rh.WORK / "Rhap-sound-wav.zip") as waves,
    ):
        rows = rh.inventory(meta, grids, waves)
        if (
            Counter(domain for _, domain in rows.values())
            != SPEC["train"] | SPEC["eval"]
        ):
            raise ValueError("Changed recording protocol")
        for name, (filename, group) in sorted(rows.items()):
            yield name, group, waves, grids.read(filename)


def join(tensor, ticks):
    spans = list(fe.windows(ticks))
    if tensor.ndim != 3 or tensor.shape[:2] != (len(spans), fe.STRIDE + fe.OVERLAP):
        raise ValueError("Incorrect encoder clock")
    values = np.concatenate(
        [
            x[fe.OVERLAP if begin else 0 : end - begin]
            for (begin, end), x in zip(spans, tensor, strict=True)
        ]
    )
    if len(values) != ticks or ticks <= fe.LAG or not np.isfinite(values).all():
        raise ValueError("Incomplete event sequence")
    return values[fe.LAG :]


def pool(words, values):
    if values.ndim != 2 or not words or not np.isfinite(values).all():
        raise ValueError("Expected finite frames and words")
    edges = np.array([(w.start, w.end) for w in words]) / fe.STEP
    if (
        edges.min() < 0
        or edges.max() > len(values) + 1e-7
        or np.any(edges[:, 0] >= edges[:, 1])
        or not np.isfinite(edges).all()
    ):
        raise ValueError("Unaligned word span")
    index = edges.astype(int).clip(max=len(values) - 1)
    summed = values.cumsum(0, dtype=np.float64)
    left = np.vstack((np.zeros_like(summed[:1]), summed[:-1]))
    area = left[index] + values[index] * (edges - index)[:, :, None]
    return ((area[:, 1] - area[:, 0]) / (edges[:, 1:] - edges[:, :1])).astype(
        np.float32
    )


def visible(words, prior):
    counts = defaultdict(lambda: np.zeros(3))
    global_counts = np.zeros(3)
    for w in prior:
        k = fe.canonical(w.text)
        row = [1, float(w.targets[2]), math.log(fe.length(w))]
        counts[k] += row
        global_counts += row
    if global_counts[0] == 0:
        raise ValueError("No training vocabulary")
    fallback = global_counts[1:] / global_counts[0]
    smooth = SPEC["lexicon"]["smoothing"]
    timing = []
    lexical = []
    history = defaultdict(list)
    for w in words:
        k = fe.canonical(w.text)
        prior_duration = history[w.speaker]
        length = math.log(fe.length(w))
        if prior_duration:
            _, prev, end = prior_duration[-1]
            pause = math.log1p(max(0.0, w.start - end) * 1000.0)
            recent = np.mean([d for _, d, _ in prior_duration[-8:]])
        else:
            prev = recent = math.log(0.25)
            pause = 0.0
        timing.append(
            (
                length,
                fe.length(w),
                pause,
                prev,
                recent,
                length - recent,
                float(bool(prior_duration)),
            )
        )
        n, h, d = counts[k]
        avg = (np.array([h, d]) + smooth * fallback) / (n + smooth)
        lexical.append(
            (
                len(k),
                length - math.log(max(1, len(k))),
                float(bool(re.fullmatch(r"euh+", k))),
                float(bool(k and prior_duration and prior_duration[-1][0] == k)),
                float(bool(k and any(u == k for u, _, _ in prior_duration[-4:]))),
                math.log1p(n),
                avg[0],
                avg[1],
                length - avg[1],
            )
        )
        prior_duration.append((k, length, w.end))
    return np.array(timing), np.array(lexical)


def crossfit(train, test):
    if train.keys() & test.keys() or len(train) < 2 or not test:
        raise ValueError("Need independent recordings")
    return {
        name: visible(
            words, (w for other, rows in train.items() if other != name for w in rows)
        )
        for name, words in (train | test).items()
    }


def acoustics(pcm):
    from adaptive_s2s.causal_prosody import extract_causal_frames
    from adaptive_s2s.delivery_model import SAMPLES

    ticks = len(pcm) // SAMPLES
    spans = list(fe.windows(ticks))
    x = np.zeros((len(spans), 4 * (fe.STRIDE + fe.OVERLAP), 42), dtype=np.float32)
    for out, (begin, end) in zip(x, spans, strict=True):
        out[: 4 * (end - begin)] = extract_causal_frames(
            pcm[begin * SAMPLES : end * SAMPLES]
        )[0]
    return x, ticks


def model_for(arm):
    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.causal_prosody import load_causal_student

    torch.set_num_threads(1)
    if arm == "v5":
        student, _, sha = load_causal_student()
        if sha != fe.SPEC["models"][arm]:
            raise ValueError("Wrong v5 encoder")
        return student.eval().encode_ticks
    file = Path(check()["checkpoints"][arm]["path"])
    if digest(file) != fe.SPEC["models"][arm]:
        raise ValueError("Wrong selected encoder")
    model = AffectRuntime.load(file).model.eval()
    return lambda frames: model.encode(frames)[0]


def serialize(arm, batch):
    import torch

    from adaptive_s2s.delivery_model import SAMPLES

    encode = model_for(arm)
    identity = digest(DESIGN) + digest(Path(__file__)) + fe.SPEC["models"][arm]
    with torch.inference_mode():
        for name, group, waves, grid in sources():
            dest = WORK / arm / (name + ".npz")
            if dest.exists():
                read(dest, identity)
                continue
            if group in SPEC["eval"]:
                x, ticks = fe.checks(fe.WORK / "frames" / (name + ".npz"))
            else:
                x, ticks = acoustics(rh.audio(waves, name))
            if fe.STEP != SAMPLES / 16000:
                raise ValueError("Wrong tick spacing")
            words, _ = rh.tokens(rh.parse(grid.decode()), (ticks - fe.LAG) * fe.STEP)
            z = np.concatenate(
                [encode(block).numpy() for block in torch.from_numpy(x).split(batch)]
            )
            hidden = pool(words, join(z, ticks))
            ticks20 = x.reshape(len(x), -1, 4, x.shape[-1])
            data = join(ticks20.mean(2), ticks)
            raw = pool(words, data)
            fe.save(dest, identity=identity, ticks=ticks, hidden=hidden, raw=raw)
            print(arm, name, len(words), flush=True)


def read(path, identity):
    with np.load(path, allow_pickle=False) as r:
        if str(r["identity"]) != identity:
            raise ValueError("Outdated word vectors")
        values = (int(r["ticks"]), r["hidden"], r["raw"])
        if not all(np.isfinite(v).all() for v in values):
            raise ValueError("Invalid recording vectors")
        return values


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=MODELS)
    p.add_argument("--batch", type=int, default=6)
    args = p.parse_args()
    serialize(args.arm, args.batch)
