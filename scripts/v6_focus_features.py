import argparse
import json
from pathlib import Path

import numpy as np

from v6_focus_align import read_clip
from v6_focus_source import PROTOCOL, SPEC, WORK, sha


def overlaps(times, length, step):
    spans = np.array(times, dtype=np.float32).reshape(-1, 2)
    if (length < 0 or step <= 0 or not np.isfinite(spans).all()
            or (spans[:, 0] < 0).any() or (spans[:, 1] <= spans[:, 0]).any()):
        raise ValueError("Expected positive word intervals and tick size")
    t = np.arange(length, dtype=np.float32) * step
    weight = np.maximum(0., np.minimum(t + step, spans[:, 1:]) - np.maximum(t, spans[:, :1]))
    return weight / np.maximum(weight.sum(1, keepdims=True), 1e-8)


def relative(x):
    if not len(x):
        return x.copy()
    centered = x - x.mean(0)
    return centered / np.maximum(centered.std(0), .01)


def clocks(tokens, times):
    n = len(tokens)
    if len(times) != n:
        raise ValueError("Missing word spans")
    length = np.array([len(t) for t in tokens], dtype=np.float32)
    index = np.arange(n, dtype=np.float32)
    shape = np.column_stack([length, index / max(1, n - 1), index == 0, index == n - 1,
                             np.full(n, n, np.float32)])
    if not n:
        return dict(shape=shape, duration=np.zeros((0, 6), np.float32))
    start, end = np.array(times, dtype=np.float32).T
    duration = np.log(np.maximum(1, end - start))
    speed = duration - np.log(length.clip(1))
    gap = np.log1p(np.maximum(0, start[1:] - end[:-1]))
    return dict(shape=shape, duration=np.column_stack([duration, speed, relative(duration), relative(speed),
                                                      np.r_[0., gap], np.r_[gap, 0.]]).astype(np.float32))


def measurements(weights, x):
    mean = weights @ x
    square = weights @ np.square(x)
    deviation = np.sqrt(np.maximum(square - mean ** 2, 0.))
    peak = np.zeros_like(mean)
    for row, w in enumerate(weights):
        if w.any():
            peak[row] = x[w > 0].max(0)
    return np.column_stack([mean, relative(mean), deviation, relative(peak)])


def token_features(weights, ids):
    if (ids.shape != (weights.shape[1], 4) or not np.issubdtype(ids.dtype, np.integer)
            or (ids[:, :3] < 0).any() or (ids[:, 3] < -1).any() or (ids > 255).any()):
        raise ValueError("Expected four aligned byte streams")
    values = np.zeros((len(weights), 1024), dtype=np.float32)
    for j, stream in enumerate(ids.T):
        live = stream >= 0
        for row, w in zip(values, weights, strict=True):
            np.add.at(row, 256 * j + stream[live].astype(int), w[live])
    return values


def describe(tokens, times, frames, v5, frozen, candidate, units):
    result = clocks(tokens, times)
    result["raw"] = measurements(overlaps(times, len(frames), 1), frames[:, -10:])
    result["v5"] = measurements(overlaps(times, len(v5), 4), v5)
    grid = overlaps(times, len(candidate), 4)
    result["frozen_v6"] = measurements(grid, frozen)
    result["alpha157"] = measurements(grid, candidate)
    result["codes"] = token_features(grid, units)
    return result


def extract(work, output, encoder, base):
    import torch
    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.causal_prosody import DEFAULT_CAUSAL_MODEL, extract_causal_frames, load_causal_student
    from adaptive_s2s.note_codec import LABELS

    torch.set_num_threads(1)
    source = work / "sources.json"
    manifest = work / "align.json"
    real = json.loads(manifest.read_text())
    if real["protocol"] != sha(PROTOCOL) or real["sources"] != SPEC["sources"] or sha(source) != SPEC["sources"]:
        raise ValueError("Unmatched alignment sources")
    clips = real["clips"]
    reader = AffectRuntime.load(encoder)
    lag = reader.units.lag
    frozen = AffectRuntime.load(base)
    previous = load_causal_student(DEFAULT_CAUSAL_MODEL)[0].eval()
    rows = json.loads(source.read_text())
    buffers = {"aligned": {}, "asr": {}}
    output.mkdir(exist_ok=True, parents=True)
    counts = {"aligned": "times", "asr": "greedy"}
    lengths = {arm: np.array([len(clips[r["id"]][key]) for r in rows]) for arm, key in counts.items()}
    offsets = {arm: np.r_[0, n.cumsum()] for arm, n in lengths.items()}
    fields = dict(manifest=sha(manifest), v5=sha(DEFAULT_CAUSAL_MODEL), frozen=sha(base),
                  encoder=sha(encoder / "ticks.onnx"), readout=sha(encoder / "readout.pt"), lag=lag,
                  method=sha(Path(__file__)), aligner=sha(Path(__file__).with_name("v6_focus_align.py")))
    marker = output / "features.json"
    marker.unlink(missing_ok=True)
    with torch.inference_mode():
        for i, row in enumerate(rows):
            clip = clips[row["id"]]
            if clip["source"]["audio"] != row["sha"] or clip["source"]["aligner"] != fields["aligner"]:
                raise ValueError("Invalid clip provenance")
            frames = extract_causal_frames(read_clip(work, row))[0]
            x = torch.from_numpy(frames[:len(frames) // 4 * 4])[None]
            old = previous.encode_ticks(x)[0].numpy()
            current = reader.model.encode(x)[0][0]
            reference = frozen.model.encode(x)[0][0, lag:].numpy()
            timeline = reader.units.timeline(current, [])["tokens"]
            ids = np.array([[tick.get(name, -1) for name in LABELS] for tick in timeline], dtype=np.int16)
            for arm in counts:
                if arm == "aligned":
                    tokens, times = clip["source"]["tokens"], clip["times"]
                else:
                    tokens = [t[0] for t in clip["greedy"]]
                    times = [t[1:] for t in clip["greedy"]]
                values = describe(tokens, times, frames, old, reference, current[lag:].numpy(), ids)
                for key, xw in values.items():
                    if not i:
                        path = output / f"{arm}_{key}.npy"
                        dims = (int(offsets[arm][-1]), xw.shape[1])
                        buffers[arm][key] = np.lib.format.open_memmap(path, mode="w+", dtype="<f4", shape=dims)
                    if not np.isfinite(xw).all():
                        raise ValueError("Nonfinite word feature")
                    buffers[arm][key][offsets[arm][i]:offsets[arm][i + 1]] = xw
            if not i % 100:
                print(i + 1, row["id"], flush=True)
    for group in buffers.values():
        for array in group.values():
            array.flush()
    fields["arrays"] = {p.name: sha(p) for p in sorted(output.glob("*.npy"))}
    marker.write_text(json.dumps(fields, indent=2) + "\n")
    print(len(rows), {k: int(v[-1]) for k, v in offsets.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--output", type=Path, default=WORK / "features")
    folder = WORK.parent
    extract_args = parser.parse_args()
    extract(extract_args.work, extract_args.output, folder / "alpha157", folder / "natural157/pretrained.pt")
