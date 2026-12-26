import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from e2v_features import datasets, digest
from e2v_study import bootstrap, contrast
from train_causal_v4 import _load_audio_16k

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.causal_prosody import extract_causal_frames
from adaptive_s2s.delivery_model import SAMPLES

PROTOCOL = Path("experiments/encoder_v6/local_affect_protocol.json")
SPEC = json.loads(PROTOCOL.read_text())
RECENCY = PROTOCOL.with_name("recency_protocol.json")


def sequences(rows, split):
    rng = np.random.default_rng(SPEC["order_seed"])
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row["split"] == split:
            groups[row["corpus"], row["speaker"], row["text"]].append(i)
    for key in sorted(groups):
        indices = sorted(groups[key], key=lambda i: rows[i]["id"])
        if len({rows[i]["label_idx"] for i in indices}) < SPEC["minimum_distinct_labels"]:
            continue
        forward = rng.permutation(indices).tolist()
        yield forward
        yield forward[::-1]


def audio_for(row):
    wave = _load_audio_16k(Path(row["path"]))
    n = len(wave) // SAMPLES
    if not n or not np.isfinite(wave).all():
        raise ValueError("No valid ticks")
    return np.ascontiguousarray(wave[:n * SAMPLES], dtype=np.float32)


def pause_starts(waveform):
    level = 10 * np.log10(np.maximum(1e-12, (waveform.reshape(-1, SAMPLES) ** 2).mean(1)))
    peak, quiet, start = -65.0, 0, 0
    for step, db in enumerate(level):
        peak = max(db, peak - 0.65)
        if db < min(-40, max(peak - 28, -65)):
            quiet += 1
        else:
            if quiet >= 3:
                start = step - 2
            quiet = 0
        yield max(start, step + 1 - 48)


@torch.inference_mode()
def replay(model, waveform, ends):
    if model.stem is not None or not ends or min(ends) <= 0 or max(ends) * SAMPLES > len(waveform):
        raise ValueError("Expected valid completed speech ticks and an acoustic-only encoder")
    wave = waveform[:max(ends) * SAMPLES]
    history = extract_causal_frames(wave)[0]
    pauses = list(pause_starts(wave))
    waves, requests = {}, []
    for end in ends:
        offsets = {"fresh_32": end - 32, "fresh_48": end - 48, "pause_48": pauses[end - 1],
                   "periodic_32": (end - 17) // 16 * 16, "hidden_reset_32": end - 32}
        for key, offset in offsets.items():
            start = max(0, offset)
            token = start, end, key == "hidden_reset_32"
            if token not in waves:
                frames = history[start * 4:end * 4] if token[2] else extract_causal_frames(wave[start*SAMPLES:end*SAMPLES])[0]
                waves[token] = torch.from_numpy(frames)
            requests.append((key, token))
    keys, frames = list(waves), list(waves.values())
    scores = {}
    width = 1 if hasattr(model.model, "engine") else 32
    for i in range(0, len(frames), width):
        values = frames[i:i + width]
        batch = torch.nn.utils.rnn.pad_sequence(values, batch_first=True)
        hidden, _ = model.model.encode(batch)
        mask = torch.arange(hidden.shape[1])[None] < torch.tensor([len(v) // 4 for v in values])[:, None]
        probs = model.probabilities(hidden, mask)
        scores.update(zip(keys[i:i + width], probs, strict=True))
    result = defaultdict(list)
    for k, token in requests:
        result[k].append(scores[token])
    return {k: torch.stack(v) for k, v in result.items()}


@torch.inference_mode()
def score_sequence(model, clips, reset, recency=None):
    stream = model.stream()
    spans = []
    offset = 0
    gap = 2 if recency is None else recency
    for i, wave in clips:
        if offset and gap:
            stream.push(np.zeros(SAMPLES * gap, np.float32))
            offset += gap
        stream.push(wave)
        end = offset + len(wave) // SAMPLES
        spans.append((offset, end))
        if i not in reset:
            clean = model.stream().complete(wave)
            reset[i] = model.probabilities(torch.cat(clean.segments, 1), torch.ones(1, end - offset, dtype=torch.bool))[0]
        offset = end
    h = torch.cat(stream.segments, dim=1)[0]
    scores = {
        "prefix": model.window_probabilities(h, [(0, b) for _, b in spans]),
        "trailing_32": model.window_probabilities(h, [(max(0, b - 32), b) for _, b in spans]),
        "known_span": model.window_probabilities(h, spans),
        "independent_reset": torch.stack([reset[i] for i, _ in clips]),
    }
    torch.testing.assert_close(scores["prefix"][0], scores["independent_reset"][0], rtol=1e-4, atol=1e-5)
    if recency is not None:
        scores.update(replay(model, np.concatenate(stream.audio), [b for _, b in spans]))
    return scores


def measure(rows, scores, listener=False):
    labels = np.array([np.argmax(r["soft_target"]) if listener else r["label_idx"] for r in rows])
    classes = rows[0]["n_classes"]
    hits = {arm: (values[:, :classes].argmax(1) == labels).astype(float) for arm, values in scores.items()}
    report, draws = bootstrap(rows, hits)
    for name, values in scores.items():
        report["models"][name]["unrestricted"] = float((values.argmax(1) == labels).mean())
        if name != "prefix":
            contrast(report, draws, name, "prefix")
    report["unique_clips"] = len({r["id"] for r in rows})
    return report


def benchmark(model, rows, order, recency=None):
    cache, records = {}, []
    predictions = defaultdict(list)
    changed = []
    for group in order:
        clips = [(i, audio_for(rows[i])) for i in group]
        scores = score_sequence(model, clips, cache, recency)
        records.extend(rows[i] for i in group)
        changed.extend([False, *(rows[x]["label_idx"] != rows[y]["label_idx"] for x, y in itertools.pairwise(group))])
        for k, p in scores.items():
            predictions[k].append(p.numpy())
    arrays = {k: np.concatenate(v) for k, v in predictions.items()}
    if any(not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Non-finite predictions")
    report = {}
    for corpus in ("cremad", "ravdess"):
        active = np.array([r["corpus"] == corpus for r in records])
        conditions = {"all_positions": active, "after_change": active & changed}
        if corpus == "cremad":
            conditions["listener_after_change"] = conditions["after_change"] & np.array(
                [r["corpus"] == "cremad" and max(r["soft_target"]) > 0.5 for r in records]
            )
        report[corpus] = {}
        for name, select in conditions.items():
            subset = [records[i] for i in np.flatnonzero(select)]
            by_arm = {k: v[select] for k, v in arrays.items()}
            summary = measure(subset, by_arm, name.startswith("listener"))
            report[corpus][name] = summary
            print(corpus, name, summary["n"], {k: round(v["accuracy"], 4) for k, v in summary["models"].items()}, flush=True)
    return report


def main(args):
    split = "test" if args.test else "validation"
    rows = datasets()[0]
    order = list(sequences(rows, split))
    ids = [[rows[i]["id"] for i in indices] for indices in order]
    key = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    report = {"split": split, "protocol": digest(PROTOCOL), "sequences": len(order), "order": key, "models": {}}
    if args.recency is not None:
        report.update(recency_protocol=digest(RECENCY), gap_ticks=args.recency)
    for path in args.models:
        name = path.stem
        if name in report["models"]:
            raise ValueError("Duplicate model")
        runtime = AffectRuntime.load(path)
        sha = {p: digest(path / p) for p in ["readout.pt", "ticks.onnx"]} if path.is_dir() else digest(path)
        report["models"][name] = {"sha": sha, **benchmark(runtime, rows, order, args.recency)}
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recency", type=int, choices=(0, 2))
    parser.add_argument("--test", action="store_true")
    torch.set_num_threads(1)
    main(parser.parse_args())
