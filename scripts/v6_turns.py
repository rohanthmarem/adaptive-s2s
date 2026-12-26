import argparse
import hashlib
import json
import math
import time
from itertools import groupby
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from v6_boundaries import WORK, fingerprint
from v6_conversations import BASE
from v6_pause_probe import PENALTY, Pauses, contrast, swap

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.causal_prosody import (
    DEFAULT_CAUSAL_MODEL,
    extract_causal_frames,
    load_causal_student,
)
from adaptive_s2s.delivery_model import RATE, SAMPLES
from inkling_duplex.speech import (
    ONNX_TURN_FILE,
    ONNX_TURN_REPO,
    TURN_SECONDS,
    turn_features,
)

SPEC = Path("experiments/encoder_v6/turn_protocol.json")
HISTORY = TURN_SECONDS * RATE // SAMPLES


def audio(source, stop):
    if source.samplerate != RATE or not 0 < stop * SAMPLES <= len(source):
        raise ValueError("Expected a valid pause in a 16 kHz AMI headset mix")
    count = min(stop, HISTORY) * SAMPLES
    source.seek(stop * SAMPLES - count)
    wave = source.read(count, dtype="float32")
    return wave.mean(axis=1, dtype=np.float32) if wave.ndim == 2 else wave


def suffix(x, lengths):
    n = lengths[:, None]
    distance = n - torch.arange(x.size(1), device=x.device)
    parts = []
    for start, stop in ((0, 3), (3, 8), (8, 16), (16, 32)):
        mask = ((distance > start) & (distance <= stop))[:, :, None]
        parts.append((x * mask).sum(1) / mask.sum(1).clamp_min(1))
    return torch.cat(parts, dim=-1)


def predict(x, params):
    return expit(x @ np.asarray(params["weight"]) + params["bias"])


def fit(x, y):
    n = len(y)
    center = x[:n].mean(0)
    scale = max(np.sqrt(((x[:n] - center) ** 2).sum(1).mean()), 1e-5)
    classifier = LogisticRegression(max_iter=500, **PENALTY).fit(
        (x[:n] - center) / scale, y
    )
    w = classifier.coef_[0] / scale
    params = {
        "weight": w.tolist(),
        "bias": float(classifier.intercept_[0] - w @ center),
    }
    return predict(x[n:], params), params


def metrics(y, p):
    if len(y) != len(p) or not np.isfinite(p).all() or not 0 <= p.min() <= p.max() <= 1:
        raise ValueError("Invalid turn probabilities")
    n = math.ceil(len(y) / 4)
    top = np.argsort(-p, kind="stable")[:n]
    return {
        "auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "top_quarter_n": n,
        "same_speaker_rate": float(1 - y[top].mean()),
    }


def smart_turn():
    import onnxruntime
    from huggingface_hub import hf_hub_download
    from transformers import WhisperFeatureExtractor

    settings = json.loads(SPEC.read_text())
    model = Path(
        hf_hub_download(
            ONNX_TURN_REPO,
            ONNX_TURN_FILE,
            revision=settings["revision"],
            etag_timeout=5,
        )
    )
    if fingerprint(model) != settings["sha256"]:
        raise ValueError("Unexpected turn detector")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    net = onnxruntime.InferenceSession(
        str(model), options, providers=["CPUExecutionProvider"]
    )
    extractor = WhisperFeatureExtractor(chunk_length=TURN_SECONDS)

    def run(wave):
        start = time.perf_counter()
        inputs = turn_features(wave, extractor)
        result = net.run(None, {"input_features": inputs})[0][0, 0]
        return float(result), 1000 * (time.perf_counter() - start)

    return run


def inputs(folder, data):
    source = BASE / "ami_scenario" / "audio_samples"
    for name, examples in groupby(data.rows, key=lambda r: r["meeting"]):
        stops = [r["stop"] for r in examples]
        path = source / f"{name}.Mix-Headset.wav"
        metadata = [fingerprint(SPEC), data.sha, name, fingerprint(path), stops]
        key = hashlib.sha256(json.dumps(metadata).encode()).hexdigest()
        yield path, stops, folder / (key + ".npz")


def prepare(folder, data):
    run = smart_turn()
    started = time.perf_counter()
    count = 0
    for path, stops, target in inputs(folder, data):
        count += len(stops)
        if target.exists():
            continue
        raw, values, ms = [], [], []
        with sf.SoundFile(path) as source:
            for stop in stops:
                wave = audio(source, stop)
                prob, elapsed = run(wave)
                raw.append(extract_causal_frames(wave)[0].astype(np.float16))
                values.append(prob)
                ms.append(elapsed)
        frames = np.concatenate(raw)
        if (
            not np.isfinite(frames).all()
            or not np.isfinite(values).all()
            or len(frames) != 4 * sum(min(n, HISTORY) for n in stops)
        ):
            raise ValueError(f"Unexpected features in {path}")
        tmp = target.with_suffix(".part.npz")
        np.savez(tmp, frames=frames, smart=values, ms=ms)
        tmp.replace(target)
        print(
            path.stem,
            count,
            round(float(np.median(ms)), 2),
            round(time.perf_counter() - started, 1),
            flush=True,
        )


@torch.inference_mode()
def encode(model, raw, lengths, base):
    features = torch.from_numpy(raw).view(-1, 4, 42)
    n = torch.as_tensor(lengths)
    starts = torch.cumsum(n, dim=0) - n
    result = []
    for ids in torch.arange(len(n)).split(24):
        t = torch.arange(int(n[ids].max()))[None, :]
        index = (starts[ids, None] + t).masked_fill(t >= n[ids, None], 0)
        x = features[index].float()
        if model is None:
            h = x.mean(2)
        elif base:
            h = model.encode_ticks(x.flatten(1, 2))
        else:
            h = model.encode(x.flatten(1, 2))[0]
        result.append(suffix(h, n[ids]).numpy())
    return np.concatenate(result)


def cache_for(root, data, key, inputs):
    sources = [item.name for _, _, item in inputs]
    metadata = [data.sha, key, fingerprint(SPEC), sources, fingerprint(Path(__file__))]
    return root / (hashlib.sha256(json.dumps(metadata).encode()).hexdigest() + ".npz")


def extract(root, sources, path):
    base = path == DEFAULT_CAUSAL_MODEL
    key = fingerprint(path) if path else "acoustics"
    result = []
    model = None
    for data, records in sources:
        cache = cache_for(root, data, key, records)
        if not cache.exists():
            if path and model is None:
                model = (
                    load_causal_student(path)[0].eval()
                    if base
                    else AffectRuntime.load(path).model
                )
            arrays = []
            for _, stops, item in records:
                with np.load(item) as rec:
                    arrays.append(
                        encode(model, rec["frames"], np.minimum(HISTORY, stops), base)
                    )
            tmp = cache.with_suffix(".partial.npz")
            np.savez(tmp, x=np.concatenate(arrays))
            tmp.replace(cache)
        with np.load(cache) as rec:
            array = rec["x"]
            if len(array) != len(data.rows) or not np.isfinite(array).all():
                raise ValueError("Invalid pause features")
            result.append(array)
    return np.concatenate(result)


def check_models(models):
    seen = {"smart", "smart_calibrated", "raw", "v5", "smart_raw", "smart_v5"}
    for name, _ in models:
        names = {name, "smart_" + name}
        if not name.isidentifier() or names & seen:
            raise ValueError("Each turn model needs a distinct identifier")
        seen.update(names)


def evaluate(folder, train, held, models, output):
    check_models(models)
    for key in ("team", "speaker", "meeting"):
        if {r[key] for r in train.rows} & {r[key] for r in held.rows}:
            raise ValueError("Unexpected overlap across splits")
    groups = np.array([r["team"] for r in held.rows])
    a, b = [np.array([r["shift"] for r in ds.rows]) for ds in (train, held)]
    records = []
    sources = [(data, list(inputs(folder, data))) for data in (train, held)]
    for _, files in sources:
        for _, stops, item in files:
            with np.load(item) as rec:
                if len(rec["smart"]) != len(stops):
                    raise ValueError("Mismatched baseline length")
                records.append(np.column_stack((rec["smart"], rec["ms"])))
    smart, ms = np.concatenate(records).T
    base = smart[len(a) :]
    p = smart[:, None].clip(1e-5, 1 - 1e-5)
    logit = np.log(p / (1 - p))
    fixed, _ = fit(logit, a)
    order = swap(np.array([r["prefix"][-1] for r in held.rows]))
    report = {
        "protocol": fingerprint(SPEC),
        "train": train.sha,
        "held": held.sha,
        "n": len(b),
        "n_train": len(a),
        "smart_ms_p50_p95": np.quantile(ms, [0.5, 0.95]).tolist(),
        "shifts": int(b.sum()),
        "shuffled_n": int(np.sum(order != np.arange(len(b)))),
        "models": {"smart": metrics(b, base), "smart_calibrated": metrics(b, fixed)},
    }
    for name, path in [("raw", None), ("v5", DEFAULT_CAUSAL_MODEL), *models]:
        path = Path(path) if path else None
        x = extract(folder, sources, path)
        center = x[: len(a)].mean(0)
        scaled = (x - center) / max(
            np.linalg.norm(x[: len(a)] - center) / np.sqrt(len(a)), 1e-5
        )
        scored, params = fit(x, a)
        mixed = np.concatenate(
            (
                scaled,
                (logit - logit[: len(a)].mean()) / logit[: len(a)].std().clip(1e-5),
            ),
            axis=1,
        )
        combined, mix = fit(mixed, a)
        permuted = mixed[len(a) :].copy()
        permuted[:, :-1] = permuted[order, :-1]
        shuffled = predict(permuted, mix)
        for label, scores, control in (
            (name, scored, scored[order]),
            ("smart_" + name, combined, shuffled),
        ):
            fields = metrics(b, scores)
            fields.update(
                vs_smart=contrast(b, scores, base, groups),
                shuffled=metrics(b, control),
                vs_shuffled=contrast(b, scores, control, groups),
            )
            if path:
                fields["sha"] = fingerprint(path)
            report["models"][label] = fields
            print(
                label,
                *(round(fields[k], 4) for k in ("auc", "brier", "same_speaker_rate")),
                flush=True,
            )
        if path:
            readout = {
                "coefficients": params,
                "encoder": fingerprint(path),
                "train": train.sha,
                "protocol": fingerprint(SPEC),
            }
            (folder / f"{name}.json").write_text(json.dumps(readout, allow_nan=False))
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def run(args):
    folder = args.work / "turn"
    folder.mkdir(exist_ok=True, parents=True)
    train = Pauses(args.work, "train")
    held = Pauses(args.work, "test" if args.test else "validation")
    if args.prepare:
        for data in (train, held):
            prepare(folder, data)
    if args.out:
        evaluate(folder, train, held, args.model, args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=WORK)
    p.add_argument("--model", nargs=2, action="append", default=[])
    p.add_argument("--test", action="store_true")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--out", type=Path)
    torch.set_num_threads(1)
    run(p.parse_args())
