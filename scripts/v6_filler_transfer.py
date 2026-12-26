import argparse
import binascii
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from v6_boundaries import fingerprint
from v6_event_probe import Panel
from v6_local_events import EVENTS, WORK, aligned, fit, logits
from v6_local_events import PROTOCOL as TRAINING
from v6_podcast_fillers import CFG, PROTOCOL, manifest, members
from v6_podcast_fillers import WORK as SOURCE

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.causal_prosody import DEFAULT_CAUSAL_MODEL, extract_causal_frames, load_causal_student
from adaptive_s2s.delivery_model import RATE, SAMPLES


def performance(cases, predictions, baseline):
    if (predictions.shape != (len(cases), 2) or baseline.shape != predictions.shape
            or not np.isfinite(predictions).all() or not np.isfinite(baseline).all()):
        raise ValueError("Each comparison needs two finite logits for both systems")

    def wins(x):
        return (np.sign(x[:, 0] - x[:, 1]) + 1) / 2

    results = {}
    episodes, labels = np.array([row[2:] for row in cases]).T
    score, reference = wins(predictions), wins(baseline)
    for task in ["all", *CFG["controls"]]:
        which = np.ones(len(cases), bool) if task == "all" else labels == task
        if not which.any():
            continue
        groups = np.unique(episodes[which])
        means = np.array([[x[which & (episodes == k)].mean() for x in [score, reference]] for k in groups])
        bootstrap = np.random.default_rng(CFG["seed"]).integers(len(groups), size=(CFG["bootstrap"]["draws"], len(groups)))
        draws = means[bootstrap].mean(1)

        def ci(x):
            return np.quantile(x, [0.025, 0.975]).tolist() if len(groups) > 1 else None

        results[task] = {
            "n": int(which.sum()), "episodes": len(groups), "ties": int((score[which] == 0.5).sum()),
            "pooled": float(score[which].mean()), "macro": float(means[:, 0].mean()),
            "ci95": ci(draws[:, 0]), "vs_v5": float((means[:, 0] - means[:, 1]).mean()),
            "delta_ci95": ci(draws[:, 0] - draws[:, 1]),
        }
    return results


def available(left):
    return left + np.array(CFG["primary"]["ticks"]) + CFG["primary"]["lag"]


def waveforms(work, names, index):
    waves = []
    for name in names:
        dest = work / "speech" / name
        if not dest.is_file():
            raise ValueError(f"Selected clip missing: {name}")
        data = dest.read_bytes()
        if binascii.crc32(data) != index[name][2]:
            raise ValueError("Clip checksum mismatch")
        audio, rate = sf.read(io.BytesIO(data), dtype="float32")
        if rate != RATE or audio.ndim != 1 or abs(len(audio) - RATE) > 32 or not np.isfinite(audio).all():
            raise ValueError("Expected a centered one-second mono waveform")
        waves.append(audio[:12 * SAMPLES])
    return np.stack(waves)


def features(waves, left):
    if left not in (0, 8) or waves.shape[1] != 12 * SAMPLES:
        raise ValueError("Unexpected prefix")
    stop = (int(available(left).max()) - left + 1) * SAMPLES
    rows = [extract_causal_frames(np.pad(audio[:stop], (left * SAMPLES, 0)))[0] for audio in waves]
    return torch.from_numpy(np.stack(rows)).float()


def head(panel, path, work):
    lag = CFG["primary"]["lag"]
    if path:
        cache = work / f"{fingerprint(path)}_{lag}.pt"
        if cache.is_file():
            artifact = torch.load(cache, map_location="cpu", weights_only=True)
            if (artifact["lag"] != lag or artifact["protocol"] != fingerprint(TRAINING)
                    or artifact["training"] != panel.sha or artifact["encoder"] != fingerprint(path)
                    or artifact["events"] != EVENTS):
                raise ValueError("Event probe mismatch")
            return artifact
    return fit(aligned(panel.encode(path, work, 48)[0], lag), panel.target)


@torch.inference_mode()
def infer(x, left, path, projection):
    if path == DEFAULT_CAUSAL_MODEL:
        model = load_causal_student(path)[0].eval()
        encode = model.encode_ticks
    elif path:
        model = AffectRuntime.load(path).model.eval()

        def encode(v):
            return model.encode(v)[0]
    else:
        def encode(v):
            return v.unflatten(1, (-1, 4)).flatten(2)
    target = EVENTS.index("filled_pause")
    scores = []
    for batch in x.split(48):
        h = encode(batch)[:, available(left)]
        scores.append(logits(projection, h)[:, :, target].mean(1))
    return torch.cat(scores).reshape(-1, 2).numpy()


def run(args):
    torch.set_num_threads(1)
    samples = manifest(args.work)
    names = [key for pair in samples for key in pair[:2]]
    if len(set(names)) != len(names):
        raise ValueError("Repeated clip")
    data = waveforms(args.work, names, members((args.work / "catalog.bin").read_bytes()))
    systems = {"v5": DEFAULT_CAUSAL_MODEL, "frames": None}
    for name, path in args.model:
        if name in systems or name not in CFG["encoders"]:
            raise ValueError("Expected a unique declared model")
        systems[name] = Path(path)
    training = Panel("train")
    readouts = {name: head(training, path, args.cache) for name, path in systems.items()}
    report = {
        "protocol": fingerprint(PROTOCOL), "training": training.sha, "projection": fingerprint(TRAINING),
        "manifest_sha256": hashlib.sha256(json.dumps(samples).encode()).hexdigest(),
        "encoders": {k: fingerprint(v) for k, v in systems.items() if v},
        "n_pairs": len(samples), "by_context": {},
    }
    for setting in ["primary", "stress"]:
        left = CFG[setting]["left_silence"]
        x = features(data, left)
        scores = {k: infer(x, left, v, readouts[k]) for k, v in systems.items()}
        result = {name: performance(samples, values, scores["v5"]) for name, values in scores.items()}
        report["by_context"][setting] = result
        for name, record in result.items():
            print(setting, name, *(round(v["macro"], 4) for v in record.values()), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=SOURCE)
    parser.add_argument("--cache", type=Path, default=WORK)
    parser.add_argument("--model", action="append", nargs=2, default=[])
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
