import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from e2v_features import WEIGHTS, digest, load_teacher
from pretrain_v6 import encode_units
from torch.nn import functional as F
from v6_conversations import BASE, file_for, identities, inventory
from v6_ssl_cache import REVISION, WIDTH, WINDOW, affect_targets, projection, quantize

from adaptive_s2s.acoustic_tokens import AcousticUnits
from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.causal_prosody import extract_causal_frames
from adaptive_s2s.conversation_speech import speech_encoder, speech_features

DIRECTORY = Path("out/encoder_v6/unit_checks")


def recordings():
    train = inventory()[0]
    seen = set().union(*(identities(r) for r in train))
    for source in ("ami", "sbc"):
        directory = BASE if source == "ami" else BASE / source
        for rec in json.loads((directory / "manifest.json").read_text()):
            if rec["split"] != "validation":
                continue
            row = rec | {"source": source, "folder": str(directory)}
            if identities(row) & seen or any(t["meeting"] == rec["meeting"] for t in train):
                raise ValueError("Unit validation cannot use a pretraining speaker or recording")
            yield source, file_for(row)


def excerpts(path):
    with sf.SoundFile(path) as f:
        if f.samplerate != 16000 or f.frames < 48 * WIDTH:
            raise ValueError(f"Expected at least 48 full windows in {path}")
        for index in np.linspace(0, f.frames // WIDTH - 1, 48, dtype=int):
            f.seek(int(index * WIDTH))
            yield f.read(WIDTH, dtype="float32", always_2d=True).mean(1)


@torch.inference_mode()
def prepare(out, device):
    out.mkdir(exist_ok=True, parents=True)
    teacher, speech, basis = load_teacher(device), speech_encoder(device), projection(device)
    for source, path in recordings():
        windows = list(excerpts(path))
        frames = np.stack([extract_causal_frames(w)[0] for w in windows])
        words, emotion = [], []
        for batch in range(0, len(windows), 8):
            audio = np.concatenate(windows[batch:batch + 8])
            mid, _ = affect_targets(teacher, audio, basis)
            hidden = torch.from_numpy(speech_features(speech, audio, batch=8)).to(device)
            words.append(quantize((hidden @ basis).cpu().numpy().reshape(-1, WINDOW, 96)))
            emotion.append(quantize(mid))
        target = out / f"{path.stem}.npz"
        np.savez(target, x=frames, speech=np.concatenate(words), middle=np.concatenate(emotion),
                 teacher=WEIGHTS, wavlm=REVISION, source=source, sha=digest(path))
        print(source, path.stem, len(windows), flush=True)


def entropy(ids, size):
    counts = torch.bincount(ids.flatten(), minlength=size)
    p = counts[counts > 0].double() / ids.numel()
    return {"unique": int(len(p)), "effective": float((-(p * p.log()).sum()).exp()), "modal": float(p.max())}


def score(logits, truth):
    if logits.shape[:2] != truth.shape or logits.ndim != 3 or len(truth) < 2:
        raise ValueError("Expected at least two aligned windows and their targets")
    shuffled = truth.roll(len(truth) // 2, 0).flatten()
    logits = logits.flatten(0, 1)
    truth = truth.flatten()
    top = logits.topk(min(5, logits.size(1)), dim=1).indices
    pred = top[:, 0]
    return {
        "frames": int(len(pred)), "top1": (truth == pred).float().mean().item(),
        "top5": (truth[:, None] == top).any(1).float().mean().item(),
        "cross_entropy_nats": F.cross_entropy(logits, truth).item(),
        "teacher": entropy(truth, logits.size(1)), "student": entropy(pred, logits.size(1)),
        "shuffled_windows": (pred == shuffled).float().mean().item(),
    }


@torch.inference_mode()
def evaluate(encoder, out):
    model = AffectRuntime.load(encoder).model
    units = AcousticUnits.load(encoder)
    target = torch.load(encoder.with_name("units.pt"), map_location="cpu", weights_only=True)
    results = {"sha": digest(encoder), "codes": units.size, "lag_ticks": units.lag, "corpora": {}}
    rows = list(recordings())
    for source in ("ami", "sbc"):
        paths = [p for k, p in rows if k == source]
        inputs = {"x": [], "speech": [], "middle": []}
        for path in paths:
            with np.load(out / f"{path.stem}.npz") as record:
                if record["sha"] != digest(path) or record["teacher"] != WEIGHTS or record["wavlm"] != REVISION:
                    raise ValueError("Wrong teacher targets")
                for key in inputs:
                    inputs[key].append(torch.from_numpy(record[key]))
        h = torch.cat([model.encode(x)[0][:, units.lag:] for x in inputs["x"]])
        logits = units.logits(h)
        n = h.size(1)
        checks = {"recordings": len(paths), "windows": len(h)}
        for i, key in enumerate(("speech", "middle")):
            t = torch.cat(inputs[key])[:, :n].float()
            normalized = (t - target["means"][i]) / target["scales"][i]
            labels = encode_units(normalized, target["books"][i])
            checks[key] = score(logits[:, :, i], labels)
            print(encoder.parent.name, source, key, {k: round(checks[key][k], 4)
                                                    for k in ("top1", "top5", "shuffled_windows")}, flush=True)
        results["corpora"][source] = checks
    (out / f"{encoder.parent.name}.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path, nargs="*")
    p.add_argument("--out", type=Path, default=DIRECTORY)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.prepare:
        prepare(args.out, args.device)
    for checkpoint in args.models:
        evaluate(checkpoint, args.out)
