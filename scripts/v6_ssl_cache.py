import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from e2v_features import WEIGHTS, digest, load_teacher
from torch.nn import functional as F
from v6_conversations import BASE, file_for, inventory

from adaptive_s2s.causal_prosody import CausalAcousticState, extract_causal_frames
from adaptive_s2s.conversation_speech import REVISION, speech_encoder, speech_features
from adaptive_s2s.delivery_model import SAMPLES, STEPS

WINDOW = 64
WIDTH = WINDOW * SAMPLES
CACHE = Path("out/encoder_v6/ssl")
VERSION = "window64-centred-teachers-projection96-1"


def record_version(source):
    return VERSION + {"sbc": "-pcm16", "naturalvoices": "-per-window"}.get(source, "")


def training_sources(extension=None, expanded=False):
    yield from sources(expanded)
    if extension is not None:
        from v6_naturalvoices import sources as podcast_sources

        yield from podcast_sources(extension)


def sources(expanded=False):
    rows, _ = inventory()
    for row in rows:
        folder = Path(row["folder"])
        name = row["meeting"]
        if row["source"] == "sbc":
            yield file_for(row), "sbc", folder / "causal_pcm16" / f"{name}.npy", None
        else:
            yield file_for(row), row["source"], folder / "causal" / f"{name}.npy", folder / "wavlm" / f"{name}.npy"
    interviews = BASE / "coraal" / ("expanded.json" if expanded else "manifest.json")
    if expanded and not interviews.is_file():
        raise ValueError("Run v6_interviews.py --expanded first")
    if interviews.exists():
        for group in json.loads(interviews.read_text())["archives"]:
            for row in group["items"]:
                path = interviews.parent / row["path"]
                yield path, "coraal", path.parent / "causal" / f"{path.stem}.npy", None


def acoustic(path, limit=None):
    state = CausalAcousticState()
    blocks = []
    with sf.SoundFile(path) as f:
        if f.samplerate != 16000:
            raise ValueError(f"Expected mono 16 kHz audio in {path}")
        for block in f.blocks(16 * WIDTH, dtype="float32", always_2d=True, frames=limit or -1):
            frames, _, state = extract_causal_frames(block.mean(1), state)
            blocks.append(frames.astype(np.float16))
    return np.concatenate(blocks)


def prepare_acoustics(args):
    for path, source, causal, _ in sources(args.expanded):
        if source not in {"coraal", "sbc"} or not path.exists():
            continue
        stamp = causal.with_suffix(".sha256")
        checksum = digest(path)
        if causal.exists() and stamp.exists() and stamp.read_text() == checksum:
            continue
        start = time.perf_counter()
        features = acoustic(path)
        if len(features) != sf.info(path).frames // 320 or not np.isfinite(features).all():
            raise ValueError(f"Acoustic cache failed for {path}")
        causal.parent.mkdir(exist_ok=True)
        temp = causal.with_suffix(".part.npy")
        np.save(temp, features)
        temp.replace(causal)
        stamp.write_text(checksum)
        print(path.stem, len(features), round(len(features) * 0.02 / (time.perf_counter() - start), 1), flush=True)


def quantize(x):
    if not np.isfinite(x).all():
        raise ValueError("Invalid projected features")
    return np.rint(np.clip(x.astype(np.float32), -4, 4) * 31.75).astype(np.int8)


def projection(device):
    basis = torch.randn(768, 96, generator=torch.Generator().manual_seed(17))
    return torch.linalg.qr(basis).Q.to(device)


@torch.inference_mode()
def affect_targets(teacher, audio, basis):
    x = torch.from_numpy(audio).to(basis.device).reshape(-1, WIDTH)
    x = F.pad(F.layer_norm(x, (WIDTH,)), (80, 0))
    result = teacher.extract_features(x)
    final = result["x"]
    middle = result["layer_results"][3][:, -WINDOW * STEPS :]
    if final.size(1) != WINDOW * STEPS or final.shape != middle.shape:
        raise ValueError("Target timing mismatch")
    mid_tick = F.layer_norm(middle.float(), (768,)).view(len(x), WINDOW, STEPS, -1).mean(2)
    return (mid_tick @ basis).cpu().numpy(), final.float().mean(1).cpu().numpy()


def generate_record(path, source, causal, cached_wavlm, target, models, batch, smoke):
    start = time.perf_counter()
    with sf.SoundFile(path) as f:
        n = len(f) // WIDTH
        if f.samplerate != 16000 or n < 1:
            raise ValueError(f"Bad SSL recording {path}")
        if smoke:
            n = min(n, 3)
        first = f.read(WIDTH, dtype="float32", always_2d=True).mean(1)
        f.seek(0)
        if causal and causal.exists():
            if source in {"coraal", "sbc"} and causal.with_suffix(".sha256").read_text() != digest(path):
                raise ValueError(f"Stale acoustic cache for {path}")
            acoustic_frames = np.load(causal, mmap_mode="r")[: n * WINDOW * STEPS]
        else:
            acoustic_frames = acoustic(path, n * WIDTH)[: n * WINDOW * STEPS]
        anchor = extract_causal_frames(first)[0]
        err = float(np.mean(np.abs(acoustic_frames[: len(anchor)] - anchor)))
        if not np.isfinite(err) or err > 0.0005:
            raise ValueError(f"Acoustic input differs for {path}: {err}")
        frames = quantize(acoustic_frames).reshape(n, WINDOW, STEPS, -1)
        prior = np.load(cached_wavlm, mmap_mode="r") if cached_wavlm and cached_wavlm.exists() else None
        teacher, basis = models["teacher"], models["basis"]
        contextual, targets, words = [], [], []
        for i in range(0, n, batch):
            count = min(batch, n - i)
            wave = f.read(count * WIDTH, dtype="float32", always_2d=True).mean(1)
            mid, pooled = affect_targets(teacher, wave, basis)
            contextual.append(quantize(mid))
            targets.append(pooled.astype(np.float16))
            if prior is not None:
                speech = prior[i * WINDOW : (i + count) * WINDOW].astype(np.float32)
            else:
                if "wavlm" not in models:
                    models["wavlm"] = speech_encoder(str(basis.device))
                speech = speech_features(models["wavlm"], wave, batch=batch)
            mapped = torch.from_numpy(speech).to(basis.device) @ basis
            words.append(quantize(mapped.cpu().numpy().reshape(count, WINDOW, -1)))
    if not np.isfinite(np.concatenate(targets)).all():
        raise ValueError(f"Invalid emotion target for {path}")
    amount = n * WINDOW * 0.08
    temp = target.with_suffix(".tmp.npz")
    np.savez(temp, x=frames, mid=np.concatenate(contextual), speech=np.concatenate(words),
             final=np.concatenate(targets), source=source, seconds=amount, version=record_version(source),
             audio_sha=digest(path), e2v_sha=WEIGHTS, wavlm_revision=REVISION, frame_error=err)
    temp.replace(target)
    print(path.stem, n, round(amount / (time.perf_counter() - start), 1), "x realtime", flush=True)


def build(args):
    folder = args.out / "records"
    folder.mkdir(exist_ok=True, parents=True)
    models = {}
    available = [s for s in training_sources(args.naturalvoices, args.expanded) if s[0].is_file()]
    count = 0
    for path, source, causal, wavlm in available:
        if args.sources and source not in args.sources:
            continue
        target = folder / f"{path.stem}.npz"
        if target.exists():
            with np.load(target) as f:
                if f["audio_sha"] != digest(path):
                    raise ValueError(f"Stale cache at {target}")
                if f["version"] == record_version(source):
                    continue
                if source != "sbc" or f["version"] != VERSION:
                    raise ValueError(f"Wrong feature version at {target}")
        if not models:
            models.update(teacher=load_teacher(args.device), basis=projection(args.device))
        generate_record(path, source, causal, wavlm, target, models, args.batch, args.smoke)
        count += 1
        if args.limit and count >= args.limit:
            break


def pack(root, limit=48_000_000, include=None, destination=None, complete=False, naturalvoices=None, expanded=False):
    output = destination or root / "shards"
    entries = [(p, key, root / "records" / f"{p.stem}.npz")
               for p, key, _, _ in training_sources(naturalvoices, expanded) if not include or key in include]
    if include and set(include) != {key for _, key, _ in entries}:
        raise ValueError("Missing requested source")
    if complete and any(not cache.exists() for _, _, cache in entries):
        missing = [p.stem for p, _, cache in entries if not cache.exists()]
        raise ValueError(f"Incomplete conversation set: {missing}")
    output.mkdir(parents=True, exist_ok=True)
    report = {"version": VERSION, "teacher": WEIGHTS, "wavlm": REVISION, "seconds": {}, "records": {}, "shards": []}
    buffers = []
    size = 0

    def flush():
        fields = {k: np.concatenate([b[k] for b in buffers]) for k in buffers[0]}
        path = output / f"ssl_{len(report['shards']):03d}.npz"
        np.savez_compressed(path, **fields)
        report["shards"].append({"path": path.name, "sha256": digest(path), "examples": len(fields["x"])})
        buffers.clear()

    audio_seen = set()
    for path, source, target in entries:
        if not target.exists():
            continue
        with np.load(target) as f:
            sha = str(f["audio_sha"])
            if (sha in audio_seen or path.stem in report["records"] or str(f["version"]) != record_version(source)
                    or str(f["source"]) != source or str(f["e2v_sha"]) != WEIGHTS or str(f["wavlm_revision"]) != REVISION):
                raise ValueError(f"Invalid or duplicate record {target}")
            audio_seen.add(sha)
            data = {k: f[k] for k in ("x", "mid", "speech", "final")}
            seconds = float(f["seconds"])
        n = len(data["x"])
        if (not n or data["x"].shape[1:] != (WINDOW, STEPS, 42) or data["mid"].shape != (n, WINDOW, 96)
                or data["speech"].shape != (n, WINDOW, 96) or data["final"].shape != (n, 768)
                or abs(n * WINDOW * 0.08 - seconds) > 1e-6 or not np.isfinite(seconds)):
            raise ValueError(f"Teacher targets are misaligned in {target}")
        if complete and (n != sf.info(path).frames // WIDTH or sha != digest(path)):
            raise ValueError(f"Recording changed or partial teacher cache at {target}")
        nbytes = sum(x.nbytes for x in data.values())
        if size + nbytes > limit and buffers:
            flush()
            size = 0
        buffers.append(data)
        size += nbytes
        report["records"][path.stem] = {"source": source, "version": record_version(source), "seconds": seconds, "sha256": sha}
        report["seconds"][source] = report["seconds"].get(source, 0.0) + seconds
    if buffers:
        flush()
    if not report["shards"]:
        raise ValueError("No teacher cache available")
    (output / "ssl.json").write_text(json.dumps(report, indent=2))
    print(report["seconds"], len(report["shards"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["build", "pack", "acoustics"])
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    p.add_argument("--out", type=Path, default=CACHE)
    p.add_argument("--sources", nargs="+")
    p.add_argument("--destination", type=Path)
    p.add_argument("--naturalvoices", type=Path)
    p.add_argument("--expanded", action="store_true")
    p.add_argument("--complete", action="store_true")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.smoke:
        args.out = args.out / "smoke"
        args.limit = args.limit or 1
    if args.command == "acoustics":
        prepare_acoustics(args)
    elif args.command == "build":
        build(args)
    else:
        pack(args.out, include=args.sources, destination=args.destination, complete=args.complete,
             naturalvoices=args.naturalvoices, expanded=args.expanded)
