import argparse
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import torch
from e2v_features import ROOT, V5, WEIGHTS, digest, extract, load_features, load_teacher
from eval_es_corpus import leave_source_out, sample
from scipy.stats import spearmanr
from train_causal_v4 import _load_audio_16k
from v6_probe import stats

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.causal_prosody import AFFECT_LABELS, AFFECT_VA_ANCHORS, extract_causal_frames, load_causal_student

DIRECTORY = Path("out/encoder_v6/spanish")
SOURCE = "https://zenodo.org/records/5793223"
ARCHIVE_MD5 = "3fbd44f666a9938e22a9d12325d69ecd"
TEACHER_NAME = "escorpus_pe_5793223"


def table(files):
    previous = {item[0] for second in (False, True) for item in sample(files, second)}
    rows = []
    for name in files:
        if not name.endswith(".wav"):
            continue
        code = re.fullmatch(r"Corpus_Globalv1/Audio(\d+)/Audio\1_\d+-(\d+)-(\d+)-(\d+)\.wav", name)
        if not code:
            raise ValueError(name)
        source, v, a, _ = map(int, code.groups())
        if not (1 <= source <= 14 and 1 <= v <= 5 and 1 <= a <= 5):
            raise ValueError(name)
        rows.append((name, source, v, a, name in previous))
    if sum(r[-1] for r in rows) != 448 or len({r[0] for r in rows}) != len(rows):
        raise ValueError("Prior sample or archive IDs changed")
    return rows


def local_cache(archive, names, out):
    path = out / "acoustic_inputs.npz"
    if path.exists():
        with np.load(path) as record:
            if not np.array_equal(record["names"], names) or str(record["source"]) != ARCHIVE_MD5:
                raise ValueError("Mismatched external corpus cache")
            return record["x"], record["sizes"], record["hashes"]
    hashes, features, sizes = [], [], []
    for name in names:
        audio = _load_audio_16k(io.BytesIO(archive.read(name)))
        hashes.append(hashlib.sha256(audio).hexdigest())
        size = len(audio) // 1280
        if not size:
            raise ValueError(f"Insufficient audio in {name}")
        frames = extract_causal_frames(audio[:size * 1280])[0]
        features.append(frames)
        sizes.append(size)
    x, lengths, hashes = np.concatenate(features), np.array(sizes), np.array(hashes)
    if len(set(hashes)) != len(hashes) or not np.isfinite(x).all():
        raise ValueError("Duplicate or invalid speech")
    np.savez(path, x=x, sizes=lengths, names=names, source=ARCHIVE_MD5, hashes=hashes)
    return x, lengths, hashes


def transfer_attributes(head, pooled):
    normalized = torch.nn.functional.linear(pooled, head["weight"][8:], head["bias"][8:])
    values = normalized * head["scale"] + head["center"]
    return values[:, [2, 0]]


@torch.inference_mode()
def encode(path, x, lengths, out):
    base = path == V5
    cache = out / f"vectors_{digest(path)}.npz"
    if cache.exists():
        with np.load(cache) as data:
            if str(data["archive"]) != ARCHIVE_MD5:
                raise ValueError("Mismatched source fingerprint")
            return data["values"], data["states"], data.get("attributes")
    head = None
    if base:
        model, _, _ = load_causal_student(V5)
    else:
        runtime = AffectRuntime.load(path)
        model = runtime.model
        head = torch.load(path, map_location="cpu", weights_only=True).get("podcast")
    ordered = np.argsort(lengths)
    anchors = torch.tensor([AFFECT_VA_ANCHORS[name] for name in AFFECT_LABELS])
    offsets = np.cumsum(np.r_[0, lengths * 4])
    direct = np.empty((len(ordered), 2))
    extra = {} if head is None else {"attributes": np.empty_like(direct)}
    pooled = None
    for start in range(0, len(ordered), 24):
        indices = ordered[start:start + 24]
        frames = [torch.from_numpy(x[offsets[i]:offsets[i + 1]]) for i in indices]
        block = torch.nn.utils.rnn.pad_sequence(frames, batch_first=True)
        active = torch.arange(block.size(1) // 4)[None] < torch.from_numpy(lengths[indices])[:, None]
        if base:
            h = model.encode_ticks(block)
            direct[indices] = model.affect_head.forward_spans(h, active)[1].numpy()
        else:
            h = model.encode(block)[0]
            p = model.pool(h, active)
            logits = torch.lerp(model.head(p), model.listener(p), runtime.listener_weight)
            probs = torch.softmax(logits / runtime.temperature + runtime.bias, dim=-1)
            direct[indices] = (probs @ anchors).numpy()
            if head:
                extra["attributes"][indices] = transfer_attributes(head, p).numpy()
        representation = stats(h, active)
        if pooled is None:
            pooled = np.empty((len(ordered), representation.size(1)), dtype=np.float32)
        pooled[indices] = representation.numpy()
    if not all(np.isfinite(z).all() for z in (pooled, direct, *extra.values())):
        raise ValueError("Nonfinite predictions")
    temp = cache.with_suffix(".part.npz")
    np.savez(temp, archive=ARCHIVE_MD5, values=direct, states=pooled, **extra)
    temp.replace(cache)
    return direct, pooled, extra.get("attributes")


def measurement(target, estimates, groups, reference):
    rows = {}
    for source in np.unique(groups):
        keep = groups == source
        if np.unique(target[keep]).size < 2:
            continue
        row = {}
        for name, raw in estimates.items():
            val = raw[keep]
            row[name] = float(spearmanr(target[keep], val).statistic) if np.ptp(val) else 0.0
        rows[int(source)] = row
    if not rows:
        raise ValueError("No variable human targets")
    draw = np.random.default_rng(20261226).integers(len(rows), size=(10000, len(rows)))
    base = np.array([r[reference] for r in rows.values()])
    output = {}
    for name, values in estimates.items():
        scores = np.array([r[name] for r in rows.values()])
        delta = scores - base
        output[name] = dict(
            overall_rho=float(spearmanr(target, values).statistic) if np.ptp(values) else 0.0,
            source_macro_rho=float(scores.mean()), delta=float(delta.mean()),
            delta_ci95=np.quantile(delta[draw].mean(1), [0.025, 0.975]).tolist(),
            positive_delta_sources=int((delta > 0).sum()),
        )
    return dict(reference=reference, sources=len(rows), models=output, within_source=rows)


def evaluate(target, direct, representations, groups):
    probes = {key: leave_source_out(x, target, groups) for key, x in representations.items()}
    metrics = {}
    for family, scores in (("zero_shot", direct), ("leave_source_out_ridge", probes)):
        metrics[family] = {
            name: measurement(target[:, i], {k: v[:, i] for k, v in scores.items()}, groups, "v5")
            for i, name in enumerate(("valence", "arousal"))
        }
    return metrics


def run(args):
    path = args.folder / "Corpus_Globalv1.zip"
    with path.open("rb") as source:
        if hashlib.file_digest(source, "md5").hexdigest() != ARCHIVE_MD5:
            raise ValueError("Archive mismatch")
    with zipfile.ZipFile(path) as archive:
        rows = table(archive.namelist())
        ids, groups, v, a, prior = map(np.array, zip(*rows, strict=True))
        if args.teacher:
            def read(name):
                return _load_audio_16k(io.BytesIO(archive.read(name)))

            extract(load_teacher(args.device), ids.tolist(), read, TEACHER_NAME)
            return
        x, sizes, hashes = local_cache(archive, ids, args.folder)
    print(len(rows), int(prior.sum()), len(set(groups)), "sources", flush=True)
    target = np.column_stack((v, a)).astype(np.float64)
    models = [V5, *args.models]
    names = ["v5", *(p.parent.name if p.stem == "pretrained" else p.stem for p in args.models)]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate model name")
    report = {"source": SOURCE, "archive_md5": ARCHIVE_MD5, "n_wav": len(rows),
              "fingerprints": {k: digest(p) for k, p in zip(names, models, strict=True)}, "draws": 10000}
    direct = {}
    vectors = {"duration": np.log(sizes[:, None])}
    for name, model in zip(names, models, strict=True):
        values, vectors[name], attributes = encode(model, x, sizes, args.folder)
        if model == V5 or model.stem != "pretrained":
            direct[name] = values
        if attributes is not None:
            direct[f"{name}_podcast"] = attributes
        print(name, vectors[name].shape, flush=True)
    if not args.skip_teacher:
        with np.load(ROOT / f"{TEACHER_NAME}.npz") as f:
            if not np.array_equal(hashes, f["hashes"]):
                raise ValueError("Teacher saw different waveforms")
        vectors["emotion2vec"] = load_features(TEACHER_NAME, ids.tolist())
        report["fingerprints"]["emotion2vec"] = WEIGHTS
    for split, mask in (("new_clips", ~prior), ("previous_448", prior)):
        result = evaluate(target[mask], {k: v[mask] for k, v in direct.items()},
                          {k: v[mask] for k, v in vectors.items()}, groups[mask])
        report[split] = dict(n=int(mask.sum()), **result)
        for family, metrics in result.items():
            print(split, family, {axis: {k: round(v["source_macro_rho"], 3) for k, v in r["models"].items()}
                                  for axis, r in metrics.items()}, flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path, nargs="*")
    parser.add_argument("--folder", type=Path, default=DIRECTORY)
    parser.add_argument("--out", type=Path, default=DIRECTORY / "transfer.json")
    parser.add_argument("--teacher", action="store_true")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    parser.add_argument("--skip-teacher", action="store_true")
    torch.set_num_threads(1)
    run(parser.parse_args())
