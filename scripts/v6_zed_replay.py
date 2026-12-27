import argparse
import json
import re
import subprocess
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts import v6_transition_features as ft
from scripts import v6_transition_study as study
from scripts import v6_zed as zed
from scripts.v6_cache import digest

ARCHIVE = zed.WORK / "ZED.zip"
PANEL = zed.WORK / "audio.npz"
ROOT = zed.WORK / "blind"
AUDIT = zed.DESIGN.with_name("zed_result.json")
LABEL = "same_arch_v5_retrained"
BENCHMARK = "v5_causal_prefix"
REFERENCE = "2d2c6b235719eb12bc45b7148a42f40194cba8d34ab259b6ea4074f1966d8cf9"


def seal():
    frozen = json.loads(study.LOCK.read_bytes())
    stored = subprocess.check_output(
        ["git", "show", "HEAD:" + study.LOCK.as_posix()], stdin=subprocess.DEVNULL
    )
    if frozen != study.verify() or stored != study.LOCK.read_bytes():
        raise ValueError(
            "The development choice must be fixed before external inference"
        )
    if digest(ARCHIVE) != zed.SPEC["sha256"]:
        raise ValueError("Archive differs from the registered release")
    return frozen


def pcm(blob):
    import soundfile as sf

    x, rate = sf.read(BytesIO(blob), dtype="float32")
    if rate != 16000 or x.ndim != 1 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("Expected mono 16 kHz input")
    return x


def boundaries(samples):
    return np.r_[0, np.cumsum((np.asarray(samples) + 1279) // 1280)]


def pack():
    import torch

    from adaptive_s2s.causal_prosody import extract_causal_frames

    torch.set_num_threads(1)
    if PANEL.exists():
        raise FileExistsError(PANEL)
    with ZipFile(ARCHIVE) as z:
        names = sorted(
            p for p in z.namelist() if re.fullmatch(r"ZED/spk[0-9]+_[0-9]+\.wav", p)
        )
        ids = [Path(name).stem for name in names]
        if len(set(ids)) != zed.SPEC["test"]["utterances"] or len(ids) != len(set(ids)):
            raise ValueError("Audio archive inventory changed")
        features = []
        samples = []
        for name in names:
            x = pcm(z.read(name))
            samples.append(len(x))
            features.append(extract_causal_frames(np.pad(x, (0, -len(x) % 1280)))[0])
    frame = np.concatenate(features)
    ft.validate(frame, np.diff(boundaries(samples)))
    temp = PANEL.with_suffix(".partial.npz")
    np.savez(temp, x=frame, ids=ids, samples=samples, seal=digest(study.LOCK))
    temp.replace(PANEL)
    print(len(ids), len(frame) // 4, digest(PANEL))


def inputs():
    with np.load(PANEL, allow_pickle=False) as f:
        samples = f["samples"].tolist()
        ids = f["ids"].tolist()
        frames = f["x"]
        if (
            str(f["seal"]) != digest(study.LOCK)
            or len(ids) != len(samples)
            or len(set(ids)) != zed.SPEC["test"]["utterances"]
        ):
            raise ValueError("Mismatched external features")
    n = np.diff(boundaries(samples))
    ft.validate(frames, n)
    return frames, ids, samples, n


def predict(arm, frozen):
    import torch

    from scripts import v6_transition_head as heads

    torch.set_num_threads(1)
    path = ROOT / f"{arm}.npz"
    if path.exists():
        raise FileExistsError(path)
    x, _, _, n = inputs()
    runtime, q = ft.load_encoder(arm, ft.data.recipe())
    h = ft.project_panel(arm, runtime, x, n)
    blocks = np.split(h, np.cumsum(n)[:-1])
    scores = {}
    if arm in ("v5", zed.SPEC["source_encoder"]):
        for suffix, width in [("causal_prefix", None), ("local", ft.LOCAL)]:
            scores[f"{arm}_{suffix}"] = np.concatenate(
                [ft.reference_scores(arm, runtime, block, width, q) for block in blocks]
            )
    model = study.load(arm, frozen)
    label = {"v5": LABEL, "elapsed": "duration_only", "raw": "raw_retrained"}.get(
        arm, arm
    )
    rounded = [torch.from_numpy(block.astype(np.float16)) for block in blocks]
    scores[label] = np.concatenate(heads.probabilities(model, rounded))
    for p in scores.values():
        if (
            p.shape != (n.sum(), 4)
            or not np.isfinite(p).all()
            or not np.allclose(p.sum(1), 1.0, atol=1e-6)
        ):
            raise ValueError("Invalid posterior source")
    ROOT.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".partial.npz")
    np.savez(temp, source=digest(PANEL), code=digest(Path(__file__)), **scores)
    temp.replace(path)
    print(arm, int(n.sum()), digest(path), flush=True)


def predictions(frozen):
    _, ids, samples, n = inputs()
    answers = {}
    manifest = {}
    for arm in ft.ARMS:
        path = ROOT / f"{arm}.npz"
        manifest[arm] = digest(path)
        with np.load(path, allow_pickle=False) as f:
            if str(f["source"]) != digest(PANEL) or str(f["code"]) != digest(
                Path(__file__)
            ):
                raise ValueError("Mismatched blind outputs")
            for name in set(f.files) - {"source", "code"}:
                if name in answers or f[name].shape != (n.sum(), 4):
                    raise ValueError("Invalid predictions")
                answers[name] = np.split(f[name], np.cumsum(n)[:-1])
    answers["always_neutral"] = study.constant(n, 0)
    answers["label_blind_global_one_class"] = study.constant(
        n, frozen["training_label"]
    )
    answers["circular_half_roll"] = study.rotate(answers[frozen["selected"]])
    if set(answers) != set(zed.SPEC["required"]) | set(ft.data.recipe()["selection"]):
        raise ValueError("All primary and control predictors are mandatory")
    study.save_json(ROOT / "completed.json", manifest)
    return ids, samples, answers, manifest


def references(ids, samples, annotations):
    if len(ids) != len(annotations) or set(ids) != set(annotations):
        raise ValueError("Audio and reference IDs disagree")
    labels = []
    rows = []
    speakers = []
    for key, size in zip(ids, samples, strict=True):
        metadata = annotations[key]
        duration = metadata["duration"]
        if abs(size / 16000 - duration) > 0.002:
            raise ValueError("Inconsistent reference duration")
        (event,) = metadata["emotion"]
        labels.append(
            zed.reference(duration, event["emo"], event["start"], event["end"])
        )
        rows.append((key, duration, [event]))
        speakers.append(key.split("_")[0])
    return rows, labels, speakers


def official():
    import importlib.util

    path = zed.WORK / "EDER.py"
    if digest(path) != REFERENCE:
        raise ValueError("Unrecognized public metric")
    spec = importlib.util.spec_from_file_location("zed_reference", path)
    metric = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metric)
    return metric.EDER


def estimate(rows, ref, speakers, scores, chosen, metric=None):
    observations = {}
    parity = {}
    n_adjusted = {}
    for name, probabilities in scores.items():
        result = []
        error = 0.0
        aligned = 0
        for (key, duration, labels), truth, p in zip(
            rows, ref, probabilities, strict=True
        ):
            if len(truth) != len(p):
                if abs(len(p) - len(truth)) != 1:
                    raise ValueError("Duration outside rounding tolerance")
                aligned += 1
                p = np.concatenate((p, p[-1:]))[: len(truth)]
            r = zed.observation(truth, p)
            if metric:
                seq = [zed.LABELS[k][0] for k in p.argmax(1)]
                expected = metric(seq, key, duration, labels, zed.HOP, zed.HOP)
                error = max(error, abs(expected - r["EDER"]))
            result.append(r)
        observations[name] = result
        n_adjusted[name] = aligned
        parity[name] = error if metric else None

    def delta(left, right):
        return zed.paired(
            [r["EDER"] for r in observations[left]],
            [r["EDER"] for r in observations[right]],
            speakers,
        )

    return {
        "arms": {k: zed.aggregate(v) for k, v in observations.items()},
        "primary": delta(chosen, BENCHMARK),
        "selected_minus": {
            arm: delta(chosen, arm) for arm in observations if arm != chosen
        },
        "official_max_abs_error": parity,
        "rounded_endpoints": n_adjusted,
    }


def score(frozen):
    ids, samples, scores, manifest = predictions(frozen)
    with ZipFile(ARCHIVE) as archive:
        rows, refs, speakers = references(
            ids, samples, json.loads(archive.read("ZED/ZED.json"))
        )
    results = estimate(rows, refs, speakers, scores, frozen["selected"], official())
    results.update(
        predictions=manifest,
        selected=frozen["selected"],
        panel=digest(PANEL),
        seal=digest(study.LOCK),
        source=digest(Path(__file__)),
        official_source=REFERENCE,
        protocol=digest(zed.DESIGN),
        utterances=len(ids),
        unique_ids=len(set(speakers)),
    )
    study.save_json(AUDIT, results)
    for arm, r in results["arms"].items():
        print(arm, r["EDER"], r["late"], flush=True)
    print("delta", results["primary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["pack", "predict", "score"])
    parser.add_argument("--arm", choices=ft.ARMS)
    args = parser.parse_args()
    lock = seal()
    if args.action == "pack":
        pack()
    elif args.action == "predict":
        if args.arm is None:
            parser.error("Specify the arm")
        predict(args.arm, lock)
    else:
        score(lock)
