import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from sklearn.metrics import roc_auc_score
from train_v6 import digest
from v6_involvement_data import BASE, PROTOCOL, parameters, recording

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.causal_prosody import DEFAULT_CAUSAL_MODEL, extract_causal_frames, load_causal_student


def samples(records, settings):
    identities = set()
    sources = defaultdict(list)
    for row in records:
        if not row["duration"]:
            continue
        key = (row["meeting"], row["speaker"], row["start"], row["end"])
        if key in identities:
            raise ValueError("Repeated interval")
        identities.add(key)
        sources[row["meeting"]].append(row)
    for name, group in sources.items():
        path = recording(name)
        if digest(path) != settings["audio_sha256"][name]:
            raise ValueError("Updated ICSI recording")
        with sf.SoundFile(path) as source:
            if source.samplerate != 16000 or source.channels != 1:
                raise ValueError("Expected an ICSI interaction mix at 16 kHz")
            for row in group:
                start, end = (round(row[k] * source.samplerate) for k in ("start", "end"))
                if not 0 <= start < end <= len(source):
                    raise ValueError(f"Out of bounds in {name}: {start} to {end}")
                source.seek(start)
                yield row, source.read(end - start, dtype="float32")


def compare(rows, draws, by_meeting=False):
    groups = defaultdict(list)
    for row in rows:
        groups[row["speaker"], row["meeting"] if by_meeting else ""].append(row)
    group_scores = defaultdict(list)
    examples = positives = usable = 0
    keys = sorted(rows[0]["scores"])
    for (person, _), group in sorted(groups.items()):
        target = [x["label"] for x in group]
        if len(set(target)) < 2:
            continue
        examples += len(target)
        positives += sum(target)
        usable += 1
        group_scores[person].append([roc_auc_score(target, [x["scores"][k] for x in group]) for k in keys])
    if not group_scores:
        raise ValueError("No speaker has both labels")
    stats = np.array([np.mean(g, axis=0) for g in group_scores.values()])
    rng = np.random.default_rng(20261226)
    boot = stats[rng.integers(0, len(stats), (draws, len(stats)))].mean(1)
    ref = keys.index("v5")
    models = {}
    for i, key in enumerate(keys):
        delta = stats[:, i] - stats[:, ref]
        result = dict(auc=float(stats[:, i].mean()), delta=float(delta.mean()), better=int((delta > 0).sum()))
        if len(stats) > 1:
            result.update(ci95=np.quantile(boot[:, i], [0.025, 0.975]).tolist(),
                          delta_ci95=np.quantile(boot[:, i] - boot[:, ref], [0.025, 0.975]).tolist())
        models[key] = result
    return dict(candidates=len(rows), scored=examples, positives=positives, groups=usable, speakers=len(stats),
                models=models)


@torch.inference_mode()
def predictions(audio, student, quantiles, encoders):
    frames = extract_causal_frames(audio)[0]
    hidden = student.predict_events(frames)["hidden"]
    base = student.predict_affect_span(hidden, 0, len(hidden), quantiles.affect_temperature,
                                       quantiles.affect_logit_bias or None)
    estimates = dict(v5=base)
    for name, encoder in encoders.items():
        stream = encoder.stream().complete(audio)
        estimates[name] = stream.predict(stream.samples // stream.tick_samples)
    scores = {"energy": float(np.mean(audio ** 2)), "duration": len(audio) / 16000}
    for name, estimate in estimates.items():
        scores[name] = estimate["probs"]["happy"]
        scores[name + "_valence"] = estimate["valence"]
    return scores


def paired_channels(mixed, close, draws):
    def index(rows):
        return {(r["meeting"], r["speaker"], r["start"], r["end"], r["label"]): r for r in rows}

    left, right = index(mixed), index(close)
    if len(left) != len(mixed) or len(right) != len(close) or left.keys() != right.keys():
        raise ValueError("A headset recording is missing, duplicated or misaligned")
    result = {}
    for name in mixed[0]["scores"]:
        pair = [r | {"scores": {"v5": r["scores"][name], "headset": right[k]["scores"][name]}}
                for k, r in left.items()]
        stats = compare(pair, draws)["models"]["headset"]
        result[name] = dict(delta=stats["delta"], better=stats["better"], delta_ci95=stats.get("delta_ci95"))
    return result


def run(args):
    settings = parameters()
    with gzip.open(BASE / "intervals.json.gz", "rt") as f:
        data = json.load(f)
    if data["protocol"] != digest(PROTOCOL):
        raise ValueError("Rebuild the interval index for the current protocol")
    if args.headsets:
        import v6_headsets

        manifest = v6_headsets.TARGET / "manifest.json"
        close = v6_headsets.samples(data["rows"], json.loads(manifest.read_text()))
    if args.audit:
        print(sum(1 for _ in samples(data["rows"], settings)), "verified audio intervals")
        if args.headsets:
            print(sum(1 for _ in close), "verified individual headset intervals")
        return
    student, quantiles, _ = load_causal_student()
    encoders = {}
    versions = {"v5": digest(DEFAULT_CAUSAL_MODEL)}
    for name, path in args.model:
        if not name.isidentifier() or name in versions or name.endswith("_valence") or name in ("energy", "duration"):
            raise ValueError("Use unique model identifiers")
        path = Path(path)
        encoders[name] = AffectRuntime.load(path)
        versions[name] = digest(path) if path.is_file() else {k: digest(path / k) for k in ("ticks.onnx", "readout.pt")}
    rows = []
    for row, audio in samples(data["rows"], settings):
        scores = predictions(audio, student, quantiles, encoders)
        rows.append(row | {"scores": scores, "label": row["tag"] == settings["primary"]["positive"]})
    target = [r for r in rows if r["primary"]]
    draws = settings["draws"]
    report = dict(protocol=data["protocol"], models=versions, primary=compare(target, draws),
                  within_speaker_and_meeting=compare(target, draws, True),
                  exclude_Bmr014=compare([r for r in target if r["meeting"] != "Bmr014"], draws),
                  all_speakers_mixed_audio=compare(rows, draws))
    if args.headsets:
        headset = []
        for row, audio in close:
            scores = predictions(audio, student, quantiles, encoders)
            headset.append(row | {"scores": scores, "label": row["tag"] == settings["primary"]["positive"]})
        report["individual_headsets"] = dict(protocol=digest(v6_headsets.PROTOCOL), manifest=digest(manifest),
                                             all_speakers=compare(headset, draws),
                                             within_speaker_and_meeting=compare(headset, draws, True),
                                             change_from_mix=paired_channels(rows, headset, draws))
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["primary"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", nargs=2, action="append", metavar=("NAME", "CHECKPOINT"), default=[])
    p.add_argument("--audit", action="store_true")
    p.add_argument("--headsets", action="store_true")
    p.add_argument("--out", type=Path, default=BASE / "scores.json")
    torch.set_num_threads(1)
    run(p.parse_args())
