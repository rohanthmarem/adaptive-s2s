import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from v6_focus_features import describe
from v6_focus_probe import MODELS, fit, prepare
from v6_focus_source import WORK as READINGS
from v6_ivie import BASE, LOCK, WORK, digest, points, training_ids, verify

PROTOCOL = BASE / "experiments/encoder_v6/ivie_protocol.json"
CFG = json.loads(PROTOCOL.read_text())
LAG = CFG["lag"]


def grid(marks, ticks, radius):
    bins = {k: np.floor(np.asarray(v) * 1000 / CFG["tick_ms"] + 1e-7).astype(int) for k, v in marks.items()}
    values = np.concatenate(list(bins.values()))
    if not len(values) or values.min() < 0 or values.max() > ticks:
        raise ValueError("Point outside the recorded signal")
    idx = np.arange(max(CFG["warmup"], values.min()), min(ticks - LAG, values.max() + 1))
    if not len(idx):
        raise ValueError("No annotated frames in this recording")
    labels, lost = {}, {}
    for k, event in bins.items():
        visible = event[(event >= idx[0]) & (event <= idx[-1])]
        labels[k] = np.any(np.abs(idx[:, None] - visible) <= radius, 1)
        lost[k] = len(event) - len(visible)
    return idx, labels, lost


def word_labels(times, marks):
    starts, ends = np.array(times).reshape(-1, 2).T
    marked = np.array(marks["P"]) * 50
    hits = (starts[:, None] <= marked) & (marked < ends[:, None])
    all_times = np.concatenate(list(marks.values())) * 50
    active = (ends > min(all_times)) & (starts <= max(all_times))
    return hits.any(1).astype(int), int(hits.any(0).sum()), active


def token_grid(tokens):
    rows = np.zeros((len(tokens), 1024), np.uint8)
    for i, token in enumerate(tokens):
        for j, key in enumerate(("speech_id", "delivery_id", "tone_id", "event_id")):
            if j == 3 and key not in token:
                continue
            value = token[key]
            if not 0 <= value < 256:
                raise ValueError("Invalid note code")
            rows[i, 256 * j + value] = 1
    return rows


def summary(records, reference):
    rows = sorted(k for k, group in records.items() if group[reference] is not None)
    tags = sorted(next(iter(records.values())))
    if not rows or any({k for k, group in records.items() if group[name] is not None} != set(rows) for name in tags):
        raise ValueError("Comparison requires identical scorable conversations")
    ids = np.array([r[0] for r in rows])
    groups = np.unique(ids)
    rng = np.random.default_rng(CFG["bootstrap"]["seed"])
    indices = rng.integers(len(groups), size=(CFG["bootstrap"]["draws"], len(groups)))
    size = np.array([(ids == k).sum() for k in groups])
    models = {}
    base = np.array([records[r][reference] for r in rows])
    for name in tags:
        values = np.array([records[r][name] for r in rows])
        effects = values - base
        total = np.array([effects[ids == k].sum() for k in groups])
        draws = total[indices].sum(1) / size[indices].sum(1)
        models[name] = {"macro": float(values.mean()), "delta": float(effects.mean()), "wins": int((effects > 0).sum()),
                            "delta_ci95": np.quantile(draws, [.025, .975]).tolist()}
    return {"n": len(rows), "groups": len(groups), "models": models, "per_recording": records}


def ap(y, scores):
    if len(y) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Incomplete event scores")
    return float(average_precision_score(y, scores)) if len(np.unique(y)) == 2 else None


def measures(target, predictions):
    out = {k: ap(target, v) for k, v in predictions.items()}
    out["prevalence"] = ap(target, np.zeros(len(target)))
    return out


def audio(work, key):
    import soundfile as sf

    pcm, rate = sf.read(work / f"audio/{key}.wav", dtype="float32")
    if pcm.ndim != 1 or rate != 16000 or not np.isfinite(pcm).all():
        raise ValueError("Expected mono 16 kHz speech")
    return pcm


def encode(audio, models):
    import torch

    from adaptive_s2s.causal_prosody import extract_causal_frames
    from adaptive_s2s.delivery_model import SAMPLES

    ticks = len(audio) // SAMPLES
    history = defaultdict(list)
    stride, overlap = CFG["stride"], CFG["overlap"]
    for start in range(0, ticks, stride):
        drop = overlap if start else 0
        if ticks - start <= drop:
            break
        stop = min(ticks, start + stride + overlap)
        frames = extract_causal_frames(audio[start * SAMPLES:stop * SAMPLES])[0]
        x = torch.from_numpy(frames)[None]
        history["raw"].append(x[0].reshape(-1, 168)[drop:])
        for name, model in models.items():
            h = model.encode_ticks(x) if name == "v5" else model.model.encode(x)[0]
            history[name].append(h[0, drop:])
    states = {k: torch.cat(v) for k, v in history.items()}
    if any(len(v) != ticks for v in states.values()):
        raise ValueError("Incomplete roll")
    tokens = models["alpha157"].units.timeline(states["alpha157"], [])["tokens"]
    codes = token_grid(tokens)
    if len(codes) != ticks - LAG:
        raise ValueError("Invalid delay")
    return {k: v.numpy() for k, v in states.items()}, codes


def featurize(work, keys, paths):
    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.causal_prosody import DEFAULT_CAUSAL_MODEL, load_causal_student

    models = {"v5": load_causal_student(DEFAULT_CAUSAL_MODEL)[0].eval()}
    models.update({k: AffectRuntime.load(path) for k, path in paths.items()})
    if models["alpha157"].units.lag != LAG:
        raise ValueError("Deployment has a different readout delay")
    data = {}
    with torch.inference_mode():
        for k in keys:
            states, codes = encode(audio(work, k), models)
            marks = points((work / f"labels/{k}.pms").read_bytes())
            data[k] = states, codes, marks
    return data


def frames(data, radius):
    features, targets, missing = {}, {}, {}
    for key, (states, codes, marks) in data.items():
        idx, targets[key], missing[key] = grid(marks, len(states["v5"]), radius)
        features[key] = {k: h[idx + LAG] for k, h in states.items()}
        features[key]["raw"] = np.column_stack([states["raw"][idx + i] for i in range(-2, LAG + 1)])
        features[key]["codes"] = codes[idx]
    return features, targets, missing


def event_transfer(data, radius):
    features, targets, missing = frames(data, radius)
    trials = defaultdict(dict)
    for speaker in sorted({k[0] for k in data}):
        tests = sorted(k for k in data if k[0] == speaker and k[2] == "c")
        train = sorted(training_ids(data, tests[0]))
        if len(train) != 12:
            raise ValueError("Need both training recordings in each of six other dialects")
        for label, task in CFG["events"].items():
            y = np.concatenate([targets[k][label] for k in train])
            pred = {k: {} for k in tests}
            for name in features[tests[0]]:
                x = np.concatenate([features[k][name] for k in train])
                classifier = fit(x, y, np.arange(len(y)))
                for k in tests:
                    pred[k][name] = classifier(features[k][name])
            for k in tests:
                trials[task][k] = measures(targets[k][label], pred[k])
    return {name: summary(scores, "v5") for name, scores in trials.items()}, missing


def recover_words(pcm, session, vocabulary):
    from itertools import groupby

    from v6_focus_align import spans

    characters = {letter: num for num, letter in vocabulary.items()}
    words = []
    for offset in range(0, len(pcm), 160000):
        part = pcm[offset:offset + 160000]
        if len(part) < 400:
            continue
        normalized = (part - part.mean()) / np.sqrt(part.var() + 1e-7)
        scores = session.run(None, {"input_values": normalized[None]})[0][0]
        chars = "".join(vocabulary.get(i, "") for i, _ in groupby(scores.argmax(1)))
        tokens = chars.replace("|", " ").lower().split()
        if tokens:
            _, decoded = spans(scores, characters, tokens)
            words.extend((w, offset // 320 + a, offset // 320 + b) for w, a, b in decoded)
    return words


def read_probe():
    from v6_focus_source import stress

    clips, _, bank, _ = prepare(READINGS, READINGS / "features")
    _, spans, matrices = bank["aligned"]
    words = np.full(len(matrices["shape"]), -1)
    for row in clips:
        if row["split"] == "probe":
            words[spans[row["id"]]] = stress(row["text"])
    classifiers = {}
    for key in CFG["zero_shot"]["control"]:
        x = np.column_stack([matrices[b] for b in MODELS[key]])
        classifiers[key] = fit(x, words, np.flatnonzero(words >= 0))
    return classifiers


def words_transfer(work, data):
    from benchmark_policy_check_asr import WEIGHTS, recognizer

    classifiers = read_probe()
    session, vocab = recognizer()
    records, coverage = {}, {}
    for k, (states, codes, marks) in data.items():
        if k[2] != "c":
            continue
        decoded = recover_words(audio(work, k), session, vocab)
        tokens = [w[0] for w in decoded]
        times = [(a, b) for w, a, b in decoded]
        h = states["alpha157"][LAG:]
        ids = codes.reshape(-1, 4, 256).argmax(2)
        ids[:CFG["warmup"], 3] = -1
        feats = describe(tokens, times, states["raw"].reshape(-1, 42), states["v5"],
                         states["natural157"][LAG:], h, ids)
        forecasts = {}
        for key, probe in classifiers.items():
            matrix = np.column_stack([feats[name] for name in MODELS[key]])
            forecasts[key] = probe(matrix)
        y, aligned, mask = word_labels(times, marks)
        coverage[k] = {"marks": len(marks["P"]), "aligned": aligned, "words": int(mask.sum()), "positives": int(y[mask].sum())}
        records[k] = measures(y[mask], {name: values[mask] for name, values in forecasts.items()})
    return {"metric": summary(records, "v5"), "coverage": coverage, "weights": WEIGHTS}


def run(args):
    import torch

    from adaptive_s2s.causal_prosody import DEFAULT_CAUSAL_MODEL

    torch.set_num_threads(1)
    keys = [k for k in verify(args.work) if k not in CFG["exclusions"]]
    paths = {"natural157": WORK.parent / "natural157/pretrained.pt", "alpha157": WORK.parent / "alpha157"}
    if args.unit232:
        paths["unit232"] = args.unit232
    if args.chosen:
        paths["chosen"] = args.chosen
    weights = {k: digest(p / "ticks.onnx" if p.is_dir() else p) for k, p in paths.items()}
    weights.update(v5=digest(DEFAULT_CAUSAL_MODEL), readout=digest(paths["alpha157"] / "readout.pt"))
    if weights["alpha157"] != json.loads((READINGS / "features/features.json").read_text())["encoder"]:
        raise ValueError("Mismatched focus encoder")
    data = featurize(args.work, keys, paths)
    report = {"source": digest(LOCK), "protocol": digest(PROTOCOL), "encoders": weights, "scores": {}}
    for radius in CFG["secondary"]["radii"]:
        scores, dropped = event_transfer(data, radius)
        report["scores"][radius] = scores
        report["edge_exclusions"] = dropped
        for name, record in scores.items():
            print(radius, name, {k: round(v["macro"], 4) for k, v in record["models"].items()}, flush=True)
    report["zero_shot"] = words_transfer(args.work, data)
    print("words", {k: round(v["macro"], 4) for k, v in report["zero_shot"]["metric"]["models"].items()})
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chosen", type=Path)
    parser.add_argument("--unit232", type=Path)
    run(parser.parse_args())
