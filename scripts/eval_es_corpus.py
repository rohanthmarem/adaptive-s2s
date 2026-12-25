import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from adaptive_s2s.causal_prosody import CausalAcousticState, extract_causal_frames

from train_causal_v4 import CausalProsodyAnalyzer, _load_audio_16k, load_causal_student


def sample(files, replication=False):
    for source in range(1, 15):
        prefix = f"Corpus_Globalv1/Audio{source}/"
        group = [
            name for name in files if name.startswith(prefix) and name.endswith(".wav")
        ]
        if len(group) < 64:
            raise ValueError(f"Incomplete source {source}")
        offsets = (1, 5) if replication else (2, 6)
        for offset in offsets:
            start = offset * len(group) // 8
            for name in group[start : start + 8]:
                valence, arousal, _ = map(int, Path(name).stem.split("-")[-3:])
                if not all(1 <= x <= 5 for x in (valence, arousal)):
                    raise ValueError(name)
                yield name, source, valence, arousal


def evaluate(archive, checkpoints, replication):
    analyzers = {}
    for path in checkpoints:
        student, q, _ = load_causal_student(path)
        analyzers[str(path)] = CausalProsodyAnalyzer(student.eval(), q, max_spans=1)
    pooled = {label: [] for label in analyzers}
    rows = []
    for name, source, valence, arousal in sample(archive.namelist(), replication):
        audio = _load_audio_16k(io.BytesIO(archive.read(name)))
        row = dict(id=name, source=source, valence=valence, arousal=arousal)
        frames, _, _ = extract_causal_frames(audio, CausalAcousticState())
        for label, analyzer in analyzers.items():
            h = analyzer.student.predict_events(frames)["hidden"]
            pooled[label].append(np.concatenate([h.mean(0), h.std(0)]))
            analyzer.reset()
            turn = analyzer.analyze(audio, "speech")
            if not turn.spans or not turn.spans[0].affect_probs:
                raise ValueError(f"Missing prediction for {name}")
            span = turn.spans[0]
            row[label] = dict(
                valence=span.valence, arousal=span.arousal, evidence=span.evidence
            )
        rows.append(row)
    y = np.array([[r["valence"], r["arousal"]] for r in rows])
    sources = np.array([r["source"] for r in rows])
    with threadpool_limits(limits=1):
        for label, features in pooled.items():
            predictions = leave_source_out(np.array(features), y, sources)
            for row, values in zip(rows, predictions, strict=True):
                row[label + ":probe"] = dict(
                    valence=float(values[0]), arousal=float(values[1])
                )
    return rows


def leave_source_out(features, targets, groups):
    predictions = np.empty_like(targets, dtype=float)
    for group in np.unique(groups):
        test = groups == group
        model = make_pipeline(StandardScaler(), Ridge(alpha=features.shape[1]))
        model.fit(features[~test], targets[~test])
        predictions[test] = model.predict(features[test])
    return predictions


def correlations(rows, paths, dimension, center=False):
    scores = np.array(
        [[r[dimension]] + [r[str(p)][dimension] for p in paths] for r in rows]
    )
    groups = np.array([r["source"] for r in rows])
    sources = np.unique(groups)
    blocks = np.stack([scores[groups == s] for s in sources])
    if center:
        blocks -= blocks.mean(axis=1, keepdims=True)
    draws = np.random.default_rng(42).integers(
        0, len(sources), size=(2000, len(sources))
    )

    def rho(x):
        return spearmanr(x, axis=0).statistic[0, 1:]

    values = rho(blocks.reshape(-1, scores.shape[1]))
    boot = np.stack([rho(blocks[i].reshape(-1, scores.shape[1])) for i in draws])
    return {
        str(path): dict(
            rho=values[i],
            delta=values[i] - values[0],
            delta_ci=np.quantile(boot[:, i] - boot[:, 0], [0.025, 0.975]).tolist(),
        )
        for i, path in enumerate(paths)
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate source-balanced clips from ESCorpus-PE, Zenodo 5793223"
    )
    parser.add_argument("archive", type=Path)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--replication", action="store_true")
    subset.add_argument("--both", action="store_true")
    args = parser.parse_args()
    if len(set(args.models)) < 2:
        parser.error("Supply a baseline and at least one candidate")
    torch.set_num_threads(1)
    with zipfile.ZipFile(args.archive) as z:
        rows = evaluate(z, args.models, args.replication)
        if args.both:
            rows.extend(evaluate(z, args.models, True))
            if len({row["id"] for row in rows}) != len(rows):
                raise ValueError("Overlapping source samples")
    metrics = {k: correlations(rows, args.models, k) for k in ("valence", "arousal")}
    metrics["centered"] = {
        k: correlations(rows, args.models, k, center=True) for k in ("valence", "arousal")
    }
    probes = [str(p) + ":probe" for p in args.models]
    metrics["leave_source_out"] = {
        k: correlations(rows, probes, k) for k in ("valence", "arousal")
    }
    print(json.dumps(metrics, indent=2))
    args.out.write_text(
        json.dumps(dict(metrics=metrics, rows=rows), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
