import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from e2v_features import ROOT, digest
from e2v_study import bootstrap, contrast
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from train_causal_v4 import _load_audio_16k
from v6_data import WORK, aligned
from v6_reference import score

from adaptive_s2s.affect_runtime import AffectRuntime


def calibrate(actor, listener, target, corpus):
    actor, listener = actor.astype(float), listener.astype(float)
    if actor.shape != listener.shape or target.shape != actor.shape or len(target) != len(corpus):
        raise ValueError("Misaligned development arrays")
    if not np.allclose(target.sum(1), 1, atol=0.0005) or np.any(target < 0):
        raise ValueError("Targets must sum to one")
    weight = np.empty((len(corpus), 1), float)
    for name in np.unique(corpus):
        weight[corpus == name] = 0.5 / np.sum(corpus == name)
    if set(corpus) != {"cremad", "ravdess"}:
        raise ValueError("Fit calibration on both development corpora")

    def objective(theta):
        bias = theta[2:]
        logits = actor * theta[0] + listener * theta[1] + bias
        diff = weight * (softmax(logits, axis=1) - target)
        ce = -(weight * target * log_softmax(logits, axis=1)).sum()
        loss = ce + 0.001 * np.sum(bias**2)
        gradient = np.r_[(diff * actor).sum(), (diff * listener).sum(), diff.sum(0) + 0.002 * bias]
        return loss, gradient

    result = minimize(objective, np.r_[0.6, 0.4, np.zeros(8)], method="L-BFGS-B", jac=True,
                      bounds=[(0.0, 10.0)] * 2 + [(-4, 4)] * 8)
    a, b, *bias = result.x.tolist()
    if not result.success or a + b < 0.01:
        raise ValueError(str(result.message))
    return {"temperature": 1 / (a + b), "listener_weight": b / (a + b), "bias": bias}


def calibrated(actor, listener, config):
    a = config["listener_weight"]
    return (actor * (1 - a) + a * listener) / config["temperature"] + np.array(config["bias"])


def development_calibration(rows, actor, listener):
    if any(row["split"] != "validation" for row in rows):
        raise ValueError("Calibration requires held-back development speakers")
    votes = np.array([r["soft_target"] for r in rows])
    corpus = np.array([r["corpus"] for r in rows])
    heard = calibrate(actor, listener, votes, corpus)
    acted = np.eye(8)[[r["label_idx"] for r in rows]]
    balanced = calibrate(actor, listener, 0.7 * votes + 0.3 * acted, corpus)
    return heard, balanced


def stem_identity(runtime):
    if runtime.stem is None:
        return None
    h = hashlib.sha256()
    for key, value in runtime.stem.state_dict().items():
        h.update(key.encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def measures(rows, logits):
    labels = np.array([row["label_idx"] for row in rows])
    votes = np.array([row["soft_target"] for row in rows])
    probs = softmax(logits, axis=1)
    predicted = probs.argmax(1)
    report = {}
    for name in ("cremad", "ravdess"):
        which = np.array([row["corpus"] == name for row in rows])
        if not which.any():
            continue
        count = 6 if name == "cremad" else 8
        masked = logits[which, :count].argmax(1)
        part = score(labels[which], masked)
        part.update(n=int(which.sum()), unrestricted=float(np.mean(predicted[which] == labels[which])))
        part["acted_ce"] = float(-log_softmax(logits[which, :count], axis=1)[np.arange(which.sum()), labels[which]].mean())
        if name == "cremad":
            agreed = which & (votes.max(1) > 0.5)
            neutral = agreed & (votes.argmax(1) == 4)
            positive = agreed & ~neutral
            part["listener_majority"] = {
                "n": int(agreed.sum()),
                "accuracy": float(np.mean(predicted[agreed] == votes[agreed].argmax(1))),
                "neutral_n": int(neutral.sum()),
                "neutral_false_positive": float(np.mean(predicted[neutral] != 4)),
                "nonneutral_recall": float(np.mean(predicted[positive] == votes[positive].argmax(1))),
            }
            part["vote_ce"] = float(-(votes[which] * log_softmax(logits[which], axis=1)).sum(1).mean())
            part["expected_vote"] = float(votes[which, predicted[which]].mean())
        report[name] = part
    return report


def input_features(rows, indices, frames, runtime, cache):
    if runtime.stem is None:
        return frames[indices].astype(np.float32)
    vector_path = cache / "conv.npy"
    if vector_path.exists() and all(rows[i]["split"] != "test" for i in indices):
        order = json.loads((cache / "conv.json").read_text())
        dev = [i for i, row in enumerate(rows) if row["split"] != "test"]
        if order["processed"] != len(dev) or order["ids"] != [rows[i]["id"] for i in dev]:
            raise ValueError("Wrong convolution cache order")
        lengths = [rows[i]["n_ticks"] * 4 for i in dev]
        offset = dict(zip(dev, np.cumsum([0] + lengths[:-1]), strict=True))
        features = np.load(vector_path, mmap_mode="r")
    else:
        features = None
    output = np.zeros((len(indices), frames.shape[1], runtime.model.cfg.features), dtype=np.float32)
    output[:, :, :42] = frames[indices]
    for j, i in enumerate(indices):
        count = rows[i]["n_ticks"] * 4
        if features is None:
            wave = _load_audio_16k(Path(rows[i]["path"]))[: count * 320]
            projected, _ = runtime.stem(torch.from_numpy(wave)[None])
            output[j, :count, 42:] = projected[0].numpy()
        else:
            local = torch.from_numpy(features[offset[i]:offset[i] + count].astype(np.float32))
            output[j, :count, 42:] = runtime.stem.projection(local).clamp(-4, 4).numpy()
    return output


@torch.inference_mode()
def infer(model, data, rows, indices=None, *, batch_size=48):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    selected = np.arange(len(data)) if indices is None else np.asarray(indices)
    if selected.shape != (len(rows),) or not len(rows):
        raise ValueError("Expected one feature index per evaluation row")
    sizes = torch.tensor([row["n_ticks"] for row in rows])
    mask = torch.arange(data.shape[1] // 4)[None] < sizes[:, None]
    result = []
    for start in range(0, len(rows), batch_size):
        batch = slice(start, start + batch_size)
        frames = data[selected[batch]] if indices is not None else data[batch]
        result.append(model(torch.from_numpy(frames).float(), mask[batch]))
    return tuple(torch.cat(values).numpy() for values in zip(*result, strict=True))


def compare(rows, logits, reference):
    output = {}
    for corpus, classes in (("cremad", 6), ("ravdess", 8)):
        indices = [i for i, r in enumerate(rows) if r["corpus"] == corpus]
        part = [rows[i] for i in indices]
        recorded = reference[corpus]
        if recorded["ids"] != [r["id"] for r in part]:
            raise ValueError("Benchmark ordering mismatch")
        y = np.array(recorded["labels"])
        votes = np.array([r["soft_target"] for r in part])
        if not np.array_equal(y, [r["label_idx"] for r in part]):
            raise ValueError("Benchmark label mismatch")
        hits = {k: (np.array(v) == y).astype(float) for k, v in recorded["predictions"].items()}
        for name, raw in logits.items():
            hits[name] = (raw[indices, :classes].argmax(1) == y).astype(float)
        subsets = {corpus: np.ones(len(y), bool)}
        if corpus == "cremad":
            subsets["cremad_agreed"] = np.array([r["modal_human_label"] == r["label"] and
                                                   r["human_agree_acted"] >= 0.5 for r in part])
        for name, keep in subsets.items():
            summary, draws = bootstrap([r for i, r in enumerate(part) if keep[i]], {k: v[keep] for k, v in hits.items()})
            for k in logits:
                for control in ("v5_raw", "causal", "emotion2vec"):
                    contrast(summary, draws, k, control)
            output[name] = summary
        if corpus == "cremad":
            keep = votes.max(1) > 0.5
            listener = {k: (s[indices].argmax(1) == votes.argmax(1)).astype(float)[keep] for k, s in logits.items()}
            summary, draws = bootstrap([r for i, r in enumerate(part) if keep[i]], listener)
            for k in logits:
                for control in ("v5_calibrated", "v5_heard", "v5_balanced"):
                    if k != control:
                        contrast(summary, draws, k, control)
            output["cremad_listener_majority"] = summary
    return output


@torch.inference_mode()
def run(args):
    from adaptive_s2s.causal_prosody import load_causal_student

    rows, frames, _ = aligned()
    split = "test" if args.test else "validation"
    indices = [i for i, r in enumerate(rows) if r["split"] == split]
    part = [rows[i] for i in indices]
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    _, q, version = load_causal_student()
    with np.load(ROOT / "causal_affect.npz") as f:
        raw = f["logits"]
        dev = [i for i, r in enumerate(rows) if r["split"] == "validation"]
        controls = development_calibration([rows[i] for i in dev], raw[dev], raw[dev])
        v5 = raw[indices] / q.affect_temperature
        if q.affect_logit_bias:
            v5 = v5 + np.array(q.affect_logit_bias)
    predictions = {"v5_calibrated": v5}
    report = {"split": split, "base_sha": version, "runs": {}, "v5_calibrated": measures(part, v5)}
    for suffix, cfg in zip(("heard", "balanced"), controls, strict=True):
        key = f"v5_{suffix}"
        predictions[key] = calibrated(raw[indices], raw[indices], cfg)
        report[key] = measures(part, predictions[key])
    cached = {}
    for path in args.models:
        ckpt = torch.load(path, weights_only=True, map_location="cpu")
        if ckpt["config"]["features"] > 42 and "stem" not in ckpt:
            ckpt["stem"] = torch.load(args.frontend / "stem.pt", weights_only=True, map_location="cpu")
        name = ckpt["model"]
        if name in report["runs"]:
            raise ValueError(f"Duplicate run {name}")
        bundle = output / f"{name}.pt"
        if args.test and "calibration" not in ckpt:
            raise ValueError("Use a development-calibrated checkpoint for test")
        runtime = AffectRuntime.from_checkpoint(ckpt)
        if runtime.stem is None:
            actor, listener, pooled = infer(runtime.model, frames, part, indices, batch_size=args.batch_size)
        else:
            key = (runtime.model.cfg.features, stem_identity(runtime))
            if key not in cached:
                cached[key] = input_features(rows, indices, frames, runtime, args.frontend)
            actor, listener, pooled = infer(runtime.model, cached[key], part, batch_size=args.batch_size)
        if not args.test:
            ckpt["perceptual"], ckpt["calibration"] = development_calibration(part, actor, listener)
            torch.save(ckpt, bundle)
        combined = calibrated(actor, listener, ckpt["calibration"])
        heard = calibrated(actor, listener, ckpt["perceptual"])
        run = {
            "heard": measures(part, heard),
            "actor": measures(part, actor),
            "listener": measures(part, listener),
            "calibrated": measures(part, combined),
            "sha": digest(path if args.test else bundle),
            "parameters": sum(p.numel() for p in runtime.model.parameters())
                          + (sum(p.numel() for p in runtime.stem.parameters()) if runtime.stem else 0),
            "calibration": ckpt["calibration"], "best_epoch": ckpt["epoch"],
        }
        report["runs"][name] = run
        predictions[name] = actor
        predictions[f"{name}_heard"] = heard
        predictions[f"{name}_balanced"] = combined
        np.savez(output / f"{name}_{split}.npz", ids=[r["id"] for r in part], pooled=pooled, actor=actor,
                 listener=listener, calibrated=combined)
        del runtime, ckpt, pooled
        print(name, split, [(k, round(r["WA"], 4)) for k, r in run["actor"].items()],
              "listener", round(run["calibrated"]["cremad"]["listener_majority"]["accuracy"], 4), flush=True)
    if args.test:
        report["paired"] = compare(part, predictions, json.loads((ROOT / "recognition_predictions.json").read_text()))
    (output / f"{split}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", type=Path)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--frontend", type=Path, default=WORK / "frontend")
    p.add_argument("--out", type=Path, default=WORK / "evaluation")
    p.add_argument("--test", action="store_true")
    torch.set_num_threads(1)
    run(p.parse_args())
