import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from e2v_features import V5, datasets, digest, read_turn
from train_causal_v4 import _load_audio_16k
from v6_data import WORK
from v6_gain import VIEWS, level, scale

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.causal_prosody import AFFECT_LABELS, extract_causal_frames, load_causal_student

LEVELS = ("native", *VIEWS)
NEUTRAL = AFFECT_LABELS.index("neutral")


def items(split):
    clips, pairs, _ = datasets()
    for row in clips:
        if row["split"] == split:
            yield row, Path(row["path"])
    for pair in pairs:
        if pair["split"] == split:
            for i, span in enumerate(pair["spans"]):
                key = (pair["corpus"], pair["meeting"], *span)
                yield {"id": f"{pair['pair_id']}_{i}", "corpus": key[0], "speaker": pair["speaker"]}, key


def prepare(rows, path):
    data, lengths, levels, hashes = [], [], [], []
    for i, (_, key) in enumerate(rows):
        signal = read_turn(key) if isinstance(key, tuple) else _load_audio_16k(key)
        hashes.append(hashlib.sha256(signal.tobytes()).hexdigest())
        length = len(signal) // 1280
        lengths.append(length)
        if not length:
            raise ValueError("No complete tick")
        waves = [signal, *(scale(signal, name) for name in VIEWS)]
        levels.append([level(x) for x in waves])
        data.append(np.stack([extract_causal_frames(x)[0][:4 * length].astype(np.float16) for x in waves], axis=0))
        if i % 200 == 199:
            print("features", i + 1, len(rows), flush=True)
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, x=np.concatenate(data, axis=1), ticks=lengths, ids=[r["id"] for r, _ in rows],
             levels=levels, hashes=hashes, modes=LEVELS)
    tmp.replace(path)


@torch.inference_mode()
def predictions(data, ticks, checkpoint):
    if checkpoint == V5:
        model, quantiles, _ = load_causal_student(V5)
        bias = torch.tensor(quantiles.affect_logit_bias or [0.] * len(AFFECT_LABELS))
    else:
        runtime = AffectRuntime.load(checkpoint)
        if runtime.stem is not None:
            raise ValueError("Gain tests require the 42-channel streaming input")
        model = runtime.model
    starts = np.cumsum(ticks) - ticks
    scores = np.empty((len(ticks), len(LEVELS), len(AFFECT_LABELS)), dtype=np.float32)
    order = np.argsort(ticks)
    for i in range(0, len(order), 8):
        index = order[i:i + 8]
        t = ticks[index]
        positions = starts[index, None] * 4 + np.arange(max(t) * 4)
        valid = np.arange(max(t))[None] < t[:, None]
        positions[~valid.repeat(4, 1)] = 0
        x = torch.from_numpy(data[:, positions]).flatten(0, 1).float()
        mask = torch.from_numpy(valid).repeat(len(LEVELS), 1)
        if checkpoint == V5:
            logits = model.affect_head.forward_spans(model(x)["hidden"], mask)[0]
            result = (logits / quantiles.affect_temperature + bias).softmax(-1)
        else:
            actor, listener, _ = model(x, mask)
            logits = torch.lerp(actor, listener, runtime.listener_weight)
            result = (logits / runtime.temperature + runtime.bias).softmax(-1)
        scores[index] = result.view(len(LEVELS), len(t), -1).transpose(0, 1).numpy()
    return scores


def breakdown(rows, scores):
    y = np.array([r.get("label_idx", -1) for r in rows])
    votes = np.array([r.get("soft_target", [0.] * len(AFFECT_LABELS)) for r in rows])
    listener = votes.argmax(1)
    majority = votes.max(1) > 0.5
    result = {}
    for i, name in enumerate(LEVELS):
        p = scores[:, i]
        prediction = p.argmax(1)
        emitted = (p.max(1) >= 0.5) & (prediction != NEUTRAL)
        result[name] = {
            "changed_top": float((prediction != scores[:, 0].argmax(1)).mean()),
            "mean_tv": float(np.abs(p - scores[:, 0]).sum(1).mean() / 2),
            "nonneutral_ge_half": int(emitted.sum()),
            "sad_ge_half": int((emitted & (prediction == AFFECT_LABELS.index("sad"))).sum()),
        }
        if (y >= 0).all():
            result[name]["actor_wa"] = float((prediction == y).mean())
        if rows[0]["corpus"] == "cremad":
            flat, other = majority & (listener == NEUTRAL), majority & (listener != NEUTRAL)
            result[name].update(listener_wa=float((prediction == listener)[majority].mean()),
                                neutral_fp_ge_half=float(emitted[flat].mean()),
                                detected_ge_half=float((emitted & (prediction == listener))[other].mean()))
    return result


def run(args):
    args.work.mkdir(exist_ok=True, parents=True)
    split = "test" if args.test else "validation"
    rows = list(items(split))
    archive = args.work / f"gain_{split}.npz"
    if not archive.exists() or args.rebuild:
        prepare(rows, archive)
    with np.load(archive) as f:
        if not np.array_equal(f["ids"], [r["id"] for r, _ in rows]) or not np.array_equal(f["modes"], LEVELS):
            raise ValueError("A different split or gain series populated the cache")
        data, ticks, levels = f["x"], f["ticks"], f["levels"]
    result = dict(split=split, input_sha=digest(archive), diagnostic="offline gain controls on the same full clips",
                  scope="unrestricted affect posterior, no endpoint or evidence filter", models={}, corpora={})
    corpora = np.array([r["corpus"] for r, _ in rows])
    for k in np.unique(corpora):
        values = levels[corpora == k]
        result["corpora"][k] = {"n": len(values), "median_db": dict(zip(LEVELS, np.median(values, 0).tolist(), strict=True))}
    for path in [V5, *args.models]:
        name = "v5" if path == V5 else path.stem
        if name in result["models"]:
            raise ValueError("Duplicate gain evaluation name")
        key = digest(path)
        cache = args.work / f"{result['input_sha']}_{key}.npy"
        if not cache.is_file():
            np.save(cache, predictions(data, ticks, path))
        scores = np.load(cache)
        if not np.isfinite(scores).all() or not np.allclose(scores.sum(-1), 1, atol=1e-5):
            raise ValueError("Invalid posterior")
        model = {"sha": key}
        for k in np.unique(corpora):
            subset = [r for r, _ in rows if r["corpus"] == k]
            model[k] = breakdown(subset, scores[corpora == k])
            print(name, k, [round(v["changed_top"], 3) for v in model[k].values()],
                  [v["sad_ge_half"] for v in model[k].values()], flush=True)
        result["models"][name] = model
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, default=WORK / "gain")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--test", action="store_true")
    torch.set_num_threads(1)
    run(p.parse_args())
