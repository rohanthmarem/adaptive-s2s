import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from v6_boundaries import fingerprint
from v6_local_events import (
    CONFIG,
    EVENTS,
    LAGS,
    PROTOCOL,
    WORK,
    aligned,
    fit,
    logits,
    prepare,
)

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.causal_prosody import DEFAULT_CAUSAL_MODEL, load_causal_student


def metrics(targets, predictions, teams):
    if len(teams) != len(targets) or predictions.shape[:2] != targets.shape[:2]:
        raise ValueError("Events must use the same windows")
    result = {}
    for i, name in enumerate(EVENTS[:predictions.shape[-1]]):
        y = targets[:, :, i].numpy()
        p = predictions[:, :, i].float().sigmoid().numpy()
        valid = y >= 0
        by_team = {}
        for team in np.unique(teams):
            take = valid & (teams[:, None] == team)
            if np.unique(y[take]).size == 2:
                by_team[str(team)] = float(average_precision_score(y[take], p[take]))
        shifted = np.roll(p, p.shape[1] // 2, axis=1)
        a, b = y[valid], p[valid]
        if np.unique(a).size != 2:
            raise ValueError(f"No contrast for {name}")
        result[name] = {
            "ticks": int(valid.sum()), "positives": int(a.sum()),
            "average_precision": float(average_precision_score(a, b)),
            "roc_auc": float(roc_auc_score(a, b)),
            "brier": float(np.square(a - b).mean()),
            "shifted_ap": float(average_precision_score(a, shifted[valid])),
            "team_ap": by_team,
        }
    return result


def compare(scores, baseline):
    result = {}
    for event, current in scores.items():
        reference = baseline[event]
        teams = sorted(reference["team_ap"])
        if not teams or teams != sorted(current["team_ap"]):
            raise ValueError("Unmatched teams")
        delta = np.array([current["team_ap"][t] - reference["team_ap"][t] for t in teams])
        rng = np.random.default_rng(CONFIG["seed"])
        sampled = rng.choice(delta, size=(CONFIG["draws"], len(teams))).mean(1)
        result[event] = {
            "teams": len(teams), "pooled": current["average_precision"] - reference["average_precision"],
            "macro": float(delta.mean()),
            "ci95": np.quantile(sampled, [0.025, 0.975]).tolist() if len(teams) > 1 else None,
        }
    return result


class Panel:
    def __init__(self, split):
        frames, y, self.teams = prepare(split)
        digest = hashlib.sha256()
        for array in (frames, y, self.teams):
            digest.update(np.ascontiguousarray(array))
        self.sha = digest.hexdigest()
        self.x = torch.from_numpy(frames)
        self.target = aligned(torch.from_numpy(y), 0)

    @torch.inference_mode()
    def encode(self, path, work, batch_size):
        if path is None:
            return self.x.unflatten(1, (-1, 4)).flatten(2), None
        key = fingerprint(path)
        cache = work / f"{key}_{self.sha}.pt"
        if cache.exists():
            data = torch.load(cache, map_location="cpu", weights_only=True, mmap=True)
            if data["encoder"] != key or data["inputs"] != self.sha:
                raise ValueError("Wrong event feature cache")
            return data["hidden"], data["native"]
        base = path == DEFAULT_CAUSAL_MODEL
        model = load_causal_student(path)[0].eval() if base else AffectRuntime.load(path).model
        hidden, native, offset = None, [], 0
        for part in self.x.split(batch_size):
            if base:
                h = model.encode_ticks(part.float())
                native.append(torch.cat((model.event_head(h), model.overlap_head(h)), -1))
            else:
                h = model.encode(part.float())[0]
            values = h.half()
            if values.shape[:2] != (len(part), CONFIG["window_ticks"]) or not values.isfinite().all():
                raise ValueError("Invalid event encoder output")
            if hidden is None:
                hidden = values.new_empty((len(self.x), *values.shape[1:]))
            hidden[offset:offset + len(part)] = values
            offset += len(part)
        current = torch.cat(native) if native else None
        if hidden is None or offset != len(self.x):
            raise ValueError("Invalid event encoder output")
        temp = cache.with_suffix(".partial")
        torch.save({"encoder": key, "inputs": self.sha, "hidden": hidden, "native": current}, temp)
        temp.replace(cache)
        return hidden, current


def score_model(training, held, path, work, batch_size, *, bounded=False):
    a, _ = training.encode(path, work, batch_size)
    b, native = held.encode(path, work, batch_size)
    if native is not None:
        yield "v5_native", metrics(held.target, aligned(native, 0), held.teams)
    for lag in LAGS:
        projection = fit(aligned(a, lag), training.target, bounded=bounded)
        values = aligned(b, lag)
        test = torch.cat([logits(projection, part) for part in values.split(batch_size)]) if bounded else logits(projection, values)
        if path:
            key = fingerprint(path)
            artifact = {
                "protocol": fingerprint(PROTOCOL), "training": training.sha, "encoder": key,
                "lag": lag, "events": EVENTS, "burn_in": CONFIG["burn_in"], **projection,
            }
            torch.save(artifact, work / f"{key}_{lag}.pt")
        yield str(lag), metrics(held.target, test, held.teams)


def run(args):
    args.work.mkdir(exist_ok=True, parents=True)
    split = "test" if args.test else "validation"
    training, held = Panel("train"), Panel(split)
    if set(training.teams) & set(held.teams):
        raise ValueError("Leaking meeting teams")
    candidates = {"frames": None, "v5": DEFAULT_CAUSAL_MODEL}
    for name, path in args.model:
        if name in candidates or name == "v5_native":
            raise ValueError(f"Duplicate model {name}")
        candidates[name] = Path(path)
    data = {
        "protocol": fingerprint(PROTOCOL), "split": split, "training_sha": training.sha, "held_sha": held.sha,
        "train_windows": len(training.x), "held_windows": len(held.x), "encoders": {}, "models": {},
    }
    models = data["models"]
    for name, path in candidates.items():
        if path:
            data["encoders"][name] = fingerprint(path)
        for lag, report in score_model(training, held, path, args.work, args.batch, bounded=args.bounded):
            key = lag if lag == "v5_native" else f"{name}_{lag}"
            models[key] = report
            print(key, *(round(v["average_precision"], 4) for v in report.values()), flush=True)
    data["vs_v5"] = {key: compare(v, models["v5_" + key.rsplit("_", 1)[1]])
                     for key, v in models.items() if key != "v5_native"}
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", nargs=2, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--bounded", action="store_true")
    parser.add_argument("--batch", type=int, default=48)
    torch.set_num_threads(1)
    run(parser.parse_args())
