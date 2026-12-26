import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from v6_boundaries import WORK as BOUNDARIES
from v6_boundaries import fingerprint
from v6_local_events import EVENTS, aligned, logits
from v6_local_events import PROTOCOL as EVENT_SPEC
from v6_local_events import WORK as LOCAL
from v6_open_yap import COLUMNS, PROTOCOL, SPEC, WORK
from v6_pause_probe import contrast
from v6_turns import SPEC as TURN_SPEC
from v6_turns import encode, metrics, predict

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.causal_prosody import DEFAULT_CAUSAL_MODEL, load_causal_student


def event_report(y, scores, groups):
    if (y.shape != (*scores.shape[:2], len(COLUMNS)) or len(groups) != len(y)
            or scores.shape[-1] != 3 or not np.isfinite(scores).all()):
        raise ValueError("Misaligned projection")
    result = {}
    for i, column in enumerate(COLUMNS):
        target = y[:, :, i]
        valid = target >= 0
        p = scores[:, :, i if i < 3 else 0]
        shifted = np.roll(p, p.shape[1] // 2, axis=1)
        by_group = {}
        for group in np.unique(groups):
            take = valid & (groups == group)[:, None]
            if np.unique(target[take]).size == 2:
                by_group[str(group)] = float(average_precision_score(target[take], p[take]))
        result[column] = {
            "ticks": int(valid.sum()), "positives": int(target[valid].sum()),
            "ap": float(average_precision_score(target[valid], p[valid])),
            "shifted_ap": float(average_precision_score(target[valid], shifted[valid])),
            "group_ap": by_group,
        }
    return result


def pair_delta(values, ref):
    groups = sorted(values)
    if not groups or groups != sorted(ref):
        raise ValueError("Missing matched conversations")
    effects = np.array([values[group] - ref[group] for group in groups])
    rng = np.random.default_rng(SPEC["seed"])
    draws = rng.choice(effects, (SPEC["draws"], len(effects))).mean(1)
    return {
        "groups": len(groups), "delta": float(effects.mean()),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist() if len(groups) > 1 else None,
    }


def checked(folder):
    index = json.loads((folder / "index.json").read_text())
    pairs = index.pop("pairs")
    if (len(pairs) != 16 or index["protocol"] != fingerprint(PROTOCOL)
            or index["script"] != fingerprint(Path(__file__).with_name("v6_open_yap.py"))
            or index["boundaries"] != fingerprint(Path(__file__).with_name("v6_boundaries.py"))
            or index["turns"] != fingerprint(Path(__file__).with_name("v6_turns.py"))):
        raise ValueError("Mismatched corpus manifest")
    for i, sha in enumerate(pairs):
        path = folder / f"pair_{i:02d}.npz"
        if sha != fingerprint(path):
            raise ValueError("Altered pair")
        with np.load(path) as source:
            if json.loads(str(source["version"])) != index | {"group": i}:
                raise ValueError("Wrong input order")
        yield path


def probes(name, path):
    sha = fingerprint(path)
    lag = SPEC["lag"]
    pause = json.loads((BOUNDARIES / "turn" / f"{name}.json").read_text())
    local = torch.load(LOCAL / f"{sha}_{lag}.pt", map_location="cpu", weights_only=True)
    if (pause["encoder"] != sha or pause["protocol"] != fingerprint(TURN_SPEC)
            or pause["train"] != fingerprint(BOUNDARIES / "train.json")
            or local["encoder"] != sha or local["protocol"] != fingerprint(EVENT_SPEC)
            or local["events"] != EVENTS or local["lag"] != lag):
        raise ValueError("Wrong source, task or encoder for transfer")
    return pause, local


@torch.inference_mode()
def predictions(name, path, inputs, work):
    pause, head = probes(name, path)
    digest = hashlib.sha256()
    for filename in [Path(__file__), work / "inputs" / "index.json"]:
        digest.update(fingerprint(filename).encode())
    digest.update(json.dumps(pause, sort_keys=True).encode())
    for field in ("weight", "bias"):
        digest.update(head[field].numpy().tobytes())
    cache = work / f"{digest.hexdigest()}.npz"
    if not cache.exists():
        shifts, events = [], []
        is_base = path == DEFAULT_CAUSAL_MODEL
        model = load_causal_student(path)[0].eval() if is_base else AffectRuntime.load(path).model
        for record in inputs:
            with np.load(record) as data:
                x = torch.from_numpy(data["x"])
                for part in x.split(48):
                    h = model.encode_ticks(part.float()) if is_base else model.encode(part.float())[0]
                    delayed = aligned(h, SPEC["lag"])
                    events.append(logits(head, delayed).sigmoid()[:, :, [1, 2, 4]].numpy())
                last = encode(model, data["pauses"], data["lengths"], is_base)
                shifts.append(predict(last, pause["coefficients"]))
        tmp = cache.with_suffix(".partial.npz")
        np.savez(tmp, shift=np.concatenate(shifts), events=np.concatenate(events))
        tmp.replace(cache)
    with np.load(cache) as data:
        return data["shift"], data["events"], head["training"]


def evaluate(args):
    folder = args.work / "inputs"
    inputs = list(checked(folder))
    fields = []
    for i, record in enumerate(inputs):
        with np.load(record) as data:
            y = aligned(torch.from_numpy(data["events"]), 0).numpy()
            shift = data["shift"]
            fields.append((y, np.repeat(i, len(y)), shift, np.repeat(i, len(shift)), data["smart"]))
    events, windows, turn, pairs, smart = (np.concatenate(a) for a in zip(*fields, strict=True))
    models = {"v5": DEFAULT_CAUSAL_MODEL}
    for name, path in args.model:
        if name in models or name == "smart" or not name.isidentifier():
            raise ValueError("Repeated or invalid model")
        models[name] = Path(path)
    report = {
        "protocol": fingerprint(PROTOCOL), "inputs": fingerprint(folder / "index.json"),
        "windows": len(windows), "conversations": len(inputs), "pauses": len(turn),
        "next_track_differs": int(turn.sum()), "reference_smart": metrics(turn, smart), "models": {},
    }
    for name, path in models.items():
        p, q, train = predictions(name, path, inputs, args.work)
        if name == "v5":
            base = p
            report["training"] = train
        if train != report["training"]:
            raise ValueError("Changed AMI training windows")
        details = event_report(events, q, windows)
        fields = metrics(turn, p)
        fields["vs_smart"] = contrast(turn, p, smart, pairs)
        fields["vs_v5"] = contrast(turn, p, base, pairs)
        if name != "v5":
            for key, row in details.items():
                ref = report["models"]["v5"]["events"][key]
                row["vs_v5"] = pair_delta(row["group_ap"], ref["group_ap"])
        report["models"][name] = {"encoder": fingerprint(path), "turn": fields, "events": details}
        print(name, round(fields["auc"], 4), *(round(v["ap"], 4) for v in details.values()), flush=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", nargs=2, default=[])
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--out", type=Path, required=True)
    torch.set_num_threads(1)
    evaluate(parser.parse_args())
