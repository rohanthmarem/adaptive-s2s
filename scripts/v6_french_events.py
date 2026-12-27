import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts import v6_rhapsodie as rh
from scripts.v6_cache import digest

DESIGN = rh.ROOT / "disfluency_protocol.json"
SPEC = json.loads(DESIGN.read_bytes())
WORK = rh.WORK / "events"
LAG = SPEC["delay"]
STEP = SPEC["hop_ms"] / 1000
STRIDE, OVERLAP = (rh.SPEC["audio"][key] for key in ("stride", "overlap"))


def windows(ticks):
    for start in range(0, ticks, STRIDE):
        if start and ticks - start <= OVERLAP:
            return
        yield start, min(ticks, start + STRIDE + OVERLAP)


def flatten(array, ticks):
    spans = list(windows(ticks))
    if ticks <= LAG or array.shape != (len(spans), STRIDE + OVERLAP):
        raise ValueError("Wrong tick layout")
    parts = [
        row[OVERLAP if start else 0 : stop - start]
        for row, (start, stop) in zip(array, spans, strict=True)
    ]
    y = np.concatenate(parts)[LAG:]
    if len(y) != ticks - LAG or not np.isfinite(y).all():
        raise ValueError("Invalid event predictions")
    return y


def integrate(words, series):
    source = np.asarray(series, dtype=float)
    if source.ndim != 1 or not np.isfinite(source).all():
        raise ValueError("Expected finite event scores")
    if not words:
        return np.empty(0)
    bounds = np.array([(w.start, w.end) for w in words]) / STEP
    lengths = bounds[:, 1] - bounds[:, 0]
    if (
        bounds.min() < 0
        or bounds.max() > len(source) + 1e-8
        or not np.isfinite(bounds).all()
        or np.any(lengths <= 0)
    ):
        raise ValueError("Word outside aligned ticks")
    mass = np.interp(bounds, np.arange(len(source) + 1), np.r_[0, source.cumsum()])
    return np.round((mass[:, 1] - mass[:, 0]) / lengths, 10)


def canonical(t):
    return "".join(x for x in t.casefold() if x.isalpha())


def length(w):
    return w.end - w.start


def pairs(words):
    buckets = defaultdict(lambda: ([], []))
    for i, w in enumerate(words):
        key = canonical(w.text)
        if key:
            buckets[w.speaker, key][int(w.targets[2])].append(i)
    for negatives, positives in buckets.values():
        for i in positives:
            if not negatives:
                break
            j = min(
                negatives,
                key=lambda k: abs(math.log(length(words[i]) / length(words[k]))),
            )
            negatives.remove(j)
            yield i, j


def ap(y, x):
    if y.size == 0 or np.all(y == y[0]):
        return None
    order = np.argsort(-x, kind="stable")
    ends = np.flatnonzero(np.r_[np.diff(x[order]) != 0, True]) + 1
    hits = np.cumsum(y[order])[ends - 1]
    return float(np.sum(np.diff(np.r_[0, hits]) * hits / ends) / hits[-1])


def record(words, scores):
    if (
        scores.keys() != SPEC["models"].keys()
        or len({len(v) for v in scores.values()}) != 1
    ):
        raise ValueError("Need paired word predictions")
    y = np.array([w.targets[2] for w in words], bool)
    keep = np.array(
        [re.fullmatch(r"euh+", canonical(w.text)) is None for w in words],
        bool,
    )
    ids = list(pairs(words))
    out = {
        "n": len(words),
        "h": int(y.sum()),
        "not_euh": int(keep.sum()),
        "h_not_euh": int(y[keep].sum()),
        "pairs": len(ids),
        "close": 0,
        "all": {},
        "exclude_euh": {},
        "matched": {},
        "within_25": {},
    }
    values = {"duration": np.array([length(w) for w in words])}
    for name, series in scores.items():
        values[name] = integrate(words, series)
        values[name + "_rotated"] = integrate(words, np.roll(series, len(series) // 2))
    for name, x in values.items():
        out["all"][name] = ap(y, x)
        out["exclude_euh"][name] = ap(y[keep], x[keep])
        if ids:
            a, b = np.array(ids).T
            span = values["duration"]
            close = np.maximum(span[a], span[b]) <= 1.25 * np.minimum(span[a], span[b])
            test = (x[a] > x[b]).astype(float) + 0.5 * (x[a] == x[b])
            out["matched"][name] = float(test.mean())
            out["close"] = int(close.sum())
            if close.any():
                out["within_25"][name] = float(test[close].mean())
    return out


def summary(records, metric):
    ref = SPEC["reference"]
    eligible = [r[metric] for r in records if r[metric].get(ref) is not None]
    if not eligible:
        return {"recordings": 0}
    rng = np.random.default_rng(SPEC["seed"])
    n = len(eligible)
    samples = rng.integers(n, size=(SPEC["draws"], n))

    def column(k):
        v = np.array([s[k] for s in eligible], float)
        if not np.isfinite(v).all() or not np.all((0 <= v) & (v <= 1)):
            raise ValueError("Invalid per recording measure")
        return v

    def compare(change):
        return {
            "mean": float(change.mean()),
            "better": int((change > 0).sum()),
            "ci95": np.quantile(change[samples].mean(1), [0.025, 0.975]).tolist(),
        }

    arms = {}
    for key in eligible[0]:
        x = column(key)
        arms[key] = {
            "score": float(x.mean()),
            "vs_v5": compare(x - column(ref)),
            "vs_duration": compare(x - column("duration")),
        }
        if key in SPEC["models"]:
            arms[key]["vs_rotated"] = compare(x - column(key + "_rotated"))
    return {"recordings": n, "arms": arms}


def aggregate(rows):
    return {
        **{
            key: sum(r[key] for r in rows)
            for key in ("n", "h", "not_euh", "h_not_euh", "pairs", "close")
        },
        **{
            key: summary(rows, key)
            for key in ("all", "exclude_euh", "matched", "within_25")
        },
    }


def archives():
    rh.verify()
    if any(digest(rh.ROOT / (key + ".json")) != v for key, v in SPEC["inputs"].items()):
        raise ValueError("Changed source or targets")
    with (
        ZipFile(rh.WORK / "Rhap-meta.zip") as meta,
        ZipFile(rh.WORK / "Rhap-proso-all-textgrids.zip") as labels,
        ZipFile(rh.WORK / "Rhap-sound-wav.zip") as waves,
    ):
        for name, (filename, group) in rh.inventory(meta, labels, waves).items():
            if group == SPEC["primary"]:
                yield name, waves, labels, filename


def save(path, **items):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".temp.npz")
    np.savez(temp, **items)
    temp.replace(path)


def prepare():
    from adaptive_s2s.causal_prosody import extract_causal_frames
    from adaptive_s2s.delivery_model import SAMPLES

    for name, waves, _, _ in archives():
        path = WORK / "frames" / (name + ".npz")
        if path.exists():
            continue
        pcm = rh.audio(waves, name)
        ticks = len(pcm) // SAMPLES
        layout = list(windows(ticks))
        data = np.zeros((len(layout), 4 * (STRIDE + OVERLAP), 42), np.float32)
        for row, (a, b) in zip(data, layout, strict=True):
            features = extract_causal_frames(pcm[a * SAMPLES : b * SAMPLES])[0]
            row[: (b - a) * 4] = features
        save(
            path,
            x=data,
            ticks=ticks,
            protocol=digest(DESIGN),
            source=digest(Path(__file__)),
        )
        print(name, ticks, flush=True)


def checks(path):
    with np.load(path, allow_pickle=False) as data:
        if str(data["protocol"]) != digest(DESIGN) or str(data["source"]) != digest(
            Path(__file__)
        ):
            raise ValueError("Stale feature cache")
        return data["x"], int(data["ticks"])


def predict(arm, batch):
    import torch
    from v6_local_events import EVENTS, logits
    from v6_local_events import WORK as LOCAL

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.causal_prosody import DEFAULT_CAUSAL_MODEL, load_causal_student

    torch.set_num_threads(1)
    base = rh.WORK.parent
    path = base / arm / "pretrained.pt"
    if arm == "v5":
        path = DEFAULT_CAUSAL_MODEL
    elif arm == "guided_medium232":
        path = base / (arm + "_dev") / (arm + "_29.pt")
    stamp = SPEC["models"][arm]
    probe = LOCAL / f"{stamp}_{LAG}.pt"
    if digest(path) != stamp or digest(probe) != SPEC["heads"][arm]:
        raise ValueError("Mismatched English probe")
    readout = torch.load(probe, map_location="cpu", weights_only=True)
    if (
        readout["encoder"] != stamp
        or readout["protocol"] != SPEC["inputs"]["local_events_protocol"]
        or readout["events"] != EVENTS
        or readout["lag"] != LAG
    ):
        raise ValueError("Invalid event head")
    model = (
        load_causal_student(path)[0].eval()
        if arm == "v5"
        else AffectRuntime.load(path).model.eval()
    )
    col = EVENTS.index("filled_pause")
    with torch.inference_mode():
        for name, _, _, _ in archives():
            raw = WORK / "frames" / (name + ".npz")
            dest = WORK / arm / (name + ".npz")
            if dest.exists():
                continue
            frames, ticks = checks(raw)
            parts = []
            for part in torch.from_numpy(frames).split(batch):
                h = model.encode_ticks(part) if arm == "v5" else model.encode(part)[0]
                parts.append(logits(readout, h).sigmoid()[:, :, col].numpy().copy())
            pred = flatten(np.concatenate(parts), ticks)
            save(dest, pred=pred, features=digest(raw), model=stamp)
            print(name, len(pred), flush=True)


def score():
    hashes = {}
    results = {}
    for name, _, labels, filename in archives():
        path = WORK / "frames" / (name + ".npz")
        _, ticks = checks(path)
        end = (ticks - LAG) * STEP
        words, _ = rh.tokens(rh.parse(labels.read(filename).decode()), end)
        values = {}
        stamp = digest(path)
        hashes[name] = {}
        for arm, sha in SPEC["models"].items():
            path = WORK / arm / (name + ".npz")
            with np.load(path, allow_pickle=False) as item:
                v = item["pred"]
                if (
                    str(item["model"]) != sha
                    or str(item["features"]) != stamp
                    or v.shape != (ticks - LAG,)
                    or not np.isfinite(v).all()
                    or np.any((v < 0) | (v > 1))
                ):
                    raise ValueError("Invalid source or clock")
                values[arm] = v
                hashes[name][arm] = digest(path)
        results[name] = record(words, values)
    if len(results) != 21 or "Rhap-D2004" not in results:
        raise ValueError("Missing recording")
    return {
        "design": digest(DESIGN),
        "implementation": digest(Path(__file__)),
        "predictions": hashes,
        "recordings": len(results),
        "source": SPEC["source_task"],
        "target": SPEC["target"],
        "training_in_french": False,
        "primary": aggregate(list(results.values())),
        "untruncated": aggregate([v for k, v in results.items() if k != "Rhap-D2004"]),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "predict", "score"])
    p.add_argument("--arm", choices=SPEC["models"])
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--out", type=Path, default=WORK / "disfluency.json")
    args = p.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "predict":
        if not args.arm or args.batch < 1:
            p.error("Expected a model and positive batch size")
        predict(args.arm, args.batch)
    else:
        report = score()
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print({k: v["score"] for k, v in report["primary"]["all"]["arms"].items()})


if __name__ == "__main__":
    main()
