import argparse
import json
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s import prominence
from scripts import v6_focus_source as expresso
from scripts import v6_innovation_bank as bank
from scripts.v6_cache import cached, digest, save
from scripts.v6_rav_ratings_data import committed

PLAN = Path("experiments/encoder_v6/scope_words_plan.json")
HOME = Path("out/encoder_v6/scope")
SPEC = json.loads(PLAN.read_bytes())
ARMS = tuple(SPEC["acoustics"]["models"])
LAYERS = ARMS[2:]
PARTS = ("probe", "main", "repeat", "transfer")


def registration():
    if committed(PLAN) != SPEC or any(digest(Path(k)) != v for k, v in SPEC["frozen"].items()):
        raise ValueError("Unverified emphasis transfer operator")
    return SPEC["supervision"]


def source(rows):
    held = {r["id"] for r in rows if r["split"] == "benchmark"}
    probe = [r for r in rows if r["split"] == "probe"]
    if (
        len(probe) + len(held) != len(rows)
        or len({r["id"] for r in rows}) != len(rows)
        or expresso.training(rows, held) != {r["id"] for r in probe}
    ):
        raise ValueError("Inconsistent Expresso supervision split")
    speakers = np.array([int(r["id"][2:4]) for r in probe])
    y = np.array([v for r in probe for v in expresso.stress(r["text"])], dtype=np.int8)
    return probe, speakers, y


def training():
    sup = registration()
    manifest = expresso.WORK / "sources.json"
    alignment = expresso.WORK / "align.json"
    if digest(manifest) != sup["manifest"] or digest(alignment) != sup["alignment"]:
        raise ValueError("Changed Expresso training source")
    clips, actors, y = source(json.loads(manifest.read_bytes()))
    count = len({tuple(expresso.words(x["text"])) for x in clips})
    if (
        len(clips) != sup["n"]
        or len(y) != sup["words"]
        or count != sup["scripts"]
        or y.sum() != sup["requested_positive_words"]
        or set(actors) != {1, 2, 3, 4}
    ):
        raise ValueError("Changed word supervision")
    return clips, actors, y


def base(frames, lengths, spans, words=None):
    lengths = np.asarray(lengths)
    if (
        lengths.ndim != 1
        or lengths.dtype.kind not in "iu"
        or not len(lengths)
        or np.any(lengths < 4)
        or np.any(lengths % 4)
        or len(lengths) != len(spans)
        or frames.shape != (lengths.sum(), 42)
        or not np.isfinite(frames).all()
    ):
        raise ValueError("Misaligned acoustic frame counts")
    counts = np.array([len(t) for t in spans]) if words is None else np.asarray(words)
    if counts.dtype.kind not in "iu" or counts.shape != lengths.shape or np.any(counts < 1):
        raise ValueError("Expected a positive word count per utterance")
    n = counts.sum()
    clock = np.zeros((n, 4), dtype=np.float32)
    signal = np.zeros((n, 210), dtype=np.float32)
    times = np.zeros((n, 2), dtype=np.float64)
    valid = np.zeros(len(lengths), dtype=bool)
    start, word = 0, 0
    for i, (size, spelling, bounds) in enumerate(zip(lengths, counts, spans, strict=True)):
        at = slice(word, word + spelling)
        chunk = frames[start : start + size]
        start += size
        word += spelling
        if bounds is None:
            continue
        if len(bounds) != spelling:
            raise ValueError("CTC word count changed")
        times[at] = np.asarray(bounds, dtype=np.float64) * 0.02
        clock[at], signal[at] = prominence.measure_words(times[at], chunk)
        valid[i] = np.all(clock[at, 2] > 0)
        clock[at, 0] = np.log(clock[at, 0])
        clock[at, 1] = np.log1p(clock[at, 1])
    return {
        "clock": clock,
        "signal": signal,
        "counts": counts,
        "valid": valid,
        "times": times,
        "frames": frames,
        "lengths": lengths,
    }


def pool(block, tokens):
    steps = block["lengths"] // 4
    if tokens.ndim != 2 or len(tokens) != steps.sum() or not np.isfinite(tokens).all():
        raise ValueError("Inconsistent hidden-state grid")
    output = np.zeros((len(block["clock"]), 2, tokens.shape[1]), dtype=np.float32)
    tick, word = 0, 0
    for i, (n, m) in enumerate(zip(steps, block["counts"], strict=True)):
        at = slice(word, word + m)
        if block["valid"][i]:
            output[at] = prominence.pool_layers(
                block["times"][at], tokens[tick : tick + n, None, :]
            )[:, :, 0]
        tick += n
        word += m
    return output


def join(small, wide):
    if small.shape != (len(wide), 2, 320) or wide.shape != (len(wide), 2, 768):
        raise ValueError("Incorrect dimensions for the frozen combination")
    return np.concatenate((small, wide @ bank.basis(768, 320)), axis=2)


def design(block, arm, features):
    if arm not in ARMS or (features is None) != (arm not in LAYERS):
        raise ValueError("Unexpected feature set")
    parts = [block["clock"]]
    if arm != "clock":
        parts.append(block["signal"])
    if features is not None:
        n = len(block["clock"])
        if features.shape != (n, 2, bank.WIDTH[arm]) or not np.isfinite(features).all():
            raise ValueError("Unexpected encoder output dimension")
        parts.append(features.reshape(n, -1))
    return np.column_stack(parts)


def path(part, arm):
    if part not in PARTS or arm not in ("base", *LAYERS):
        raise ValueError("Unregistered speech representation")
    return HOME / part / (arm + ".npz")


def metadata(part, arm):
    path(part, arm)
    registration()
    files = [
        PLAN,
        Path(__file__),
        Path(bank.language.__file__),
        Path("src/adaptive_s2s/causal_prosody.py"),
        bank.job.INPUTS,
    ]
    if part != "probe":
        from scripts import v6_scope_source as external

        files.extend([external.PANEL, Path(external.__file__)])
    if arm != "base":
        files.append(path(part, "base"))
    if arm == "wide_static":
        files.extend(path(part, model) for model in (bank.SMALL, "wide"))
    return {"arm": arm, "part": part, "files": {p.as_posix(): digest(p) for p in files}}


def read(part, arm):
    file = path(part, arm)
    if file.is_symlink() or not cached(file, metadata(part, arm)):
        raise ValueError("Missing or changed word features")
    with np.load(file, allow_pickle=False) as f:
        return dict(f)


def training_base():
    from scripts import v6_focus_align as ctc

    clips, actors, y = training()
    records = json.loads((expresso.WORK / "align.json").read_bytes())["clips"]
    times = []
    for row in clips:
        entry = records[row["id"]]
        ref = entry["source"]
        if ref["tokens"] != expresso.words(row["text"]) or ref["audio"] != row["sha"]:
            raise ValueError("Clip or alignment text mismatch")
        times.append(entry["times"])
    acoustic = bank.language.acoustics([ctc.read_clip(expresso.WORK, r) for r in clips])
    block = base(acoustic["states"], acoustic["lengths"], times)
    if block["counts"].sum() != len(y) or len(actors) != len(times):
        raise ValueError("Inconsistent Expresso word labels")
    return block


def extract(part, arm):
    if arm == "base":
        if part == "probe":
            return training_base()
        from scripts import v6_scope_source as external

        return external.inputs(part)
    if arm == "wide_static":
        return {
            "features": join(read(part, bank.SMALL)["features"], read(part, "wide")["features"])
        }
    block = read(part, "base")
    tokens, n, parity = bank.causal(bank.network(arm), block["frames"], block["lengths"])
    if not np.array_equal(n * 4, block["lengths"]):
        raise ValueError("Word evidence timebase changed")
    return {"features": pool(block, tokens), "parity": np.array(parity)}


def run(part, arm):
    store = path(part, arm)
    stamp = metadata(part, arm)
    if not cached(store, stamp):
        if store.exists() or store.with_suffix(".json").exists():
            raise ValueError("Refusing to replace word measurements")
        with torch.inference_mode():
            result = extract(part, arm)
        save(store, stamp, result)
    data = read(part, arm)
    if arm == "base":
        print(part, arm, len(data["counts"]), data["counts"].sum(), data["valid"].sum())
    else:
        print(part, arm, data["features"].shape, float(data.get("parity", 0)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=PARTS)
    parser.add_argument("arm", choices=["base", *LAYERS])
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.part, args.arm)
