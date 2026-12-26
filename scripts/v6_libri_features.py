import argparse
import json
from pathlib import Path

import numpy as np

from adaptive_s2s.word_focus import WordFocus, clocks, measurements, overlaps
from scripts.v6_libri_data import CFG, PROTOCOL, ROOT, WORK, digest, load

BASE = WORK.parent
HEAD = BASE / "expresso/focus.npz"
TICKS = BASE / "alpha157"
FEATURES = WORK / "features"
V6 = ("alpha157", "unit232", "scale232", "chosen")


def pool(name, words, states, head=None):
    tokens = [w[0] for w in words]
    spans = [(50 * a, 50 * b) for _, a, b in words]
    visible = states[2:] if name in V6 else states
    if name == "raw":
        raw = measurements(overlaps(spans, len(states), 1), states[:, -10:])
        return {**clocks(tokens, spans), "raw": raw}
    if name not in (*V6, "v5"):
        raise ValueError("Unknown representation")
    result = {name: measurements(overlaps(spans, len(visible), 4), visible)}
    if head is not None:
        if name != "alpha157" or head.lag != 2:
            raise ValueError("Only the original emphasis projector is applicable")
        result["focus"] = head.predict(tokens, spans, visible)
    return result


def cached(path, meta):
    marker = path.with_suffix(".json")
    if not marker.exists() or not path.exists():
        return False
    source = json.loads(marker.read_bytes())
    return source["inputs"] == meta and source["sha"] == digest(path)


def save(path, meta, data):
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Non-finite acoustic feature")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.savez(handle, **data)
    temp.replace(path)
    temp.write_text(json.dumps({"inputs": meta, "sha": digest(path)}, sort_keys=True) + "\n")
    temp.replace(path.with_suffix(".json"))


def inventory():
    table, _ = load()
    record = WORK / "samples.json"
    data = json.loads(record.read_bytes())
    if (data["protocol"] != digest(PROTOCOL) or data["source"] != digest(Path(__file__).with_name("v6_libri_data.py"))
            or table.keys() != data["rows"].keys()):
        raise ValueError("Audio does not match the annotations")
    metadata = {
        "protocol": data["protocol"], "audio": digest(record), "features": digest(Path(__file__)),
        "source": {name: digest(ROOT / "src/adaptive_s2s" / (name + ".py")) for name in
                   ("word_focus", "streaming_affect", "affect_runtime", "affect_onnx", "causal_prosody")},
    }
    return table, data["rows"], metadata


def group(table):
    readers = sorted({r["speaker"] for r in table.values()})
    return {person: sorted(k for k, r in table.items() if r["speaker"] == person) for person in readers}


def inputs(name, chosen, baseline):
    if name == "raw":
        return None, {}
    if name == "alpha157":
        keys = (TICKS / "ticks.onnx", TICKS / "readout.pt", HEAD)
        return TICKS, {p.name: digest(p) for p in keys}
    if name == "v5":
        path = baseline
    elif name == "chosen":
        if chosen is None:
            raise ValueError("Missing selected checkpoint")
        path = chosen
    else:
        path = BASE / name / "pretrained.pt"
    stamp = digest(path)
    if name in ("unit232", "scale232"):
        spec = json.loads(PROTOCOL.with_name("distill_protocol.json").read_bytes())
        if stamp != spec["initial" if name == "unit232" else "target"]:
            raise ValueError("Unexpected pretraining checkpoint")
    return path, {"encoder": stamp}


def waveform(stem, record):
    import soundfile as sf
    from scipy.signal import resample_poly

    path = WORK / "audio" / (stem + ".wav")
    if digest(path) != record["sha256"]:
        raise ValueError("Changed recording")
    pcm, rate = sf.read(path, dtype="float32")
    if rate != 24000 or pcm.shape != (record["samples"],):
        raise ValueError("Mismatched audio geometry")
    return resample_poly(pcm, 2, 3)


def raw_features(stems, samples, table):
    from adaptive_s2s.causal_prosody import extract_causal_frames

    frames, parts = [], []
    for stem in stems:
        wave = waveform(stem, samples[stem])
        x = extract_causal_frames(wave)[0]
        x = x[:len(x) // 4 * 4]
        if not len(x):
            raise ValueError("Expected a complete tick in " + stem)
        frames.append(x)
        parts.append(pool("raw", table[stem]["words"], x))
    return {"frames": np.concatenate(frames), "lengths": np.array(list(map(len, frames))), **joined(parts)}


def joined(parts):
    return {k: np.concatenate([row[k] for row in parts]) for k in parts[0]}


def encoded(name, stems, source, table, model, head, batch):
    import torch

    with np.load(source) as arrays:
        lengths = arrays["lengths"]
        x = torch.from_numpy(arrays["frames"])
    if lengths.shape != (len(stems),) or x.shape != (lengths.sum(), 42) or np.any(lengths % 4):
        raise ValueError("Mismatched causal frames")
    pieces = x.split(lengths.tolist())
    parts = [None] * len(stems)
    order = np.argsort(lengths)
    for start in range(0, len(order), batch):
        ids = order[start:start + batch]
        frames = torch.nn.utils.rnn.pad_sequence([pieces[i] for i in ids], batch_first=True)
        h = model.encode_ticks(frames) if name == "v5" else model.encode(frames)[0]
        if h.shape[:2] != (len(ids), frames.size(1) // 4):
            raise ValueError("Incomplete encoder output")
        for i, hidden in zip(ids, h, strict=True):
            parts[i] = pool(name, table[stems[i]]["words"], hidden[:lengths[i] // 4].numpy(), head)
    return joined(parts)


def run(name, chosen, batch, limit):
    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.causal_prosody import DEFAULT_CAUSAL_MODEL, load_causal_student

    torch.set_num_threads(1)
    if batch < 1:
        raise ValueError("Expected a positive batch size")
    table, samples, meta = inventory()
    path, weights = inputs(name, chosen, DEFAULT_CAUSAL_MODEL)
    head = WordFocus.load(HEAD, TICKS) if name == "alpha157" else None
    if head is not None:
        batch = 1
    model, completed = None, 0
    with torch.inference_mode():
        for reader, stems in group(table).items():
            common = {**meta, "names": stems}
            target = FEATURES / name / (reader + ".npz")
            provenance = {**common, "weights": weights, "batch": batch if name != "raw" else 1}
            src = FEATURES / "raw" / target.name
            if name != "raw":
                if not cached(src, {**common, "weights": {}, "batch": 1}):
                    raise ValueError("Prepare causal inputs first")
                provenance["raw"] = digest(src)
            if cached(target, provenance):
                continue
            if name == "raw":
                data = raw_features(stems, samples, table)
            else:
                if model is None:
                    model = (load_causal_student(path)[0].eval() if name == "v5"
                             else AffectRuntime.load(path).model)
                data = encoded(name, stems, src, table, model, head, batch)
            if len(data[name]) != sum(len(table[k]["words"]) for k in stems):
                raise ValueError("Incomplete words")
            save(target, provenance, data)
            print(name, reader, data[name].shape, flush=True)
            del data
            completed += 1
            if completed == limit:
                break


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name", choices=[n for n in CFG["features"] if n not in ("shape", "duration")])
    cli.add_argument("--chosen", type=Path)
    cli.add_argument("--batch", type=int, default=5)
    cli.add_argument("--limit", type=int)
    args = cli.parse_args()
    run(args.name, args.chosen, args.batch, args.limit)
