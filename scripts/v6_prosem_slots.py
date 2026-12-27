import argparse
import time
from pathlib import Path

import numpy as np

from adaptive_s2s.utterance_tokens import ProductVocabulary, equal_time_slots
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio


CONFIG = ps.SPEC["audio"]
SLOTS = CONFIG["slots"]
BASE = CONFIG["models"] + CONFIG["controls"]
ARMS = BASE + [CONFIG["hybrid"], "pq"]
DEPENDENCIES = [
    "scripts/v6_prosem_slots.py",
    "scripts/v6_detroit_cache.py",
    "scripts/v6_map_audio.py",
    "src/adaptive_s2s/utterance_tokens.py",
    "src/adaptive_s2s/causal_prosody.py",
    "src/adaptive_s2s/streaming_affect.py",
]


def source(speaker, part):
    if part not in ps.SPLITS or speaker not in ps.SPEAKERS:
        raise ValueError("Invalid direction")
    return ps.other(speaker) if part == "test" else speaker


def location(arm, speaker, part):
    if arm not in ARMS:
        raise ValueError("Unknown encoder")
    return ps.split_file("slots/" + arm, speaker, part)


def validate(data, keys):
    if (
        set(data) != {"keys", "values"}
        or not np.array_equal(data["keys"], keys)
        or data["values"].shape[:2] != (len(keys), SLOTS)
        or data["values"].ndim != 3
        or not data["values"].shape[-1]
        or data["values"].dtype != np.float32
        or not np.isfinite(data["values"]).all()
    ):
        raise ValueError("Invalid utterance slots")


def direct(arm, data):
    frames = data["frames"]
    if arm == "contour":
        frames = frames[:, 32:].copy()
        frames[frames[:, 4] <= 0, 1:4] = 0
    elif arm != "frames":
        raise ValueError("Invalid direct baseline")
    return equal_time_slots(frames, data["lengths"], SLOTS)


def control(stats, data):
    if (
        set(stats) != {"keys", "values"}
        or not np.array_equal(stats["keys"], data["keys"])
        or stats["values"].shape != (len(data["keys"]), 5)
    ):
        raise ValueError("Mismatched amplitude or duration input")
    return np.repeat(stats["values"][:, None, :], SLOTS, axis=1)


def encode(model, data):
    import torch

    from scripts.v6_map_audio import encode as ticks

    lengths = data["lengths"] // 4
    with torch.inference_mode():
        width = model.encode(torch.from_numpy(data["frames"][:4])[None])[0].shape[-1]
        track = ticks(model, {"length": lengths, "frames": data["frames"]}, width)
    return equal_time_slots(track, lengths, SLOTS)


def vocabulary(train):
    config = ps.SPEC["pq"]
    args = {key: config[key] for key in ("blocks", "centers", "seed", "iterations")}
    return ProductVocabulary.fit(train, **args)


def dependencies():
    return {k: ps.committed(Path(k)) for k in DEPENDENCIES}


def record(arm, audio_sha):
    path = ps.ROOT / "slots" / arm / "inputs.json"
    meta = ps.checked(path, ps.digest(path))
    if (
        meta["arm"] != arm
        or meta["dependencies"] != dependencies()
        or meta["audio"] != audio_sha
    ):
        raise ValueError("Unexpected feature dependencies")
    return meta


def retrieve(meta, speaker, part, keys):
    path = location(meta["arm"], speaker, part)
    data = audio.load(path, meta["artifacts"][speaker][part]["values"])
    validate(data, keys)
    return data["values"]


def quantize(model, values, speaker, part, keys):
    ids = model.encode(values)
    output = model.decode(ids)
    path = ps.split_file("slots/pq/ids", speaker, part)
    sha = audio.publish(path, {"keys": keys, "codes": ids})
    return output, {"ids": sha, "bytes_per_row": ids[0].nbytes}


def produce(arm):
    stamp = ps.read("audio")
    audio_sha = ps.digest(ps.receipt("audio"))
    started = time.monotonic()
    manifest = {
        "arm": arm,
        "audio": audio_sha,
        "dependencies": dependencies(),
        "artifacts": {k: {} for k in ps.SPEAKERS},
    }
    if arm in CONFIG["models"]:
        import torch

        from scripts.v6_detroit_cache import restore

        torch.set_num_threads(1)
        model, manifest["encoder"] = restore(arm)
    if arm in ("pq", CONFIG["hybrid"]):
        ref = record("small", audio_sha)
        manifest["small"] = ref
    if arm == "pq":
        tables = {}
        manifest["vocabularies"] = {}
        for speaker in ps.SPEAKERS:
            keys = [x["key"] for x in ps.meta("waves", speaker, "train", stamp["files"])]
            table = vocabulary(retrieve(ref, speaker, "train", keys))
            path = ps.ROOT / "slots/pq" / (speaker + ".npz")
            manifest["vocabularies"][speaker] = audio.publish(path, table.state())
            tables[speaker] = table
    for speaker, part in ps.parts():
        data = audio.restore(speaker, part, stamp)
        keys = data["keys"]
        info = {}
        if arm in CONFIG["models"]:
            slots = encode(model, data)
        elif arm == "gain_silence":
            path = ps.split_file("control", speaker, part)
            stats = audio.load(path, stamp["inputs"][speaker][part]["control"])
            slots = control(stats, data)
        elif arm == CONFIG["hybrid"]:
            base = retrieve(ref, speaker, part, keys)
            slots = np.concatenate([base, direct("contour", data)], axis=-1)
        elif arm == "pq":
            base = retrieve(ref, speaker, part, keys)
            slots, info = quantize(tables[source(speaker, part)], base, speaker, part, keys)
        else:
            slots = direct(arm, data)
        result = {"keys": keys, "values": slots}
        validate(result, keys)
        info["values"] = audio.publish(location(arm, speaker, part), result)
        info["width"] = slots.shape[-1]
        manifest["artifacts"][speaker][part] = info
        print(arm, speaker, part, slots.shape, round(time.monotonic() - started, 1), flush=True)
    ps.write_json(ps.ROOT / "slots" / arm / "inputs.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arms", nargs="+", choices=ARMS)
    for feature in parser.parse_args().arms:
        produce(feature)
