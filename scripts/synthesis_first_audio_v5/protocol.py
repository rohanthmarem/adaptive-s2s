from __future__ import annotations

import csv
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

from inkling_duplex.interruption import ClipKey

from .clock import ARMS, GAP, RATE, REGIONS, STEP, Estimate, calls_for, estimate, spelling

ROOT = Path(__file__).resolve().parents[2]
STUDIES = ROOT / "experiments/synthesis"
HERE = STUDIES / "first_audio_v5"
PLAN = HERE / "spec.json"
SPEC = json.loads(PLAN.read_bytes())
SOURCE = SPEC["sources"]
SCOPE = SPEC["scope"]
ARCHIVE = ROOT / SOURCE["archive"]
SCHEDULE = STUDIES / "focus_native_protocol.json"
TABLE = STUDIES / "focus_native.csv"
SIGNALS = ARCHIVE / "signals.json"
PREDICTIONS = HERE / "predictions.jsonl"
SEAL = HERE / "seal.json"
PROXIES = HERE / "observations.jsonl"
CELLS = HERE / "cells.jsonl"
RESULT = HERE / "receipt.json"
JOB = HERE / "resources.json"
TEST = ROOT / "tests/test_synthesis_interruption_v5.py"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def write(path, obj):
    with path.open("xb") as stream:
        stream.write((json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n").encode())


def checked(path, expected):
    if fingerprint(path) != expected:
        raise ValueError(f"Input changed at {path.name}")


def rows(path):
    with path.open("rb") as stream:
        for line in stream:
            yield json.loads(line)


def code():
    paths = [
        *sorted(Path(__file__).parent.glob("*.py")), TEST, PLAN,
        ROOT / "tests/test_synthesis_interruption_v4.py",
        ROOT / "src/inkling_duplex/interruption.py",
        ROOT / "src/inkling_duplex/live.py",
        ROOT / "scripts/synthesis_fast/guard.py",
        ROOT / "scripts/synthesis_first_audio_v3/publication.py",
        ROOT / "src/adaptive_s2s/delivery_words.py",
        STUDIES / "first_audio_v3/design.json",
        STUDIES / "first_audio_v3/result.json",
        STUDIES / "first_audio_v4/receipt.json",
    ]
    return {str(path.resolve().relative_to(ROOT)): fingerprint(path) for path in paths}


def check_protocol():
    checked(SCHEDULE, SOURCE["native_spec"])
    checked(TABLE, SOURCE["native_table"])
    checked(SIGNALS, SOURCE["native_signals"])
    playback = SPEC["playback"]
    if (tuple(SPEC["prediction"]["arms"]) != ARMS or tuple(playback["regions"]) != REGIONS
            or playback["callback_samples"] != STEP or playback["rate"] != RATE):
        raise ValueError("Replay constants disagree with the registered plan")
    prior = json.loads((STUDIES / "first_audio_v4/receipt.json").read_bytes())
    if (any(len(prior["markers"][k]["cuts"]) != SCOPE["v4_markers_per_arm_retained"] for k in ("A", "B"))
            or prior["v3"]["totals"]["renders"] != 80 or not all(prior["gates"].values())):
        raise ValueError("Missing earlier controls")
    return {arm: panel["counts"] for arm, panel in prior["markers"].items()}


def wave(clip_id, sha, samples):
    import numpy as np
    import soundfile as sf

    if len(clip_id) != 20 or any(c not in "0123456789abcdef" for c in clip_id):
        raise ValueError("Wrong synthetic clip identifier")
    path = ARCHIVE / "clips" / (clip_id + ".wav")
    if path.is_symlink():
        raise ValueError("Expected a local synthetic clip")
    with sf.SoundFile(path) as stream:
        if stream.samplerate != RATE or stream.channels != 1 or stream.subtype != "FLOAT" or len(stream) != samples:
            raise ValueError("Unexpected archive format")
        signal = stream.read(dtype="float32")
    if digest(signal.tobytes()) != sha or not np.isfinite(signal).all() or not np.any(signal):
        raise ValueError("Invalid or changed PCM")
    signal.flags.writeable = False
    return signal


def gaps(signal):
    import numpy as np

    nonzero = np.flatnonzero(signal)
    return [(int(nonzero[i]) + 1, int(nonzero[i + 1])) for i in np.flatnonzero(np.diff(nonzero) > GAP)]


def replay_player(signal, trial, prefix):
    from inkling_duplex.live import Player

    player = Player()
    player.start_turn()
    player.enqueue(signal, trial.text)
    words = trial.text.split()
    played = hashlib.sha256()
    cut = None
    for start in range(0, len(signal), STEP):
        block = player.pull(STEP)
        stop = min(start + STEP, len(signal))
        played.update(block[:stop - start].tobytes())
        if stop == prefix:
            cut = played.hexdigest()
        legacy = round(len(words) * stop / len(signal))
        if player.spoken_text().split() != words[:legacy] or block[stop - start:].any():
            raise ValueError("Changed default history or queue tail")
    if (cut is None or player.active or player.cut().split() != words or player.pull(STEP).any()
            or played.hexdigest() != digest(signal.tobytes())):
        raise ValueError("Playback changed PCM or retained stale output")
    return dict(played_sha256=played.hexdigest(), pulled_prefix_sha256=cut)


def read_inputs():
    with TABLE.open() as stream:
        entries = list(csv.DictReader(stream))
    records = {(r["pair"], r["arm"]): r for r in entries}
    signals = json.loads(SIGNALS.read_bytes())
    by_id = {s["id"]: s for s in signals}
    if (len(entries) != SCOPE["published_rows"] or len(records) != len(entries) or len(signals) != len(records)
            or len(by_id) != len(records) or {s["id"] for s in entries} != set(by_id)):
        raise ValueError("Missing or repeated published calls")

    def record(pair, arm):
        row = records[pair, arm]
        source = by_id[row["id"]]
        filename = ARCHIVE / "records" / (row["id"] + ".json")
        payload = filename.read_bytes()
        item = json.loads(payload)
        if (item["pair"] != pair or item["arm"] != arm or item["status"] != row["status"]
                or item["pcm_sha256"] != row["pcm_sha256"] or any(item[k] != source[k] for k in source)):
            raise ValueError("The clip and its reference differ")
        return item, digest(payload)

    registered = json.loads(SCHEDULE.read_bytes())["design"]
    panel = registered["panels"]["held"]
    if (registered["speakers"] != SCOPE["voices"] or registered["speed_rotation"] != SCOPE["rotating_speeds"]
            or len(panel["sentences"]) != SCOPE["sentences"] or len(panel["arms"]) != SCOPE["published_arms"]):
        raise ValueError("Different sentence or voice panel")
    for i, sentence in enumerate(panel["sentences"]):
        for j, voice in enumerate(registered["speakers"]):
            pair = sentence["id"] + "-" + voice
            neutral, h0 = record(pair, "neutral")
            left, h1 = record(pair, "sham_a")
            right, h2 = record(pair, "sham_b")
            if any(arm[k] != neutral[k] for arm in (left, right) for k in ("pcm_sha256", "samples")):
                raise ValueError("Invalid zero-control PCM signature")
            for item in (left, right):
                wave(item["id"], item["pcm_sha256"], item["samples"])
            signal = wave(neutral["id"], neutral["pcm_sha256"], neutral["samples"])
            text = sentence["text"]
            if [spelling(t) for t in text.split()] != [spelling(w) for w in sentence["words"]]:
                raise ValueError("Original lexical occurrences changed")
            calls = calls_for(text, len(signal), gaps(signal))
            if left["words"] != right["words"]:
                predicted, status = {}, "witnesses_disagree"
            elif calls and any(w["calls"] != len(calls) for w in (left, right)):
                predicted, status = {}, "ambiguous_batches"
            else:
                predicted, status = estimate(calls, left["words"])
            reply = i * len(registered["speakers"]) + j
            trial = Estimate(text, len(signal), ClipKey(reply, 0, 0, 0), calls, predicted, status)
            speed = registered["speed_rotation"][(i + j) % len(registered["speed_rotation"])]
            prediction = trial.serialize()
            touching = [k for k, (a, b) in enumerate(zip(left["words"], left["words"][1:]))
                        if predicted and a["end"] == b["start"]]
            source_row = records[pair, "neutral"]
            if source_row["voice"] != voice or float(source_row["speed"]) != speed:
                raise ValueError("Changed voice or speed")
            yield prediction | replay_player(signal, trial, prediction["prefix"]) | dict(
                id=neutral["id"], pair=pair, sentence=sentence["id"], suite=sentence["suite"],
                voice=voice, speed=speed, pcm_sha256=neutral["pcm_sha256"], touching=touching,
                records=dict(neutral=h0, sham_a=h1, sham_b=h2),
            )


def seal():
    prior = check_protocol()
    predictions = list(read_inputs())
    if len(predictions) != SCOPE["renders"] or len({r["pair"] for r in predictions}) != len(predictions):
        raise ValueError("Missing or duplicated prediction")
    with PREDICTIONS.open("xb") as stream:
        for row in predictions:
            stream.write(encode(row))
    manifest = dict(
        code=code(), predictions=fingerprint(PREDICTIONS), rows=len(predictions),
        identical_witness_hashes=2 * len(predictions), prior_markers=prior,
        pcm_identity=digest(encode([r["pcm_sha256"] for r in predictions])),
        sealed_before_ctc=True, python=sys.version.split()[0],
        packages={k: version(k) for k in ("numpy", "soundfile", "soxr", "onnxruntime", "huggingface-hub")},
    )
    write(SEAL, manifest)
    print("Predictions sealed", fingerprint(SEAL), manifest["predictions"], flush=True)


def sealed():
    manifest = json.loads(SEAL.read_bytes())
    checked(PREDICTIONS, manifest["predictions"])
    if manifest["code"] != code():
        raise ValueError("Code or spec changed after sealing")
    return list(rows(PREDICTIONS))


if __name__ == "__main__":
    seal()
