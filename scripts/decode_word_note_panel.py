from __future__ import annotations

import argparse
import hashlib
import json
import wave
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

from spoken_reasoning import ASR_REVISION, ASR_WEIGHTS, digest, encode, sha, write_json
from v6_alignment_data import AMI, SR, select_turn, verify

DIR = Path("experiments/decode/note_alignment")
PLAN = DIR / "protocol.json"
SOURCES = DIR / "sources.json"
SEAL = DIR / "implementation.json"
EVIDENCE = Path("experiments/encoder_v6")
DATA = Path("out/encoder_v6")
PRIOR = DATA / "alignment/clips.json"
IVIE = DATA / "ivie"
BASE = EVIDENCE / "note_delivery.json"
FOCUS = DATA / "libri_prom/profiles/gamma232"
EVENTS = DATA / "continuous/heads/event_head.json"
ENCODER = DATA / "gamma232"
GAMMA = DATA / "alignment/fit_gamma232/ami.npz"


def read(path):
    return json.loads(path.read_bytes())


SPEC = read(PLAN)
SEED = SPEC["seed"]
ARMS = tuple(SPEC["arms"][key] for key in ("baseline", "primary", "secondary"))


def signature(value):
    return sha(encode(value).encode())


def independent(rows, excluded):
    stop = 0
    for row in sorted(rows, key=lambda r: (r["stop"], r["start"], r["id"])):
        if row["start"] < stop or any(row["start"] < b and row["stop"] > a for a, b in excluded):
            continue
        yield row
        stop = row["stop"]


def select():
    meetings = read(AMI / "manifest.json")
    verify(meetings)
    prior = defaultdict(list)
    for old in read(PRIOR)["rows"]:
        if old["split"] == "validation":
            prior[old["meeting"]].append((old["start"], old["stop"]))
    if sum(map(len, prior.values())) != 120:
        raise ValueError("Unexpected alignment selection size")
    pool = defaultdict(list)
    for meeting in meetings:
        if meeting["split"] != "validation":
            continue
        key, team = meeting["meeting"], meeting["team"]
        items = []
        with (AMI / f"turns/{key}.jsonl").open() as stream:
            for index, line in enumerate(stream):
                turn = json.loads(line)
                if (
                    turn["team"] != team
                    or turn["split"] != "validation"
                    or turn["global_speaker"] != meeting["speakers"][turn["speaker"]]
                ):
                    raise ValueError("Cross-split AMI turn")
                words = select_turn(turn, meeting["duration_s"])
                if words:
                    items.append(
                        {"id": f"{key}-{index}", "kind": "ami", "team": team, "meeting": key, **words}
                    )
        pool[team].extend(independent(items, prior[key]))
    if len(pool) != SPEC["ami"]["reused_teams"]:
        raise ValueError("Changed AMI teams")
    cap = SPEC["ami"]["max_per_team"]
    return [
        row
        for key in sorted(pool)
        for row in sorted(pool[key], key=lambda r: signature([SEED, r["id"]]))[:cap]
    ]


def pcm_digest(rows):
    hasher = hashlib.sha256()
    for row in rows:
        with wave.open(str(AMI / f"audio_samples/{row['meeting']}.Mix-Headset.wav")) as stream:
            channels = stream.getnchannels()
            if channels not in (1, 2) or (stream.getsampwidth(), stream.getframerate()) != (2, SR):
                raise ValueError("Expected AMI PCM16 at 16 kHz")
            size = row["stop"] - row["start"]
            stream.setpos(row["start"])
            samples = stream.readframes(size)
            if len(samples) != size * channels * 2:
                raise ValueError("Truncated AMI clip")
            hasher.update(bytes([channels]))
            hasher.update(samples)
    return hasher.hexdigest()


def file_pins():
    runtime = [
        "asr",
        "note_asr",
        "types",
        "note_codec",
        "note_highlights",
        "word_focus",
        "event_stream",
        "delivery_words",
        "tick_alignment",
        "affect_runtime",
        "overlap_encoder",
        "event_evidence",
        "acoustic_tokens",
        "focus_cue",
        "causal_prosody",
    ]
    scripts = [
        "v6_event_note",
        "v6_note_alignment",
        "v6_alignment_data",
        "v6_ivie",
        "benchmark_policy_check_asr",
        "spoken_reasoning_numbers",
        "v6_focus_release",
    ]
    previous = [
        "alignment_protocol",
        "ivie_protocol",
        "ivie_source",
        "ivie_gamma232",
        "gamma232_focus",
        "gamma232_alignment",
        "note_delivery_protocol",
        "note_delivery",
    ]
    paths = [
        PLAN,
        PRIOR,
        AMI / "manifest.json",
        GAMMA,
        ENCODER / "ticks.onnx",
        ENCODER / "readout.pt",
        EVENTS,
        EVENTS.with_name("small_temporal.pt"),
        IVIE / "emphasis_clocks.json",
        IVIE / "emphasis_clocks.npz",
        *(
            FOCUS / name
            for name in ("focus.npz", "timing.npz", "calibration.json", "expanded.json", "conservative.json")
        ),
        *(Path("src/adaptive_s2s") / (name + ".py") for name in runtime),
        *(Path("scripts") / (name + ".py") for name in scripts),
        *(EVIDENCE / (name + ".json") for name in previous),
    ]
    return {str(path): digest(path) for path in paths}


def sources():
    from benchmark_policy_check_asr import REVISION, VOCAB, WEIGHTS

    files = file_pins()
    baseline = read(BASE)["clocks"]["bounded_whisper_base.en"]["recordings"]
    align = read(EVIDENCE / "gamma232_alignment.json")
    clock = read(IVIE / "emphasis_clocks.json")
    keys = clock["inputs"]["keys"]
    if (
        keys != sorted(baseline)
        or len(keys) != 13
        or len({k[0] for k in keys}) != 7
        or clock["sha"] != files[str(IVIE / "emphasis_clocks.npz")]
        or clock["sha"] != read(EVIDENCE / "ivie_gamma232.json")["timings"]
        or clock["inputs"]["recognizer"] != WEIGHTS
        or clock["inputs"]["vocabulary"] != VOCAB
        or align["identity"]["selection"] != files[str(PRIOR)]
        or align["selected"] != "ami"
        or align["systems"]["ami"]["sha"] != files[str(GAMMA)]
        or align["identity"]["graph"] != files[str(ENCODER / "ticks.onnx")]
    ):
        raise ValueError("Incomplete or incompatible original clocks")
    ivie = read(EVIDENCE / "ivie_source.json")["items"]
    for key in keys:
        for folder, ext, field in (("audio", "wav", "audio"), ("labels", "pms", "pms")):
            if digest(IVIE / f"{folder}/{key}.{ext}") != ivie[key][field]:
                raise ValueError("Changed IViE input")
    rows = select()
    return {
        "sources": files,
        "whisper": {"revision": ASR_REVISION, "model": ASR_WEIGHTS},
        "wav2vec2": {"revision": REVISION, "model": WEIGHTS, "vocab": VOCAB},
        "versions": {
            name: version(name)
            for name in ("numpy", "faster-whisper", "ctranslate2", "torch", "onnxruntime", "soundfile")
        },
        "ami": {
            "teams": dict(Counter(row["team"] for row in rows)),
            "turns": len(rows),
            "words": sum(len(row["words"]) for row in rows),
            "samples": sum(row["stop"] - row["start"] for row in rows),
            "selection": signature(rows),
            "pcm16": pcm_digest(rows),
        },
        "ivie": {"keys": keys, "source": signature({k: ivie[k] for k in keys})},
    }


def implementation():
    paths = sorted(Path("scripts").glob("decode_word_note*.py")) + sorted(
        Path("tests").glob("test_decode_word_note*.py")
    )
    helpers = [
        "decode_note_order",
        "decode_note_process_study",
        "decode_note_study",
        "decode_whisper_study",
        "guard_spoken_reasoning",
        "policy_check_data",
        "spoken_reasoning",
        "synthesis_focus_guard",
        "synthesis_focus_slot",
        "v6_cache",
        "v6_focus_align",
        "v6_focus_source",
        "v6_libri_data",
        "v6_libri_features",
        "v6_libri_score",
        "v6_listener_calibrate",
        "v6_listener_focus",
    ]
    runtime = [
        "acoustic",
        "affect_onnx",
        "causal_frontend",
        "continuous_events",
        "delivery_model",
        "segmented_tone",
        "speaker_change",
        "streaming_affect",
    ]
    paths.extend(Path("scripts") / (name + ".py") for name in helpers)
    paths.extend(Path("src/adaptive_s2s") / (name + ".py") for name in runtime)
    return {
        "protocol": digest(PLAN),
        "data": digest(SOURCES),
        "code": {str(path): digest(path) for path in paths},
    }


def freeze(path, data):
    if path.exists():
        raise FileExistsError(path)
    write_json(path, data)
    print(path, digest(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["sources", "seal", "check"])
    args = parser.parse_args()
    if args.action == "sources":
        freeze(SOURCES, sources())
    elif args.action == "seal":
        if sources() != read(SOURCES):
            raise ValueError("Changed source after freezing")
        freeze(SEAL, implementation())
    elif implementation() != read(SEAL) or sources() != read(SOURCES):
        raise ValueError("Registration mismatch")
    else:
        print("verified", digest(SEAL))
