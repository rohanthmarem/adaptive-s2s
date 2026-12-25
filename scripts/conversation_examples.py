import argparse
import itertools
import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import parselmouth
import soundfile as sf
import torch
from prepare_conversation import ANNOTATIONS, BASE

from adaptive_s2s.conversation_model import JOINT_MODEL, load_conversation
from adaptive_s2s.conversation_units import phrase_scores
from adaptive_s2s.delivery_model import RATE, pack_codes

MEETING = "EN2003a"
CHANNEL = "A"
PAIRS = ((137.50, 137.85, "."), (998.04, 998.38, "?"))


def clip_for_listening(values):
    amplified = values * 10 ** (30 / 20)
    if len(amplified) < 64 or not np.isfinite(amplified).all() or np.max(np.abs(amplified)) >= 1:
        raise ValueError("Excerpt would clip or is invalid")
    ramp = np.linspace(0, 1, 32)
    amplified[:32] *= ramp
    amplified[-32:] *= ramp[::-1]
    return amplified


def excerpt(directory, name, start, end):
    left, right = round(start * RATE), round(end * RATE)
    y, sr = sf.read(directory / "audio" / f"{name}.Mix-Headset.wav", start=left, stop=right)
    if sr != RATE or len(y) != right - left or y.ndim != 1:
        raise ValueError("Unexpected source audio")
    return y


@torch.inference_mode()
def run(args):
    torch.set_num_threads(3)
    args.out.mkdir(parents=True, exist_ok=True)
    row = next(r for r in json.loads((args.data / "manifest.json").read_text()) if r["meeting"] == MEETING)
    if row["split"] != "test":
        raise ValueError("Expected held-out example")
    with ZipFile(args.data / ANNOTATIONS) as archive:
        words = list(ElementTree.fromstring(archive.read(f"words/{MEETING}.{CHANNEL}.words.xml")))
    audio = load_conversation(args.model)
    features = torch.from_numpy(np.load(args.data / "wavlm" / f"{MEETING}.npy")).float()
    ids = pack_codes(audio.codec.encode(features)).tolist()
    scores = phrase_scores(audio, [{"ids": ids}], [], row["samples"] / RATE, [(s, e) for s, e, _ in PAIRS])
    clips, records = [], []
    for i, ((s, e, mark), pred) in enumerate(zip(PAIRS, scores, strict=True)):
        if not any(
            w.tag == "w"
            and (w.text or "").lower() == "okay"
            and float(w.get("starttime")) == s
            and float(w.get("endtime")) == e
            and p.get("punc") == "true"
            and p.text == mark
            for w, p in itertools.pairwise(words)
        ):
            raise ValueError("Missing or changed manual word and punctuation")
        y = excerpt(args.data, MEETING, s, e)
        pitch = parselmouth.Sound(y, RATE).to_pitch_ac(time_step=0.01, pitch_floor=65, pitch_ceiling=550)
        f0 = pitch.selected_array["frequency"]
        hz = [round(float(np.median(c))) for c in np.array_split(f0[f0 > 0], 3)]
        target = args.out / f"okay-{i}.wav"
        clip = clip_for_listening(y)
        sf.write(target, clip, RATE)
        clips.append(clip)
        records.append(
            {
                "word": "okay" + mark,
                "start": s,
                "end": e,
                "cue_score": pred["cue_scores"]["appeal"],
                "hz": hz,
                "pitch": [
                    [round(float(x), 4), round(float(y), 2)]
                    for x, y in zip(pitch.xs(), f0, strict=True)
                    if y > 0
                ],
            }
        )
    sf.write(args.out / "okay-pair.wav", np.concatenate([clips[0], np.zeros(RATE // 2), clips[1]]), RATE)
    sf.write(args.out / "in1005-87.04.wav", excerpt(args.data, "IN1005", 87.04, 97.28), RATE)
    result = {
        "meeting": MEETING,
        "channel": CHANNEL,
        "model_sha256": audio.fingerprint,
        "gain_db": 30,
        "fade_ms": 2,
        "pause_ms": 500,
        "examples": records,
    }
    (args.out / "okay.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for r in records:
        print(r["word"], r["start"], r["end"], r["hz"], r["cue_score"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, default=Path("out/conversation"))
    parser.add_argument("--model", type=Path, default=JOINT_MODEL)
    run(parser.parse_args())
