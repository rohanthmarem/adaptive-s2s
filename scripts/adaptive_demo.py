import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "out/adaptive/demo"
SCENES = ROOT / "out/duplex-scenes/turns"
SCENE_TEXT = {
    "callback": {1: "So, they called me back. About the job.", 2: "I just got off the phone with them."},
    "grades": {1: "I just checked my grade for that course. The one that decides if I stay in the program.", 2: "It's posted."},
    "dog": {1: "I had to put Biscuit down this morning. She was fourteen. The vet said it was time."},
    "offer": {1: "I just got off the phone. I got the robotics co-op. The one I really wanted!"},
    "package": {1: "This is the third time my package says delivered and it's not here. Three times in two weeks."},
    "results": {1: "The clinic called. They want me to come in tomorrow to go over my biopsy results, and they wouldn't tell me anything on the phone."},
}
DELIVERY_EMOTION = {"excited": "happy", "sad": "sad", "plain": "neutral", "frustrated": "angry", "anxious": "fearful"}
SPEAKER = "serena"


def clips():
    rows = []
    for path in sorted(SCENES.glob("*.wav")):
        scene, rest = path.stem.rsplit("_t", 1)
        name, delivery = scene.rsplit("_", 1) if scene.count("_") else (scene, "")
        if name == "tax" or name not in SCENE_TEXT:
            continue
        turn = int(rest)
        if turn in SCENE_TEXT[name]:
            rows.append({"set": "unseen sentences (synthetic scenes)", "file": str(path), "text": SCENE_TEXT[name][turn],
                         "emotion": DELIVERY_EMOTION[delivery], "voice": "scene", "scene": f"{name} t{turn}"})
    split = json.loads((ROOT / "out/adaptive/split.json").read_text())
    rng = random.Random(3)
    crema = json.loads((ROOT / "out/real/crema-d/manifest.json").read_text())
    speakers = split["crema-d"][:1] + split["crema-d"][3:4]
    for speaker in speakers:
        for sentence in (1, 3):
            for emotion in ("neutral", "happy", "sad", "angry"):
                clip = next(c for c in crema if c["voice"] == speaker and c["sentence"] == sentence and c["emotion"] == emotion)
                rows.append({"set": "held-out real speakers (CREMA-D)", **{k: clip[k] for k in ("file", "text", "emotion", "voice")},
                             "scene": f"actor {speaker}"})
    return rows


def replies(args):
    from omni_lora import load_adapted

    rows = clips()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "replies.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for name in args.models:
        omni = load_adapted(name, args.rank, args.scale)
        started = time.time()
        results[name] = [{**row, "reply": omni.generate("", row["file"], max_tokens=70)} for row in rows]
        print(f"{name}: {len(rows)} replies in {time.time() - started:.0f}s", flush=True)
        path.write_text(json.dumps(results, indent=1))
        del omni


def speak(args):
    import mlx.core as mx
    import soundfile as sf
    from mlx_audio.tts.utils import load_model

    from omni_lora import split_reply

    results = json.loads((OUT / "replies.json").read_text())
    model = load_model("mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit")
    for name, rows in results.items():
        folder = OUT / "audio" / name
        folder.mkdir(parents=True, exist_ok=True)
        for index, row in enumerate(rows):
            delivery, text = split_reply(row["reply"])
            instruct = f"Speak {delivery}." if delivery else "Speak naturally, in a friendly conversational tone."
            mx.random.seed(11 + index)
            audio = np.concatenate([np.array(chunk.audio) for chunk in model.generate(
                text=text, instruct=instruct, lang_code="english", voice=SPEAKER)])
            target = folder / f"{index:03d}.wav"
            sf.write(target, audio, model.sample_rate)
            row["speech"], row["instruct"], row["spoken_text"] = str(target), instruct, text
        print(f"spoke {len(rows)} replies for {name}", flush=True)
    (OUT / "replies.json").write_text(json.dumps(results, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["replies", "speak"])
    parser.add_argument("--models", nargs="+", default=["base", "tone-lora", "scrambled-lora"])
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--scale", type=float, default=10.0)
    args = parser.parse_args()
    replies(args) if args.mode == "replies" else speak(args)


if __name__ == "__main__":
    main()
