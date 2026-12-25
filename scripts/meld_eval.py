import argparse
import csv
import json
import random
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

MELD = ROOT / "out/real/meld"
EMOTIONS = {"neutral": "neutral", "joy": "happy", "sadness": "sad", "anger": "angry", "fear": "fearful",
            "disgust": "disgusted", "surprise": "surprised"}
PER_EMOTION = 110
MIN_SECONDS = 1.0


def prepare(args):
    import soundfile as sf

    raw = MELD / "raw"
    audio_dir = MELD / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(raw / "test.tar.gz") as archive:
        for member in archive.getmembers():
            name = Path(member.name).name
            if member.isfile() and name.endswith(".flac") and "/" not in name and ".." not in name:
                target = audio_dir / name
                if not target.exists():
                    target.write_bytes(archive.extractfile(member).read())
    rows = []
    with open(raw / "test.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            path = audio_dir / f"dia{row['Dialogue_ID']}_utt{row['Utterance_ID']}.flac"
            if not path.exists():
                continue
            info = sf.info(path)
            seconds = info.frames / info.samplerate
            if seconds < MIN_SECONDS or seconds > 12:
                continue
            main = row["Speaker"] in {"Rachel", "Ross", "Monica", "Chandler", "Joey", "Phoebe"}
            rows.append({"voice": row["Speaker"] if main else "other", "emotion": EMOTIONS[row["Emotion"]],
                         "sentiment": row["Sentiment"], "text": row["Utterance"].replace("’", "'").replace("\u0092", "'"),
                         "file": str(path), "seconds": round(seconds, 2), "sentence": len(rows)})
    rng = random.Random(0)
    chosen = []
    for emotion in EMOTIONS.values():
        group = [r for r in rows if r["emotion"] == emotion]
        chosen += rng.sample(group, min(PER_EMOTION, len(group)))
    for index, row in enumerate(chosen):
        row["sentence"] = index
    (MELD / "manifest.json").write_text(json.dumps(chosen, indent=1))
    print(len(chosen), "clips;", {e: sum(r["emotion"] == e for r in chosen) for e in EMOTIONS.values()})


def capture(args):
    import mlx.core as mx
    from mlx_vlm.utils import prepare_inputs

    from omni_tone import Omni, ask_prompt, read_answer

    rows = json.loads((MELD / "manifest.json").read_text())
    emotions = list(EMOTIONS.values())
    ask = ask_prompt(emotions)
    omni = Omni(taps=True)
    audio_states, text_states = [], []
    started = time.time()
    for index, row in enumerate(rows, 1):
        heard = omni.listen(row["file"])
        audio_states.append(np.stack([heard["during"], heard["after"]]).astype(np.float16))
        inputs = prepare_inputs(omni.processor, prompts=omni.prompt(row["text"], None))
        omni.sink.frame, omni.sink.armed = {}, True
        logits = omni.model.thinker(inputs["input_ids"], mask=None)
        omni.sink.armed = False
        frame = omni.sink.frame
        stacked = mx.concatenate([frame["embed"], *(frame[i] for i in range(len(omni.layers)))], axis=0).astype(mx.float32)
        text_states.append(np.array(stacked[:, -1]).astype(np.float16))
        omni.sink.frame = {}
        row["asked_audio"] = read_answer(omni.generate(ask, row["file"], max_tokens=6), emotions)
        words_question = (f'Someone said: "{row["text"]}"\nWhich emotion is the speaker most likely feeling? '
                          "Answer with exactly one word from this list: " + ", ".join(emotions) + ".")
        row["asked_text"] = read_answer(omni.generate(words_question, max_tokens=6, system=None), emotions)
        if index % 50 == 0:
            print(f"{index}/{len(rows)} ({time.time() - started:.0f}s)", flush=True)
    out = MELD / "qwen3-omni"
    out.mkdir(exist_ok=True)
    np.save(out / "audio_states.npy", np.stack(audio_states))
    np.save(out / "text_states.npy", np.stack(text_states))
    (out / "clips.json").write_text(json.dumps(rows, indent=1))
    analyse(args)


def analyse(args):
    from probe_compare import logistic_accuracy

    out = MELD / "qwen3-omni"
    rows = json.loads((out / "clips.json").read_text())
    audio = np.load(out / "audio_states.npy").astype(np.float64)
    text = np.load(out / "text_states.npy").astype(np.float64)
    labels = np.array([r["emotion"] for r in rows])
    groups = np.array([r["voice"] for r in rows])
    report = {"clips": len(rows), "chance": 1 / len(set(labels)),
              "asked_with_audio": float(np.mean([r["asked_audio"] == r["emotion"] for r in rows])),
              "asked_with_transcript_only": float(np.mean([r["asked_text"] == r["emotion"] for r in rows])),
              "asked_audio_says_neutral": float(np.mean([r["asked_audio"] == "neutral" for r in rows])),
              "layers": {}}
    for layer in (8, 16, 24, 32, 40, 48):
        audio_after, words_after = audio[:, 1, layer], text[:, layer]
        report["layers"][layer - 1] = {
            "audio_prompt_reply_point": float(logistic_accuracy(audio_after, labels, groups).mean()),
            "audio_positions": float(logistic_accuracy(audio[:, 0, layer], labels, groups).mean()),
            "transcript_only_reply_point": float(logistic_accuracy(words_after, labels, groups).mean()),
            "transcript_plus_audio_positions": float(logistic_accuracy(np.hstack([words_after, audio[:, 0, layer]]), labels, groups).mean()),
        }
        print(layer - 1, report["layers"][layer - 1], flush=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "layers"}, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "capture", "analyse"])
    args = parser.parse_args()
    {"prepare": prepare, "capture": capture, "analyse": analyse}[args.mode](args)


if __name__ == "__main__":
    main()
