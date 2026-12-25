import argparse
import json
import logging
import os
import re
import sys
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

warnings.filterwarnings("ignore")
CALM = ("soft", "slow", "gentle", "calm", "quiet", "heavy", "concern", "low", "steady", "tender", "careful", "hushed", "sympath")
LIVELY = ("upbeat", "excit", "bright", "energ", "emphatic", "enthusias", "cheer", "lively", "playful", "bubbly", "animated", "fast")


def energy_class(delivery):
    text = delivery.lower()
    calm = sum(word in text for word in CALM)
    lively = sum(word in text for word in LIVELY)
    if calm > lively:
        return "calm"
    if lively > calm:
        return "lively"
    return "mixed"


def measure(path, words):
    import parselmouth

    audio, rate = sf.read(path, dtype="float32")
    audio = audio if audio.ndim == 1 else audio.mean(axis=1)
    pitch = parselmouth.Sound(audio.astype(np.float64), sampling_frequency=rate).to_pitch(pitch_floor=75, pitch_ceiling=500)
    f0 = pitch.selected_array["frequency"]
    voiced = f0[f0 > 0]
    frame = int(0.02 * rate)
    energy = np.sqrt(np.mean(audio[: len(audio) // frame * frame].reshape(-1, frame) ** 2, axis=1))
    active = np.flatnonzero(energy > 0.1 * energy.max())
    seconds = (active[-1] - active[0] + 1) * 0.02 if len(active) else len(audio) / rate
    return {"median_f0": float(np.median(voiced)) if len(voiced) else None,
            "pitch_spread_semitones": float(np.std(12 * np.log2(voiced / np.median(voiced)))) if len(voiced) > 5 else None,
            "loudness_db": float(20 * np.log10(np.sqrt(np.mean(audio ** 2)) + 1e-9)),
            "words_per_second": words / max(seconds, 0.3), "seconds": float(seconds)}


def emotion_model():
    from funasr import AutoModel
    from adaptive_s2s.asr import cached_model_path

    logging.disable(logging.CRITICAL)
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        return AutoModel(model=cached_model_path("emotion2vec/emotion2vec_plus_base"), hub="hf", disable_update=True,
                         disable_pbar=True, device="cpu")


def emotion_scores(model, path):
    import librosa

    audio, rate = sf.read(path, dtype="float32")
    audio = audio if audio.ndim == 1 else audio.mean(axis=1)
    audio = librosa.resample(audio, orig_sr=rate, target_sr=16000) if rate != 16000 else audio
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        result = model.generate(audio, granularity="utterance", extract_embedding=False, disable_pbar=True)[0]
    return {label.rsplit("/", 1)[-1]: float(s) for label, s in zip(result["labels"], result["scores"])}


def bootstrap_difference(a, b, draws=4000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.array(a, float), np.array(b, float)
    diffs = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean() for _ in range(draws)]
    return [float(a.mean() - b.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def run(args):
    from omni_lora import split_reply

    replies = json.loads(args.replies.read_text())
    model = emotion_model()
    rows = []
    for name, items in replies.items():
        for item in items:
            if not item.get("speech"):
                continue
            delivery, text = split_reply(item["reply"])
            row = {"model": name, "input_emotion": item["emotion"], "delivery": delivery, "energy_cue": energy_class(delivery) if delivery else "none",
                   "text": text, **measure(item["speech"], len(re.findall(r"[A-Za-z']+", text)))}
            row["output_emotion"] = emotion_scores(model, item["speech"])
            rows.append(row)
    out = args.replies.parent / "voice_check.json"
    out.write_text(json.dumps(rows, indent=1))
    summarise(rows, out.parent / "voice_check_summary.json")


def summarise(rows, out):
    report = {"clips": len(rows), "measures": "median pitch (Hz), loudness (dB RMS), speaking rate (words per second); emotion2vec on the output audio"}
    tone = [r for r in rows if r["model"] == "tone-lora"]
    calm, lively = [r for r in tone if r["energy_cue"] == "calm"], [r for r in tone if r["energy_cue"] == "lively"]
    if calm and lively:
        report["does the delivery cue change the voice (tone lora, calm cue minus lively cue)"] = {
            "n_calm": len(calm), "n_lively": len(lively),
            "words_per_second": bootstrap_difference([r["words_per_second"] for r in calm], [r["words_per_second"] for r in lively]),
            "median_pitch_hz": bootstrap_difference([r["median_f0"] for r in calm if r["median_f0"]], [r["median_f0"] for r in lively if r["median_f0"]]),
            "loudness_db": bootstrap_difference([r["loudness_db"] for r in calm], [r["loudness_db"] for r in lively]),
        }
    for name in sorted({r["model"] for r in rows}):
        group = [r for r in rows if r["model"] == name]
        sad, happy = [r for r in group if r["input_emotion"] == "sad"], [r for r in group if r["input_emotion"] == "happy"]
        if sad and happy:
            report[f"does the output voice follow the user's voice ({name}, sad input minus happy input)"] = {
                "n_sad": len(sad), "n_happy": len(happy),
                "words_per_second": bootstrap_difference([r["words_per_second"] for r in sad], [r["words_per_second"] for r in happy]),
                "median_pitch_hz": bootstrap_difference([r["median_f0"] for r in sad if r["median_f0"]], [r["median_f0"] for r in happy if r["median_f0"]]),
                "output_heard_as_sad_or_neutral_minus": [float(np.mean([max(r["output_emotion"], key=r["output_emotion"].get) in ("sad", "neutral") for r in sad])),
                                                        float(np.mean([max(r["output_emotion"], key=r["output_emotion"].get) in ("sad", "neutral") for r in happy]))],
            }
        report[f"{name}: output emotion2vec top labels"] = dict(sorted(
            {k: sum(max(r["output_emotion"], key=r["output_emotion"].get) == k for r in group) for k in
             {max(r["output_emotion"], key=r["output_emotion"].get) for r in group}}.items(), key=lambda kv: -kv[1]))
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replies", type=Path, default=ROOT / "out/adaptive/demo/replies.json")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
