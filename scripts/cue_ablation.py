import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

CREMA = ROOT / "out/real/crema-d"
OUT = ROOT / "out/real/cue-ablation"
VARIANTS = ("original", "flat_pitch", "level_loudness", "flat_and_level")
TARGET_RMS = 0.05


def median_pitch(samples, rate):
    import parselmouth

    values = parselmouth.Sound(samples.astype(np.float64), sampling_frequency=rate).to_pitch(
        pitch_floor=75, pitch_ceiling=500).selected_array["frequency"]
    voiced = values[values > 0]
    return float(np.median(voiced)) if len(voiced) >= 5 else None


def flat_pitch(samples, rate, target):
    import parselmouth
    from parselmouth.praat import call

    sound = parselmouth.Sound(samples.astype(np.float64), sampling_frequency=rate)
    values = sound.to_pitch(pitch_floor=75, pitch_ceiling=500).selected_array["frequency"]
    voiced = values[values > 0]
    if len(voiced) < 5:
        return samples
    manipulation = call(sound, "To Manipulation", 0.01, 75, 500)
    tier = call(manipulation, "Extract pitch tier")
    call(tier, "Remove points between", 0, sound.xmax)
    call(tier, "Add point", sound.xmax / 2, target)
    call([tier, manipulation], "Replace pitch tier")
    return call(manipulation, "Get resynthesis (overlap-add)").values[0].astype(np.float32)


def level(samples):
    rms = float(np.sqrt(np.mean(samples ** 2))) + 1e-9
    return np.clip(samples * (TARGET_RMS / rms), -1, 1).astype(np.float32)


def prepare(args):
    import soundfile as sf

    split = json.loads((ROOT / "out/adaptive/split.json").read_text())["crema-d"]
    manifest = [c for c in json.loads((CREMA / "manifest.json").read_text()) if c["voice"] in split]
    rows = []
    neutral = {}
    for clip in manifest:
        if clip["emotion"] == "neutral":
            samples, rate = sf.read(clip["file"], dtype="float32")
            value = median_pitch(samples, rate)
            if value:
                neutral.setdefault(clip["voice"], []).append(value)
    targets = {voice: float(np.median(values)) for voice, values in neutral.items()}
    for clip in manifest:
        samples, rate = sf.read(clip["file"], dtype="float32")
        flat = flat_pitch(samples, rate, targets[clip["voice"]])
        versions = {"original": samples, "flat_pitch": flat, "level_loudness": level(samples), "flat_and_level": level(flat)}
        for variant, audio in versions.items():
            target = OUT / variant / Path(clip["file"]).name
            target.parent.mkdir(parents=True, exist_ok=True)
            sf.write(target, audio, rate)
            rows.append({**clip, "variant": variant, "file": str(target), "original_file": clip["file"]})
    (OUT / "manifest.json").write_text(json.dumps(rows, indent=1))
    print(len(rows), "clips")


def capture(args):
    from omni_forced_choice import variants as token_variants
    from omni_tone import Omni, ask_prompt

    rows = json.loads((OUT / "manifest.json").read_text())
    emotions = ["neutral", "happy", "sad", "angry", "fearful", "disgusted"]
    omni = Omni(taps=True)
    ask = ask_prompt(emotions)
    groups = [token_variants(omni.tokenizer, e) for e in emotions]
    flat = [t for g in groups for t in g]
    states, forced = [], []
    started = time.time()
    for index, row in enumerate(rows, 1):
        heard = omni.listen(row["file"])
        states.append(np.stack([heard["during"], heard["after"]]).astype(np.float16))
        probs = omni.listen(row["file"], text=ask, token_ids=flat)["chosen_probs"]
        offset, scores = 0, []
        for g in groups:
            scores.append(float(probs[offset:offset + len(g)].sum()))
            offset += len(g)
        forced.append(scores)
        if index % 100 == 0:
            print(f"{index}/{len(rows)} ({time.time() - started:.0f}s)", flush=True)
    np.save(OUT / "states.npy", np.stack(states))
    (OUT / "forced_choice.json").write_text(json.dumps({"emotions": emotions, "scores": forced}))


def analyse(args):
    from sklearn.linear_model import LogisticRegression

    rows = json.loads((OUT / "manifest.json").read_text())
    states = np.load(OUT / "states.npy").astype(np.float64)
    forced = json.loads((OUT / "forced_choice.json").read_text())
    crema = json.loads((CREMA / "manifest.json").read_text())
    train_index = [i for i, c in enumerate(crema) if c["voice"] not in {r["voice"] for r in rows}]
    residual = np.load(CREMA / "qwen3-omni" / "residual.npz")
    train_labels = np.array([crema[i]["emotion"] for i in train_index])
    labels = np.array([r["emotion"] for r in rows])
    variant = np.array([r["variant"] for r in rows])
    emotions = forced["emotions"]
    scores = np.log(np.array(forced["scores"]) + 1e-12)
    report = {"test_speakers": sorted({r["voice"] for r in rows}), "clips_per_variant": int((variant == "original").sum()),
              "chance": 1 / 6, "layers": {}}
    for layer in (8, 16, 24, 32, 40, 48):
        report["layers"][layer - 1] = {}
        for site_index, site in enumerate(("during", "after")):
            train = residual[site][train_index, layer].astype(np.float64)
            mean, scale = train.mean(axis=0), train.std(axis=0) + 1e-6
            model = LogisticRegression(C=0.05, max_iter=3000).fit((train - mean) / scale, train_labels)
            for name in VARIANTS:
                pick = variant == name
                predicted = model.predict((states[pick, site_index, layer] - mean) / scale)
                report["layers"][layer - 1][f"{site} {name}"] = float((predicted == labels[pick]).mean())
    report["forced_choice_raw"] = {name: float((np.array(emotions)[scores[variant == name].argmax(axis=1)] == labels[variant == name]).mean())
                                   for name in VARIANTS}
    report["forced_choice_says_neutral"] = {name: float((np.array(emotions)[scores[variant == name].argmax(axis=1)] == "neutral").mean())
                                            for name in VARIANTS}
    (OUT / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "capture", "analyse"])
    args = parser.parse_args()
    {"prepare": prepare, "capture": capture, "analyse": analyse}[args.mode](args)


if __name__ == "__main__":
    main()
