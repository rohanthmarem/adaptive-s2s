import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from omni_tone import ASK, EMOTIONS, Omni, read_answer

TEST_VOICES = ("ryan", "serena")
TARGETS = ("sad", "angry", "happy")
STEER_LAYERS = (3, 11, 23, 35)
STRENGTHS = (1.0, 2.0, 4.0)
PATCH_LAYERS = (0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 47)
REPLY_TOKENS = 40
TOP = 50


def add_to_audio(vector):
    def edit(out, positions):
        start, stop = int(positions[0]), int(positions[-1]) + 1
        shift = mx.array(vector.astype(np.float32)).astype(out.dtype)
        return mx.concatenate([out[:, :start], out[:, start:stop] + shift, out[:, stop:]], axis=1)
    return edit


def replace_last(vector):
    def edit(out, positions):
        donor = mx.array(vector.astype(np.float32)).astype(out.dtype)[None, None, :]
        return mx.concatenate([out[:, :-1], donor], axis=1)
    return edit


class Directions:
    def __init__(self, root):
        clips = json.loads((root / "clips.json").read_text())
        residual = np.load(root / "residual.npz")
        self.during = residual["during"].astype(np.float32)
        self.after = residual["after"].astype(np.float32)
        self.emotions = np.array([c["emotion"] for c in clips])
        self.voices = np.array([c["voice"] for c in clips])
        self.clips = clips

    def mean_difference(self, layer, emotion, held_out_voice):
        train = self.voices != held_out_voice
        index = layer + 1
        return (self.during[train & (self.emotions == emotion), index].mean(axis=0)
                - self.during[train & (self.emotions == "neutral"), index].mean(axis=0))

    def random_like(self, layer, held_out_voice, seed):
        reference = self.mean_difference(layer, "sad", held_out_voice)
        noise = np.random.default_rng(seed).normal(size=reference.shape).astype(np.float32)
        return noise / np.linalg.norm(noise) * np.linalg.norm(reference)

    def reply_point_probe(self, held_out_voice, layer=-1):
        from sklearn.linear_model import LogisticRegression

        train = self.voices != held_out_voice
        features = self.after[train, layer].astype(np.float64)
        mean, scale = features.mean(axis=0), features.std(axis=0) + 1e-6
        model = LogisticRegression(C=0.05, max_iter=3000).fit((features - mean) / scale, self.emotions[train])
        return lambda state: str(model.predict(((state.astype(np.float64) - mean) / scale)[None, :])[0])


def conditions(directions, voice):
    yield {"kind": "baseline", "emotion": None, "layer": None, "strength": 0.0}, {}
    for layer in STEER_LAYERS:
        for strength in STRENGTHS:
            for emotion in TARGETS:
                vector = directions.mean_difference(layer, emotion, voice) * strength
                yield {"kind": "steer", "emotion": emotion, "layer": layer, "strength": strength}, {layer: add_to_audio(vector)}
            vector = directions.random_like(layer, voice, seed=layer) * strength
            yield {"kind": "random", "emotion": None, "layer": layer, "strength": strength}, {layer: add_to_audio(vector)}


def measure(omni, clip, probe, edits, ask_edits=None, with_reply=True):
    heard = omni.listen(clip, edits=edits)
    asked = omni.generate(ASK, clip, max_tokens=6, edits=ask_edits if ask_edits is not None else edits)
    reply = omni.generate("", clip, max_tokens=REPLY_TOKENS, edits=edits) if with_reply else None
    return {"asked": read_answer(asked), "asked_raw": asked, "reply": reply, "probe": probe(heard["after"][-1]),
            "top_ids": heard["top_ids"][:TOP].tolist(), "top_probs": heard["top_probs"][:TOP].round(6).tolist()}


def run(args):
    directions = Directions(args.root)
    omni = Omni(args.repo)
    out = args.root / "steer"
    out.mkdir(parents=True, exist_ok=True)
    rows = open(out / "results.jsonl", "a" if args.resume else "w")
    done = set()
    if args.resume:
        for line in (out / "results.jsonl").read_text().splitlines():
            r = json.loads(line)
            done.add((r["kind"], r["emotion"], r["layer"], r["strength"], r["clip"]))
    started = time.time()
    count = 0
    bases = [i for i, c in enumerate(directions.clips) if c["voice"] in TEST_VOICES and c["emotion"] == "neutral"]
    if args.limit:
        bases = bases[: args.limit]
    for base in bases:
        clip = directions.clips[base]
        voice = clip["voice"]
        probe = directions.reply_point_probe(voice)
        if "steer" in args.parts:
            for spec, edits in conditions(directions, voice):
                key = (spec["kind"], spec["emotion"], spec["layer"], spec["strength"], base)
                if key in done:
                    continue
                result = measure(omni, clip["file"], probe, edits)
                rows.write(json.dumps({**spec, "clip": base, "voice": voice, "sentence": clip["sentence"], **result}) + "\n")
                rows.flush()
                count += 1
        if "patch" in args.parts:
            for emotion in TARGETS:
                donor_index = next(i for i, c in enumerate(directions.clips)
                                   if c["voice"] == voice and c["sentence"] == clip["sentence"] and c["emotion"] == emotion)
                donor_file = directions.clips[donor_index]["file"]
                plain = omni.listen(donor_file)["after"]
                asked = omni.listen(donor_file, text=ASK)["after"]
                for layer in PATCH_LAYERS:
                    key = ("patch", emotion, layer, 1.0, base)
                    if key in done:
                        continue
                    result = measure(omni, clip["file"], probe, {layer: replace_last(plain[layer + 1])},
                                     ask_edits={layer: replace_last(asked[layer + 1])}, with_reply=True)
                    rows.write(json.dumps({"kind": "patch", "emotion": emotion, "layer": layer, "strength": 1.0,
                                           "clip": base, "donor": donor_index, "voice": voice,
                                           "sentence": clip["sentence"], **result}) + "\n")
                    rows.flush()
                    count += 1
        print(f"base clip {base} done; {count} runs in {time.time() - started:.0f}s", flush=True)
    rows.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT / "out/emotions/qwen3-omni")
    parser.add_argument("--repo", default="mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit")
    parser.add_argument("--parts", nargs="+", default=["steer", "patch"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
