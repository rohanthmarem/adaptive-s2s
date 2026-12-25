import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import rustymimi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from moshi_dialogue import FRAME, SAMPLE_RATE, TEXT_PAD, TEXT_WORD_START, load_turn
from moshi_tone_probe import LEAD_S, TAIL_S, Listener
from omni_steer import TARGETS, TEST_VOICES, Directions

STEER_LAYERS = (3, 10, 20, 31)
STRENGTHS = (2.0, 4.0)
PATCH_LAYERS = (0, 8, 16, 24, 31)
FREE_S = 4.0
CLIPS_PER_VOICE = 5
TOP = 50


class Edit(nn.Module):
    def __init__(self, inner, slot, control):
        super().__init__()
        self.inner = inner
        self.slot = slot
        object.__setattr__(self, "control", control)

    def __call__(self, xs, *args, **kwargs):
        out = self.inner(xs, *args, **kwargs)
        return self.control.apply(self.slot, out)


class Control:
    def __init__(self):
        self.frame = 0
        self.add = {}
        self.window = (0, 0)
        self.replace = {}

    def apply(self, slot, out):
        if slot in self.add and self.window[0] <= self.frame < self.window[1]:
            return out + mx.array(self.add[slot]).astype(out.dtype)[None, None, :]
        if slot in self.replace and self.frame in self.replace[slot]:
            return mx.array(self.replace[slot][self.frame]).astype(out.dtype)[None, None, :]
        return out


class Speaker:
    def __init__(self, repo):
        self.listener = Listener(repo)
        self.control = Control()
        layers = self.listener.moshi.model.transformer.layers
        for index in range(len(layers)):
            layers[index] = Edit(layers[index], index, self.control)

    def run(self, audio, seed=0):
        from moshi_mlx import models, utils

        listener = self.listener
        model = listener.moshi.model
        mx.random.seed(seed)
        model.warmup()
        codec = rustymimi.Tokenizer(listener.moshi.mimi, num_codebooks=8)
        lead = np.zeros(int(LEAD_S * SAMPLE_RATE), dtype=np.float32)
        tail = np.zeros(int(TAIL_S * SAMPLE_RATE), dtype=np.float32)
        free = np.zeros(int(FREE_S * SAMPLE_RATE), dtype=np.float32)
        held = np.concatenate([lead, audio, tail])
        held = np.pad(held, (0, (-len(held)) % FRAME))
        frames = np.concatenate([held, free]).reshape(-1, FRAME)
        held_frames = len(held) // FRAME
        lead_frames = len(lead) // FRAME
        speech = (lead_frames, lead_frames + int(np.ceil(len(audio) / FRAME)))
        silence = listener.silence_codes
        state = {"frame": 0}

        def quiet_text(tokens):
            if state["frame"] < held_frames:
                tokens[:] = TEXT_PAD

        def quiet_audio(tokens):
            if state["frame"] < held_frames:
                for codebook in range(tokens.shape[1]):
                    tokens[:, codebook, 0] = int(silence[codebook])

        gen = models.LmGen(model=model, max_steps=len(frames) + 5, text_sampler=utils.Sampler(top_k=25),
                           audio_sampler=utils.Sampler(top_k=250), check=False,
                           on_text_hook=quiet_text, on_audio_hook=quiet_audio)
        states, probs, words = [], [], []
        for index, frame in enumerate(frames):
            state["frame"] = index
            self.control.frame = index
            user = mx.array(codec.encode_step(frame[None, None, :])).transpose(0, 2, 1)[:, :, :8]
            token = gen.step(user[0])[0].item()
            hidden, frame_probs = listener.sink.take(listener.layers)
            states.append(hidden[:, :].astype(np.float32))
            probs.append(frame_probs)
            if index >= held_frames and token not in (TEXT_PAD, TEXT_WORD_START):
                words.append(listener.moshi.tokenizer.id_to_piece(token).replace("▁", " "))
        states = np.stack(states)
        return {"states": states, "probs": np.stack(probs), "speech": speech, "held": held_frames,
                "reply": "".join(words).strip()}


def tail_probs(result):
    mean = result["probs"][result["speech"][1]:result["held"]].mean(axis=0)
    top = np.argsort(mean)[::-1][:TOP]
    return top.tolist(), mean[top].round(6).tolist()


def run(args):
    directions = Directions(args.moshi)
    speaker = Speaker(args.repo)
    out = args.moshi / "steer"
    out.mkdir(parents=True, exist_ok=True)
    rows = open(out / "results.jsonl", "a" if args.resume else "w")
    done = set()
    if args.resume:
        for line in (out / "results.jsonl").read_text().splitlines():
            r = json.loads(line)
            done.add((r["kind"], r["emotion"], r["layer"], r["strength"], r["clip"]))
    bases = []
    for voice in TEST_VOICES:
        bases += [i for i, c in enumerate(directions.clips) if c["voice"] == voice and c["emotion"] == "neutral"][:CLIPS_PER_VOICE]
    if args.limit:
        bases = bases[: args.limit]
    started, count = time.time(), 0
    control = speaker.control
    probes = {voice: directions.reply_point_probe(voice) for voice in TEST_VOICES}

    def measure(base, spec, extra=None):
        clip = directions.clips[base]
        result = speaker.run(load_turn(clip["file"]))
        control.add, control.replace = {}, {}
        reply_state = result["states"][result["speech"][1]:result["held"], -1].mean(axis=0)
        probe = probes[clip["voice"]](reply_state)
        top_ids, top_probs = tail_probs(result)
        return {**spec, **(extra or {}), "clip": base, "voice": clip["voice"], "sentence": clip["sentence"],
                "asked": "", "reply": result["reply"], "probe": probe, "top_ids": top_ids, "top_probs": top_probs}

    for base in bases:
        clip = directions.clips[base]
        voice = clip["voice"]
        audio = load_turn(clip["file"])
        lead_frames = int(LEAD_S * SAMPLE_RATE) // FRAME
        window = (lead_frames, lead_frames + int(np.ceil(len(audio) / FRAME)))
        specs = []
        if "steer" in args.parts:
            specs.append(({"kind": "baseline", "emotion": None, "layer": None, "strength": 0.0}, {}))
            for layer in STEER_LAYERS:
                for strength in STRENGTHS:
                    for emotion in TARGETS:
                        specs.append(({"kind": "steer", "emotion": emotion, "layer": layer, "strength": strength},
                                      {layer: directions.mean_difference(layer, emotion, voice) * strength}))
                    specs.append(({"kind": "random", "emotion": None, "layer": layer, "strength": strength},
                                  {layer: directions.random_like(layer, voice, seed=layer) * strength}))
        for spec, add in specs:
            if (spec["kind"], spec["emotion"], spec["layer"], spec["strength"], base) in done:
                continue
            control.add, control.window = add, window
            rows.write(json.dumps(measure(base, spec)) + "\n")
            rows.flush()
            count += 1
        if "patch" in args.parts:
            for emotion in TARGETS:
                donor = next(i for i, c in enumerate(directions.clips)
                             if c["voice"] == voice and c["sentence"] == clip["sentence"] and c["emotion"] == emotion)
                control.add, control.replace = {}, {}
                donor_run = speaker.run(load_turn(directions.clips[donor]["file"]))
                donor_tail = donor_run["states"][donor_run["speech"][1]:donor_run["held"]]
                base_held = window[1] + int(TAIL_S * SAMPLE_RATE) // FRAME
                for layer in PATCH_LAYERS:
                    spec = {"kind": "patch", "emotion": emotion, "layer": layer, "strength": 1.0}
                    if (spec["kind"], emotion, layer, 1.0, base) in done:
                        continue
                    frames = range(window[1], min(base_held, window[1] + len(donor_tail)))
                    control.replace = {layer: {f: donor_tail[f - window[1], layer + 1] for f in frames}}
                    control.add = {}
                    rows.write(json.dumps(measure(base, spec, {"donor": donor})) + "\n")
                    rows.flush()
                    count += 1
        print(f"base clip {base} done; {count} runs in {time.time() - started:.0f}s", flush=True)
    rows.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--moshi", type=Path, default=ROOT / "out/emotions/moshi")
    parser.add_argument("--repo", default="kyutai/moshiko-mlx-q8")
    parser.add_argument("--parts", nargs="+", default=["steer", "patch"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
