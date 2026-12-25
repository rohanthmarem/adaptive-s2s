import argparse
import json
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

REPO = "mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit"
EMOTIONS = ["neutral", "happy", "sad", "angry", "anxious", "surprised", "disgusted", "bored", "sarcastic", "amused",
            "tender", "contemptuous"]


def ask_prompt(emotions):
    return ("Which emotion do you hear in the speaker's voice? Answer with exactly one word from this list: "
            + ", ".join(emotions) + ".")


def words_only_prompt(text, emotions):
    return (f'Someone said: "{text}"\nWhich emotion is the speaker most likely feeling? '
            "Answer with exactly one word from this list: " + ", ".join(emotions) + ".")


def judge_prompt(reply, emotions):
    return ("Someone said something out loud and got the reply below. You cannot hear them; judge only from the reply. "
            "Which emotion was the speaker most likely expressing? Answer with exactly one word from this list: "
            + ", ".join(emotions) + ".\n\nReply: " + reply)


ASK = ask_prompt(EMOTIONS)
CALL = ("You are a friendly voice assistant on a phone call. The audio is the user speaking to you. "
        "Reply to them directly and briefly, the way you would out loud.")
TOP_TOKENS = 200
REPLY_TOKENS = 80


class LayerTap(nn.Module):
    def __init__(self, inner, slot, sink):
        super().__init__()
        self.inner = inner
        self.slot = slot
        object.__setattr__(self, "sink", sink)
        object.__setattr__(self, "self_attn", inner.self_attn)

    def __call__(self, x, *args, **kwargs):
        if self.slot == 0:
            self.sink.record("embed", x)
        out = self.inner(x, *args, **kwargs)
        if self.slot in self.sink.edits and out.shape[1] > 1:
            out = self.sink.edits[self.slot](out, self.sink.positions)
        self.sink.record(self.slot, out)
        return out


class RouterTap(nn.Module):
    def __init__(self, inner, slot, sink):
        super().__init__()
        self.inner = inner
        self.slot = slot
        object.__setattr__(self, "sink", sink)

    def __call__(self, x):
        logits = self.inner(x)
        self.sink.record(("router", self.slot), mx.softmax(logits.astype(mx.float32), axis=-1))
        return logits


class Sink:
    def __init__(self):
        self.armed = False
        self.frame = {}
        self.edits = {}
        self.positions = None

    def record(self, slot, value):
        if self.armed and value.shape[1] > 1:
            self.frame[slot] = value


def read_answer(text, emotions=EMOTIONS):
    words = re.findall(r"[a-z]+", text.lower())
    return next((w for w in words if w in emotions), words[0] if words else "")


def manifest_emotions(manifest):
    found = list(dict.fromkeys(c["emotion"] for c in manifest))
    return EMOTIONS if set(found) == set(EMOTIONS) else found


class Omni:
    def __init__(self, repo=REPO, taps=True):
        from mlx_vlm import load

        self.model, self.processor = load(repo)
        if getattr(self.model, "has_talker", False):
            self.model.disable_talker()
        self.sink = Sink()
        language = self.model.thinker.language_model
        self.layers = language.model.layers
        self.experts = 0
        if taps:
            for index, layer in enumerate(self.layers):
                if hasattr(layer.mlp, "gate"):
                    layer.mlp.gate = RouterTap(layer.mlp.gate, index, self.sink)
                    self.experts = layer.mlp.num_experts
                self.layers[index] = LayerTap(layer, index, self.sink)
        self.audio_token = self.model.config.thinker_config.audio_token_id
        self.tokenizer = self.processor.tokenizer

    def prompt(self, text, audio, system=CALL):
        from mlx_vlm.prompt_utils import apply_chat_template

        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
        return apply_chat_template(self.processor, self.model.config, messages, num_audios=1 if audio else 0)

    def audio_positions(self, text, audio, system=CALL):
        from mlx_vlm.utils import prepare_inputs

        inputs = prepare_inputs(self.processor, audio=[audio], prompts=self.prompt(text, audio, system))
        return inputs, np.flatnonzero(np.array(inputs["input_ids"][0]) == self.audio_token)

    def generate(self, text, audio=None, max_tokens=REPLY_TOKENS, system=CALL, edits=None, temperature=0.0):
        from mlx_vlm import generate

        self.sink.edits = edits or {}
        if self.sink.edits:
            self.sink.positions = self.audio_positions(text, audio, system)[1]
        try:
            result = generate(self.model, self.processor, self.prompt(text, audio, system), audio=[audio] if audio else None,
                              max_tokens=max_tokens, temperature=temperature, verbose=False)
        finally:
            self.sink.edits = {}
        return result.text.strip()

    def listen(self, audio, text="", edits=None, token_ids=None, system=CALL):
        inputs, positions = self.audio_positions(text, audio, system)
        input_ids = inputs["input_ids"]
        extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask", "pixel_values")}
        self.sink.frame = {}
        self.sink.edits = edits or {}
        self.sink.positions = positions
        self.sink.armed = True
        try:
            logits = self.model.thinker(input_ids, mask=None, **extra)
        finally:
            self.sink.armed = False
            self.sink.edits = {}
        logits = getattr(logits, "logits", logits)
        frame = self.sink.frame
        if "embed" not in frame:
            raise RuntimeError("Omni.listen reads layer states, so the model must be loaded with taps=True")
        stacked = mx.concatenate([frame["embed"], *(frame[i] for i in range(len(self.layers)))], axis=0).astype(mx.float32)
        during = stacked[:, positions[0]:positions[-1] + 1].mean(axis=1)
        after = stacked[:, -1]
        routers = None
        if self.experts:
            routers = mx.stack([frame[("router", i)][0, positions[0]:positions[-1] + 1].mean(axis=0)
                                for i in range(len(self.layers)) if ("router", i) in frame])
        probs = mx.softmax(logits[0, -1].astype(mx.float32))
        mx.eval(during, after, probs, *( [routers] if routers is not None else []))
        probs = np.array(probs)
        top = np.argsort(probs)[::-1][:TOP_TOKENS]
        self.sink.frame = {}
        chosen = None if token_ids is None else probs[np.asarray(token_ids)].astype(np.float64)
        return {"chosen_probs": chosen, "during": np.array(during), "after": np.array(after),
                "routers": None if routers is None else np.array(routers),
                "top_ids": top.astype(np.int32), "top_probs": probs[top].astype(np.float32),
                "audio_tokens": int(len(positions))}


def capture(args):
    manifest = json.loads((args.root / "manifest.json").read_text())
    if args.limit:
        manifest = manifest[: args.limit]
    out = args.root / args.model
    out.mkdir(parents=True, exist_ok=True)
    emotions = manifest_emotions(manifest)
    ask = ask_prompt(emotions)
    omni = Omni(args.repo)
    during, after, routers, top_ids, top_probs, rows = [], [], [], [], [], []
    started = time.time()
    for index, clip in enumerate(manifest, 1):
        heard = omni.listen(clip["file"])
        during.append(heard["during"].astype(np.float16))
        after.append(heard["after"].astype(np.float16))
        routers.append(heard["routers"].astype(np.float16))
        top_ids.append(heard["top_ids"])
        top_probs.append(heard["top_probs"])
        reply = "" if args.no_reply else omni.generate("", clip["file"])
        asked = omni.generate(ask, clip["file"], max_tokens=6)
        rows.append({**clip, "reply": reply, "asked_raw": asked, "asked": read_answer(asked, emotions),
                     "audio_tokens": heard["audio_tokens"]})
        if index % 10 == 0 or index == len(manifest):
            print(f"listened {index}/{len(manifest)} in {time.time() - started:.0f}s: "
                  f"[{clip['voice']} {clip['emotion']}] asked={rows[-1]['asked']!r} reply={reply[:70]!r}", flush=True)
    for row in rows:
        if args.no_reply:
            break
        row["judged_raw"] = omni.generate(judge_prompt(row["reply"], emotions), max_tokens=6, system=None)
        row["judged"] = read_answer(row["judged_raw"], emotions)
    words_only = {}
    for number, text in sorted({c["sentence"]: c["text"] for c in manifest}.items()):
        words_only[str(number)] = {"text": text, "reply": "" if args.no_reply else omni.generate(text),
                                   "asked": read_answer(omni.generate(words_only_prompt(text, emotions), max_tokens=6, system=None), emotions)}
    np.save(out / "neurons_mean.npy", np.stack(routers))
    np.savez_compressed(out / "residual.npz", during=np.stack(during), after=np.stack(after),
                        top_ids=np.stack(top_ids), top_probs=np.stack(top_probs))
    (out / "clips.json").write_text(json.dumps(rows, indent=2))
    (out / "words_only.json").write_text(json.dumps(words_only, indent=2))
    print(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT / "out/emotions")
    parser.add_argument("--model", default="qwen3-omni")
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-reply", action="store_true")
    capture(parser.parse_args())


if __name__ == "__main__":
    main()
