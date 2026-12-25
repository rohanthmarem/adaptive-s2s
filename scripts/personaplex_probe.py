import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/personaplex/probe"
FRAME = 1920
RATE = 24000
FRAME_RATE = 12.5
SPECIAL = {0: "EPAD", 1: "BOS", 2: "EOS", 3: "PAD"}
PROMPTS = {
    "default": "You enjoy having a good conversation.",
    "empathetic": "You enjoy having a good conversation. Have an empathetic discussion with the caller about their day.",
    "mirror": "You enjoy having a good conversation. Listen to how the caller sounds and respond the way a person would to that feeling.",
}
DELIVERIES = ("neutral", "sad", "angry", "happy")
QUIET_FRAMES = 8
MAX_WAIT_FRAMES = int(6 * FRAME_RATE)
SPEECH_GATE_DB = -45.0


def is_word(piece):
    return piece not in SPECIAL.values() and any(ch.isalpha() for ch in piece)


def crowd_agrees(clip):
    counts = clip["human_counts"]
    return max(counts, key=counts.get) == clip["emotion"] and counts[clip["emotion"]] > 0


def dialogue_items(contexts, seed=0):
    manifest = json.loads((ROOT / "out/real/crema-d-all/manifest.json").read_text())
    by_voice = {}
    for clip in manifest:
        by_voice.setdefault(clip["voice"], []).append(clip)
    rng = random.Random(seed)
    voices = sorted(by_voice)
    rng.shuffle(voices)
    items = []
    for voice in voices:
        clips = by_voice[voice]
        for sentence in sorted({c["sentence"] for c in clips}):
            target = {c["emotion"]: c for c in clips if c["sentence"] == sentence and c["emotion"] in DELIVERIES}
            if set(target) != set(DELIVERIES) or not all(crowd_agrees(target[e]) for e in DELIVERIES if e != "neutral"):
                continue
            context = [c for c in clips if c["emotion"] == "neutral" and c["sentence"] != sentence]
            if len(context) < 2:
                continue
            context = rng.sample(sorted(context, key=lambda c: c["sentence"]), 2)
            items.append({"context_id": f"{voice}-{sentence}", "voice": voice, "sentence": sentence, "text": target["neutral"]["text"],
                          "context": [{"file": c["file"], "text": c["text"]} for c in context],
                          "targets": {e: target[e]["file"] for e in DELIVERIES}})
            break
        if len(items) == contexts:
            break
    return items


def load_24k(path):
    import sphn

    return sphn.read(path, sample_rate=RATE)[0].mean(axis=0).astype(np.float32)


def frames_of(audio):
    count = -(-len(audio) // FRAME)
    return np.pad(audio, (0, count * FRAME - len(audio))).reshape(count, FRAME)


def floor_is_free(pieces, spoke_since_turn, waited):
    quiet = len(pieces) >= QUIET_FRAMES and not any(is_word(p) for p in pieces[-QUIET_FRAMES:])
    return (spoke_since_turn and quiet) or waited >= MAX_WAIT_FRAMES


def schedule(turns, step, tail_frames):
    pieces, events = [], []
    spoke, waited, frame = False, 0, 0
    for turn_index, turn in enumerate(turns):
        while not floor_is_free(pieces, spoke, waited):
            piece = step(None)
            pieces.append(piece)
            spoke = spoke or is_word(piece)
            waited += 1
        start = len(pieces)
        for chunk in turn:
            pieces.append(step(chunk))
        events.append({"turn": turn_index, "start_frame": start, "end_frame": len(pieces)})
        spoke, waited = False, 0
    for _ in range(tail_frames):
        pieces.append(step(None))
    return pieces, events


def active_loudness(audio, gate_db=SPEECH_GATE_DB):
    if len(audio) < FRAME:
        return {"active_db": None, "speech_s": 0.0}
    frames = frames_of(audio)
    levels = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-9)
    active = frames[levels > gate_db]
    return {"active_db": round(float(20 * np.log10(np.sqrt(np.mean(active ** 2)) + 1e-9)), 1) if len(active) else None,
            "speech_s": round(len(active) / FRAME_RATE, 2)}


def reply_metrics(pieces, events, reply_audio):
    target = events[-1]
    before = pieces[max(0, target["end_frame"] - QUIET_FRAMES): target["end_frame"]]
    after = pieces[target["end_frame"]:]
    words = [i for i, p in enumerate(after) if is_word(p)]
    silent_at_offset = not any(is_word(p) for p in before)
    return {"reply": "".join(p for p in after if p not in SPECIAL.values()).strip(),
            "during_target": "".join(p for p in pieces[target["start_frame"]: target["end_frame"]] if p not in SPECIAL.values()).strip(),
            "silent_at_offset": silent_at_offset, "replied": bool(words),
            "latency_s": round(words[0] / FRAME_RATE, 2) if words and silent_at_offset else None,
            **active_loudness(reply_audio[target["end_frame"] * FRAME:])}


def prefix_agreement(runs):
    groups = {}
    for run in runs:
        groups.setdefault((run["context_id"], run["seed"]), []).append(run)
    same = [len({tuple(r["pieces"][: r["events"][-1]["start_frame"]]) for r in group}) == 1 for group in groups.values() if len(group) > 1]
    return round(float(np.mean(same)), 3) if same else None


class Probe:
    def __init__(self, voice, prompt, quantized, model_file=None):
        import mlx.core as mx
        import rustymimi
        import sentencepiece
        from personaplex_mlx import models, utils
        from personaplex_mlx.persona_utils import (DEFAULT_HF_REPO, get_lm_config, get_or_download_mimi, get_or_download_model_file,
                                                   get_or_download_tokenizer, get_voice_prompt_dir, load_lm_weights, resolve_voice_prompt,
                                                   seed_all, wrap_with_system_tags)

        self.mx, self.seed_all = mx, seed_all
        lm_config = get_lm_config(None, DEFAULT_HF_REPO)
        model_file, _ = get_or_download_model_file(DEFAULT_HF_REPO, quantized, model_file)
        self.tokenizer = sentencepiece.SentencePieceProcessor(get_or_download_tokenizer(DEFAULT_HF_REPO, None))
        model = models.Lm(lm_config)
        model.set_dtype(mx.bfloat16)
        load_lm_weights(model, lm_config, model_file, quantized)
        self.gen = models.LmGen(model=model, max_steps=100000, text_sampler=utils.Sampler(temp=0.7, top_k=25),
                                audio_sampler=utils.Sampler(temp=0.8, top_k=250), check=False, audio_silence_frame_cnt=int(0.5 * FRAME_RATE))
        self.gen.load_voice_prompt_embeddings(resolve_voice_prompt(voice=voice, voice_prompt=None, voice_prompt_dir=get_voice_prompt_dir(None, DEFAULT_HF_REPO)))
        self.gen.text_prompt_tokens = self.tokenizer.encode(wrap_with_system_tags(prompt)) if prompt else None
        self.new_codec = lambda: rustymimi.Tokenizer(get_or_download_mimi(DEFAULT_HF_REPO, None), num_codebooks=8)

    def converse(self, turns, seed, tail_s):
        self.seed_all(seed)
        self.gen.reset_streaming()
        self.gen.step_system_prompts()
        self.codec = self.new_codec()
        user, agent = [], []
        silence = np.zeros(FRAME, np.float32)

        def step(chunk):
            chunk = silence if chunk is None else chunk
            user.append(chunk)
            encoded = self.codec.encode_step(chunk[None, None])
            tokens = self.mx.array(encoded)[:, : self.gen.user_codebooks, :]
            text = self.gen.step(input_tokens=tokens)
            audio = self.gen.last_audio_tokens()
            agent.append(self.codec.decode_step(np.array(audio[:, :, None]).astype(np.uint32))[0, 0] if audio is not None else silence)
            if text is None:
                return "PAD"
            token = int(text[0].item())
            return SPECIAL.get(token) or self.tokenizer.id_to_piece(token).replace("▁", " ")

        pieces, events = schedule([frames_of(t) for t in turns], step, int(tail_s * FRAME_RATE))
        return pieces, events, np.concatenate(user), np.concatenate(agent)


def run(args):
    import soundfile as sf

    items = dialogue_items(args.contexts)
    deliveries = args.deliveries.split(",")
    folder = OUT / args.name
    (folder / "wav").mkdir(parents=True, exist_ok=True)
    (folder / "items.json").write_text(json.dumps(items, indent=1))
    progress = folder / "runs.jsonl"
    runs = [json.loads(line) for line in progress.read_text().splitlines()] if progress.exists() else []
    done = {(r["context_id"], r["seed"], r["delivery"]) for r in runs}
    probe = Probe(args.voice, PROMPTS[args.prompt], args.quantized, args.model_file)
    for item in items:
        context = [load_24k(c["file"]) for c in item["context"]]
        for seed in range(args.seeds):
            for delivery in deliveries:
                if (item["context_id"], seed, delivery) in done:
                    continue
                tick = time.time()
                pieces, events, user, agent = probe.converse(context + [load_24k(item["targets"][delivery])], 1000 + seed, args.tail)
                seconds = time.time() - tick
                name = f"{item['context_id']}-s{seed}-{delivery}"
                sf.write(folder / "wav" / f"{name}.wav", np.stack([agent, user], axis=1), RATE)
                row = {"context_id": item["context_id"], "voice": item["voice"], "text": item["text"], "delivery": delivery, "seed": seed,
                       "pieces": pieces, "events": events, **reply_metrics(pieces, events, agent),
                       "realtime_factor": round(seconds / (len(user) / RATE), 2), "wav": f"wav/{name}.wav"}
                runs.append(row)
                with progress.open("a") as handle:
                    handle.write(json.dumps(row) + "\n")
                print(name, "|", row["during_target"][:40], "|", row["reply"][:90] or "(silent)", f"| rtf {row['realtime_factor']}", flush=True)
    wanted = {(item["context_id"], seed, delivery) for item in items for seed in range(args.seeds) for delivery in deliveries}
    runs = [r for r in runs if (r["context_id"], r["seed"], r["delivery"]) in wanted]
    replied = [r for r in runs if r["replied"]]
    summary = {"runs": len(runs), "contexts": len(items), "deliveries": deliveries, "seeds": args.seeds, "prompt": args.prompt, "voice": args.voice,
               "replied": len(replied), "silent_at_offset": sum(r["silent_at_offset"] for r in runs),
               "median_latency_s": float(np.median([r["latency_s"] for r in runs if r["latency_s"] is not None])) if any(r["latency_s"] is not None for r in runs) else None,
               "prefix_identical_share": prefix_agreement(runs),
               "by_delivery": {d: {"replied": sum(r["replied"] for r in runs if r["delivery"] == d),
                                   "mean_speech_s": round(float(np.mean([r["speech_s"] for r in runs if r["delivery"] == d])), 2)} for d in deliveries},
               "median_realtime_factor": float(np.median([r["realtime_factor"] for r in runs])), "model_file": args.model_file}
    (folder / "results.json").write_text(json.dumps(runs, indent=1))
    (folder / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="dialogue-pilot")
    parser.add_argument("--voice", default="NATF2")
    parser.add_argument("--prompt", choices=sorted(PROMPTS), default="default")
    parser.add_argument("-q", "--quantized", type=int, choices=[4, 8], default=8)
    parser.add_argument("--contexts", type=int, default=2)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--deliveries", default=",".join(DELIVERIES))
    parser.add_argument("--tail", type=float, default=8.0)
    parser.add_argument("--model-file", default=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
