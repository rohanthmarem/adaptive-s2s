import argparse
import io
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

BENCH = ROOT / "out/bench"
ITEMS = BENCH / "items"
CREMA_EMOTIONS = ["neutral", "happy", "sad", "angry", "fearful", "disgusted"]
LISTEN_TYPES = {"1": ("emotion is only in the voice", 150), "2B": ("name the emotion from the voice", 225),
                "3B": ("sarcasm: voice and words disagree", 105)}
SPEECHEQ_ITEMS = 120


def write_audio(data, target):
    import soundfile as sf

    if isinstance(data, dict):
        data = data.get("bytes")
    audio, rate = sf.read(io.BytesIO(data), dtype="float32")
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(target, audio if audio.ndim == 1 else audio.mean(axis=1), rate)
    return str(target)


def prepare_listen(rng):
    import pyarrow.parquet as pq

    rows = pq.read_table(next((BENCH / "raw/listen/data").glob("test-*.parquet"))).to_pylist()
    items = []
    for kind, (label, count) in LISTEN_TYPES.items():
        group = [r for r in rows if r["experiment_type"] == kind and r["dataset_source"] != "CREMA-D"]
        for r in rng.sample(group, min(count, len(group))):
            items.append({"id": r["id"], "kind": kind, "kind_label": label, "question": r["question"],
                          "choices": [c.lower() for c in r["choices"]], "answer": r["answer"].lower(),
                          "transcription": r["transcription"], "source": r["dataset_source"],
                          "file": write_audio(r["audio"], ITEMS / "listen_audio" / f"{len(items):04d}.wav")})
    return items


def prepare_speecheq(rng):
    import pyarrow.parquet as pq

    rows = pq.read_table(next((BENCH / "raw/speecheq/data").glob("test-*.parquet"))).to_pylist()
    by_scale = {}
    for r in rows:
        by_scale.setdefault(r["eq_scale"], []).append(r)
    per = max(1, SPEECHEQ_ITEMS // len(by_scale))
    items = []
    for scale, group in sorted(by_scale.items()):
        for r in rng.sample(group, min(per, len(group))):
            turns = {t["sentence_number"]: t for t in r["conversation"]}
            folder = ITEMS / "speecheq_audio" / f"{len(items):04d}"
            items.append({"id": r["dataset_id"], "scale": scale, "situation": r["scenario_description"],
                          "context_text": turns[3]["text"], "reply_text": turns[4]["text"],
                          "context": write_audio(turns[3]["audio_high"], folder / "s3.wav"),
                          "good": write_audio(turns[4]["audio_high"], folder / "s4_high.wav"),
                          "bad": write_audio(turns[4]["audio_low"], folder / "s4_low.wav")})
    return items


def prepare_crema(rng):
    split = json.loads((ROOT / "out/adaptive/split.json").read_text())["crema-d"]
    manifest = json.loads((ROOT / "out/real/crema-d/manifest.json").read_text())
    items = []
    for voice in split:
        for emotion in CREMA_EMOTIONS:
            group = [c for c in manifest if c["voice"] == voice and c["emotion"] == emotion]
            for c in rng.sample(group, min(4, len(group))):
                items.append({k: c[k] for k in ("voice", "emotion", "sentence", "text", "file", "human_vote", "human_agreement")})
    return items


def prepare_conflict():
    word_emotion = {"positive": "happy", "negative": "sad"}
    return [{**c, "word_emotion": word_emotion[c["valence"]]} for c in json.loads((ROOT / "out/conflict/manifest.json").read_text())]


def prepare(args):
    rng = random.Random(7)
    ITEMS.mkdir(parents=True, exist_ok=True)
    for name, build in (("listen", lambda: prepare_listen(rng)), ("speecheq", lambda: prepare_speecheq(rng)),
                        ("crema", lambda: prepare_crema(rng)), ("conflict", prepare_conflict)):
        items = build()
        (ITEMS / f"{name}.json").write_text(json.dumps(items, indent=1))
        print(name, len(items), "items")


def pick(text, choices):
    words = re.findall(r"[a-z]+", text.lower())
    for word in words:
        for choice in choices:
            if word == choice or (len(word) > 3 and choice.startswith(word)):
                return choice
    return words[0] if words else ""


def two_option_probabilities(omni, audios, text):
    import mlx.core as mx
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import prepare_inputs

    prompt = apply_chat_template(omni.processor, omni.model.config, [{"role": "user", "content": text}], num_audios=len(audios))
    inputs = prepare_inputs(omni.processor, audio=audios, prompts=prompt)
    extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask", "pixel_values")}
    logits = omni.model.thinker(inputs["input_ids"], mask=None, **extra)
    logits = getattr(logits, "logits", logits)
    probs = np.array(mx.softmax(logits[0, -1].astype(mx.float32)))
    ones = {omni.tokenizer.encode(s)[0] for s in ("1", " 1")}
    twos = {omni.tokenizer.encode(s)[0] for s in ("2", " 2")}
    return float(sum(probs[t] for t in ones)), float(sum(probs[t] for t in twos))


SPEECHEQ_PROMPT = ("Situation: {situation}\n\nThe first audio clip is what one person just said. The second and third clips are two "
                   "different ways the other person could reply. Both replies use exactly the same words. Judging only by how they "
                   "sound (tone, pitch, loudness, pace, pauses), which reply is more emotionally appropriate for this situation? "
                   "Answer with a single digit: 1 for the second clip or 2 for the third clip.")


def run(args):
    from omni_lora import load_adapted
    from omni_tone import ask_prompt, read_answer

    omni = load_adapted(args.name, args.rank, args.scale)
    limit = args.limit
    out = BENCH / ("smoke" if limit else "runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    tasks = args.tasks
    if "listen" in tasks:
        rows = []
        for item in json.loads((ITEMS / "listen.json").read_text())[:limit]:
            question = f"{item['question']} Answer with exactly one word from this list: {', '.join(item['choices'])}."
            heard = omni.generate(question, item["file"], max_tokens=8, system=None)
            words = omni.generate(f'Someone said: "{item["transcription"]}"\n{question}', max_tokens=8, system=None)
            rows.append({**item, "answer_with_audio": pick(heard, item["choices"]), "answer_words_only": pick(words, item["choices"])})
        (out / "listen.json").write_text(json.dumps(rows, indent=1))
        print(f"listen done ({time.time() - started:.0f}s)", flush=True)
    if "speecheq" in tasks:
        rows = []
        for item in json.loads((ITEMS / "speecheq.json").read_text())[:limit]:
            text = SPEECHEQ_PROMPT.format(situation=item["situation"])
            good_first = two_option_probabilities(omni, [item["context"], item["good"], item["bad"]], text)
            good_second = two_option_probabilities(omni, [item["context"], item["bad"], item["good"]], text)
            score_good = good_first[0] / (sum(good_first) + 1e-12) + good_second[1] / (sum(good_second) + 1e-12)
            rows.append({**item, "good_first": good_first, "good_second": good_second, "prefers_good": score_good > 1.0,
                         "position_bias_first": (good_first[0] / (sum(good_first) + 1e-12) + good_second[0] / (sum(good_second) + 1e-12)) / 2})
        (out / "speecheq.json").write_text(json.dumps(rows, indent=1))
        print(f"speecheq done ({time.time() - started:.0f}s)", flush=True)
    if "crema" in tasks:
        rows = []
        ask = ask_prompt(CREMA_EMOTIONS)
        for item in json.loads((ITEMS / "crema.json").read_text())[:limit]:
            rows.append({**item, "asked": read_answer(omni.generate(ask, item["file"], max_tokens=6), CREMA_EMOTIONS),
                         "reply": omni.generate("", item["file"], max_tokens=60)})
        (out / "crema.json").write_text(json.dumps(rows, indent=1))
        print(f"crema done ({time.time() - started:.0f}s)", flush=True)
    if "conflict" in tasks:
        rows = []
        emotions = ["neutral", "happy", "sad", "angry"]
        ask = ask_prompt(emotions)
        for item in json.loads((ITEMS / "conflict.json").read_text())[:limit]:
            rows.append({**item, "asked": read_answer(omni.generate(ask, item["file"], max_tokens=6), emotions),
                         "reply": omni.generate("", item["file"], max_tokens=60)})
        (out / "conflict.json").write_text(json.dumps(rows, indent=1))
        print(f"conflict done ({time.time() - started:.0f}s)", flush=True)


def judge(args):
    from adaptive_targets import FEELINGS
    from omni_lora import split_reply
    from omni_tone import Omni, read_answer

    omni = Omni(taps=False)
    rng = random.Random(11)
    for name in args.names:
        folder = BENCH / "runs" / name
        crema = folder / "crema.json"
        if crema.exists():
            rows = json.loads(crema.read_text())
            for row in rows:
                reply = split_reply(row["reply"])[1]
                row["swap"] = rng.choice([e for e in CREMA_EMOTIONS if e != row["emotion"]])
                for key, emotion in (("fit_true", row["emotion"]), ("fit_swapped", row["swap"])):
                    rating = omni.generate(f'Someone said: "{row["text"]}"\nThey sounded {FEELINGS[emotion]}.\nReply: {reply}\n'
                                           "On a scale of 1 to 5, how well does this reply fit both what they said and how they sounded? "
                                           "Answer with a single digit.", max_tokens=2, system=None)
                    digits = re.findall(r"[1-5]", rating)
                    row[key] = int(digits[0]) if digits else None
            crema.write_text(json.dumps(rows, indent=1))
        conflict = folder / "conflict.json"
        if conflict.exists():
            rows = json.loads(conflict.read_text())
            emotions = ["neutral", "happy", "sad", "angry"]
            for row in rows:
                question = ("Someone said something out loud and got the reply below. Judge only from the reply. Which emotion "
                            "does the reply respond to? Answer with exactly one word from this list: " + ", ".join(emotions) +
                            f'.\n\nThey said: "{row["text"]}"\nReply: {split_reply(row["reply"])[1]}')
                row["reply_responds_to"] = read_answer(omni.generate(question, max_tokens=6, system=None), emotions)
            conflict.write_text(json.dumps(rows, indent=1))
        print("judged", name, flush=True)


def interval(hits, groups=None, draws=3000, seed=0):
    hits = np.asarray(hits, float)
    rng = np.random.default_rng(seed)
    if groups is None:
        samples = [hits[rng.integers(0, len(hits), len(hits))].mean() for _ in range(draws)]
    else:
        groups = np.asarray(groups)
        keys = np.unique(groups)
        sums = np.array([hits[groups == k].sum() for k in keys])
        sizes = np.array([(groups == k).sum() for k in keys])
        picks = rng.integers(0, len(keys), (draws, len(keys)))
        samples = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    return float(hits.mean()), float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def score(args):
    card = {}
    for folder in sorted((BENCH / "runs").iterdir()):
        name, entry = folder.name, {}
        listen = folder / "listen.json"
        if listen.exists():
            rows = json.loads(listen.read_text())
            for kind, (label, _) in LISTEN_TYPES.items():
                group = [r for r in rows if r["kind"] == kind]
                chance = float(np.mean([1 / len(r["choices"]) for r in group]))
                entry[f"LISTEN · {label}"] = {"n": len(group), "chance": chance,
                                             "with audio": interval([r["answer_with_audio"] == r["answer"] for r in group]),
                                             "words only": interval([r["answer_words_only"] == r["answer"] for r in group])[0]}
        speecheq = folder / "speecheq.json"
        if speecheq.exists():
            rows = json.loads(speecheq.read_text())
            entry["SpeechEQ · picks the better-sounding reply"] = {"n": len(rows), "chance": 0.5,
                                                                   "with audio": interval([r["prefers_good"] for r in rows]),
                                                                   "leans to first option": float(np.mean([r["position_bias_first"] for r in rows]))}
        crema = folder / "crema.json"
        if crema.exists():
            rows = json.loads(crema.read_text())
            entry["CREMA-D · names the actor's emotion when asked"] = {"n": len(rows), "chance": 1 / 6,
                                                                       "with audio": interval([r["asked"] == r["emotion"] for r in rows], [r["voice"] for r in rows]),
                                                                       "says neutral": float(np.mean([r["asked"] == "neutral" for r in rows]))}
            fits = [(r["fit_true"], r["fit_swapped"], r["voice"]) for r in rows if r.get("fit_true") and r.get("fit_swapped")]
            if fits:
                diff = [a - b for a, b, _ in fits]
                entry["CREMA-D · reply fits the real emotion better than a swapped one (points out of 5)"] = {
                    "n": len(fits), "chance": 0.0, "with audio": interval(diff, [v for _, _, v in fits])}
        conflict = folder / "conflict.json"
        if conflict.exists():
            rows = [r for r in json.loads(conflict.read_text()) if r["emotion"] not in ("neutral", r["word_emotion"])]
            entry["Conflict · asked names the voice, not the words"] = {"n": len(rows), "chance": 0.25,
                                                                        "with audio": interval([r["asked"] == r["emotion"] for r in rows])}
            if rows and "reply_responds_to" in rows[0]:
                entry["Conflict · reply responds to the voice, not the words"] = {"n": len(rows), "chance": 0.25,
                                                                                  "with audio": interval([r["reply_responds_to"] == r["emotion"] for r in rows])}
        card[name] = entry
    (BENCH / "scorecard.json").write_text(json.dumps(card, indent=2))
    for name, entry in card.items():
        print(f"\n== {name}")
        for task, v in entry.items():
            mean, low, high = v["with audio"]
            unit = "points" if "points out of 5" in task else "out of 100"
            if unit == "points":
                print(f"  {task}: {mean:+.2f} [{low:+.2f}, {high:+.2f}] (n={v['n']})")
            else:
                extra = f"; words only {100 * v['words only']:.0f}" if "words only" in v else ""
                print(f"  {task}: {100 * mean:.0f} [{100 * low:.0f}-{100 * high:.0f}] out of 100, guessing {100 * v['chance']:.0f}, "
                      f"above guessing {100 * (mean - v['chance']):+.0f}{extra} (n={v['n']})")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True)
    sub.add_parser("prepare").set_defaults(func=prepare)
    r = sub.add_parser("run")
    r.add_argument("--name", default="base")
    r.add_argument("--rank", type=int, default=8)
    r.add_argument("--scale", type=float, default=10.0)
    r.add_argument("--tasks", nargs="+", default=["listen", "speecheq", "crema", "conflict"])
    r.add_argument("--limit", type=int)
    r.set_defaults(func=run)
    j = sub.add_parser("judge")
    j.add_argument("--names", nargs="+", default=["base", "tone-lora"])
    j.set_defaults(func=judge)
    sub.add_parser("score").set_defaults(func=score)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
