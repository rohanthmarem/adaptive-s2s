import argparse
import json
import sys
import time
from itertools import permutations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from personaplex_probe import DELIVERIES, FRAME, OUT, PROMPTS, SPECIAL, Probe, dialogue_items, floor_is_free, frames_of, is_word, load_24k

EPAD, PAD = 0, 3
WORD_FRAMES = 4
GAP_FRAMES = 8
TAIL_FRAMES = 4
REPLY_FRAMES = 120
SILENCE = np.zeros(FRAME, np.float32)
REPLIES = {
    "sad": ["Oh no, I'm so sorry. Are you okay?", "That sounds really hard. Do you want to talk about it?",
            "Aw, hey, what's wrong?", "I'm sorry, that must feel awful."],
    "angry": ["Whoa, okay, no need to snap at me.", "Hey, calm down, what's going on?",
              "Alright, alright, I hear you. What happened?", "Okay, you sound really annoyed."],
    "happy": ["Ha, you sound excited! What's up?", "Oh, that's great, I love that!",
              "Nice! Someone's in a good mood.", "Yay, that's awesome!"],
    "neutral": ["Okay, sure.", "Got it. Anything else?", "Alright, sounds good.", "Mm, okay, makes sense."],
}


def echo_reply(sentence_text):
    return "Wait, " + sentence_text[0].lower() + sentence_text[1:].rstrip(".") + "?"


def layout_reply(word_tokens):
    frames, scored = [], []
    for tokens in word_tokens:
        frames.append(EPAD)
        scored.append(False)
        frames.extend(tokens)
        scored.extend([True] * len(tokens))
        pad = max(1, WORD_FRAMES - 1 - len(tokens))
        frames.extend([PAD] * pad)
        scored.extend([False] * pad)
    frames.extend([PAD] * TAIL_FRAMES)
    scored.extend([False] * TAIL_FRAMES)
    return frames, scored


def log_softmax(logits):
    peak = logits.max()
    return logits - peak - np.log(np.exp(logits - peak).sum())


class Scorer(Probe):
    def __init__(self, voice, prompt, quantized, model_file=None):
        super().__init__(voice, prompt, quantized, model_file)
        from personaplex_mlx import utils
        from personaplex_mlx.models.generate import SILENCE_TOKENS

        self.free_audio_sampler = self.gen.audio_sampler
        self.greedy_audio_sampler = utils.Sampler(temp=0.0)
        self.silence_tokens = self.mx.array(SILENCE_TOKENS, dtype=self.mx.int32).reshape(1, -1, 1)

    def user_tokens(self, chunk):
        encoded = self.codec.encode_step(chunk[None, None])
        return self.mx.array(encoded)[:, : self.gen.user_codebooks, :]

    def forced_step(self, chunk, text_token=None, silent_agent=False, user_tokens=None, agent_tokens=None):
        gen = self.gen
        user_tokens = self.user_tokens(chunk) if user_tokens is None else user_tokens
        agent_tokens = agent_tokens if agent_tokens is not None else self.silence_tokens if silent_agent else None
        prepared = gen._prepare_step_input(input_tokens=user_tokens, moshi_tokens=agent_tokens,
                                           text_token=text_token)
        if prepared is None:
            return None
        input_, provided_, target_, model_input_position, target_position = prepared
        transformer_out, text_logits = gen.model.forward_embeddings(gen.model.embed_codes(input_))
        sampled = gen._process_step_output(transformer_out, text_logits, provided_, target_, model_input_position, target_position)
        return text_logits, sampled

    def snapshot(self):
        mx = self.mx
        layers = []
        for layer in self.gen.model.transformer_cache:
            state = {k: (v + 0 if isinstance(v, mx.array) else v) for k, v in vars(layer.self_attn).items()}
            layers.append((state, layer.cross_attn))
        mx.eval([s["keys"] for s, _ in layers if s.get("keys") is not None])
        return {"layers": layers, "cache": self.gen.cache + 0, "provided": mx.array(self.gen.provided), "step_idx": self.gen.step_idx}

    def restore(self, snap):
        mx = self.mx
        for layer, (state, cross) in zip(self.gen.model.transformer_cache, snap["layers"]):
            for k, v in state.items():
                setattr(layer.self_attn, k, v + 0 if isinstance(v, mx.array) else v)
            layer.cross_attn = cross
        self.gen.cache = snap["cache"] + 0
        self.gen.provided = mx.array(snap["provided"])
        self.gen.step_idx = snap["step_idx"]

    def prefix(self, context_audio, seed):
        self.seed_all(seed)
        self.gen.reset_streaming()
        self.gen.step_system_prompts()
        self.codec = self.new_codec()
        self.gen.audio_sampler = self.free_audio_sampler
        pieces, spoke, waited = [], False, 0

        def free_step(chunk):
            out = self.forced_step(SILENCE if chunk is None else chunk)
            if out is None:
                return "PAD"
            token = int(out[1][0].item())
            return SPECIAL.get(token) or self.tokenizer.id_to_piece(token).replace("▁", " ")

        for turn in [frames_of(a) for a in context_audio] + [None]:
            while not floor_is_free(pieces, spoke, waited):
                piece = free_step(None)
                pieces.append(piece)
                spoke = spoke or is_word(piece)
                waited += 1
            if turn is None:
                break
            for chunk in turn:
                pieces.append(free_step(chunk))
            spoke, waited = False, 0
        return pieces

    def hear_target(self, target_audio):
        for chunk in list(frames_of(target_audio)) + [SILENCE] * GAP_FRAMES:
            self.forced_step(chunk, text_token=PAD, silent_agent=True)
        self.reply_user_tokens = [self.user_tokens(SILENCE) for _ in range(REPLY_FRAMES)]

    def score_reply(self, text):
        frames, scored = layout_reply([self.tokenizer.encode(word) for word in text.split()])
        if len(frames) > len(self.reply_user_tokens):
            raise ValueError(f"reply needs {len(frames)} frames, only {len(self.reply_user_tokens)} encoded")
        self.gen.audio_sampler = self.greedy_audio_sampler
        total, content, onset = 0.0, 0.0, None
        for token, counts, user_tokens in zip(frames, scored, self.reply_user_tokens):
            logits, _ = self.forced_step(None, text_token=token, user_tokens=user_tokens)
            logp = float(log_softmax(np.array(logits.astype(self.mx.float32)).ravel())[token])
            total += logp
            content += logp if counts else 0.0
            onset = logp if onset is None else onset
        self.gen.audio_sampler = self.free_audio_sampler
        return {"content": content, "total": total, "onset": onset, "tokens": int(sum(scored))}


def centred(records, key="content"):
    table = {}
    for r in records:
        table.setdefault((r["context_id"], r["reply"]), {})[r["delivery"]] = r[key]
    out = []
    for (context, reply), by_delivery in table.items():
        if len(by_delivery) < 2:
            continue
        mean = np.mean(list(by_delivery.values()))
        category = next(r["category"] for r in records if r["reply"] == reply)
        out += [{"context_id": context, "reply": reply, "category": category, "delivery": d, "value": v - mean} for d, v in by_delivery.items()]
    return out


def tone_report(records, key="content", boot=2000, seed=0):
    rows = centred([r for r in records if r["category"] in DELIVERIES], key)
    contexts = sorted({r["context_id"] for r in rows})
    matrix = {c: {d: round(float(np.mean([r["value"] for r in rows if r["category"] == c and r["delivery"] == d])), 3)
                  for d in DELIVERIES} for c in DELIVERIES}
    cell = {(r["context_id"], r["category"], r["delivery"]): [] for r in rows}
    for r in rows:
        cell[(r["context_id"], r["category"], r["delivery"])].append(r["value"])
    cell = {k: float(np.mean(v)) for k, v in cell.items()}

    def diagonal(context, order=DELIVERIES):
        mapping = dict(zip(DELIVERIES, order))
        return float(np.mean([cell[(context, c, mapping[c])] for c in DELIVERIES if (context, c, mapping[c]) in cell]))

    per_context = np.array([diagonal(c) for c in contexts])
    rng = np.random.default_rng(seed)
    draws = per_context[rng.integers(0, len(per_context), (boot, len(per_context)))].mean(axis=1)
    orders = list(permutations(DELIVERIES))
    null = np.array([[diagonal(c, o) for o in orders] for c in contexts])
    null_means = null[np.arange(len(contexts))[None, :], rng.integers(0, len(orders), (boot, len(contexts)))].mean(axis=1)
    hits = []
    for context in contexts:
        for delivery in DELIVERIES:
            scores = {c: cell.get((context, c, delivery)) for c in DELIVERIES}
            if all(v is not None for v in scores.values()):
                hits.append(max(scores, key=scores.get) == delivery)
    return {"matrix_reply_by_delivery": matrix, "diagonal_mean": round(float(per_context.mean()), 4),
            "diagonal_ci95": [round(float(q), 4) for q in np.quantile(draws, [0.025, 0.975])],
            "p_permutation": round(float((1 + np.sum(null_means >= per_context.mean())) / (1 + boot)), 4),
            "decode_accuracy": round(float(np.mean(hits)), 3) if hits else None, "chance": 0.25, "contexts": len(contexts)}


def echo_report(records):
    rows = [r for r in records if r["category"] == "echo"]
    by_context = {}
    for r in rows:
        by_context.setdefault(r["context_id"], {})[r["reply"]] = r["content"] / max(1, r["tokens"])
    sentence_of = {r["context_id"]: r["reply"] for r in rows if r["own"]}
    ranks = []
    for context, scores in by_context.items():
        ordered = sorted(scores, key=scores.get, reverse=True)
        ranks.append(ordered.index(sentence_of[context]) + 1)
    return {"contexts": len(ranks), "candidates": len(next(iter(by_context.values()))) if by_context else 0,
            "own_sentence_top1": round(float(np.mean([r == 1 for r in ranks])), 3) if ranks else None,
            "mean_rank": round(float(np.mean(ranks)), 2) if ranks else None}


def onset_by_delivery(records):
    firsts = {}
    for r in records:
        firsts.setdefault((r["context_id"], r["delivery"]), r["onset"])
    return {d: round(float(np.mean([v for (c, dd), v in firsts.items() if dd == d])), 3) for d in DELIVERIES if any(dd == d for _, dd in firsts)}


def build_report(records, args):
    return {"prompt": args.prompt, "voice": args.voice, "model_file": args.model_file, "content": tone_report(records, "content"), "total": tone_report(records, "total"),
            "onset_logp_by_delivery": onset_by_delivery(records), "echo_control": echo_report(records)}


def run(args):
    items = [] if args.report_only else dialogue_items(args.contexts)
    sentences = sorted({i["text"] for i in dialogue_items(100)})
    folder = OUT / args.name
    folder.mkdir(parents=True, exist_ok=True)
    progress = folder / "records.jsonl"
    records = [json.loads(line) for line in progress.read_text().splitlines()] if progress.exists() else []
    done = {(r["context_id"], r["delivery"], r["reply"]) for r in records}
    scorer = None if args.report_only else Scorer(args.voice, PROMPTS[args.prompt], args.quantized, args.model_file)
    candidates = [(c, text) for c, texts in REPLIES.items() for text in texts]
    for item in items:
        todo = {d: [(c, t) for c, t in candidates + ([("echo", echo_reply(s)) for s in sentences] if d == "neutral" else [])
                    if (item["context_id"], d, t) not in done] for d in DELIVERIES}
        if not any(todo.values()):
            continue
        tick = time.time()
        scorer.prefix([load_24k(c["file"]) for c in item["context"]], args.seed)
        before_target = scorer.snapshot()
        for delivery in DELIVERIES:
            if not todo[delivery]:
                continue
            scorer.restore(before_target)
            scorer.codec = scorer.new_codec()
            scorer.hear_target(load_24k(item["targets"][delivery]))
            after_target = scorer.snapshot()
            for category, text in todo[delivery]:
                scorer.restore(after_target)
                row = {"context_id": item["context_id"], "delivery": delivery, "category": category, "reply": text,
                       "own": category == "echo" and text == echo_reply(item["text"]), **scorer.score_reply(text)}
                records.append(row)
                with progress.open("a") as handle:
                    handle.write(json.dumps(row) + "\n")
        print(item["context_id"], f"{time.time() - tick:.0f}s", flush=True)
    report = build_report(records, args)
    (folder / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="likelihood")
    parser.add_argument("--voice", default="NATF2")
    parser.add_argument("--prompt", choices=sorted(PROMPTS), default="default")
    parser.add_argument("-q", "--quantized", type=int, choices=[4, 8], default=8)
    parser.add_argument("--contexts", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--model-file", default=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
