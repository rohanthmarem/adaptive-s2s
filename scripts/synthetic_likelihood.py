import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from personaplex_likelihood import EPAD, GAP_FRAMES, PAD, REPLY_FRAMES, SILENCE, Scorer, tone_report
from personaplex_probe import DELIVERIES, FRAME, FRAME_RATE, OUT, PROMPTS, RATE, frames_of

PILOT = ROOT / "out/finetune/pilot"
AGENT = "SPEAKER_BROKER"


def agent_text_stream(words, frame_count, tokenize):
    stream, cursor = [PAD] * frame_count, 0
    for text, start in words:
        frame = max(int(start * FRAME_RATE), cursor + 1)
        tokens = tokenize(text)
        if frame >= frame_count:
            break
        stream[frame - 1] = EPAD
        for offset, token in enumerate(tokens):
            if frame + offset < frame_count:
                stream[frame + offset] = token
        cursor = frame + len(tokens)
    return stream


def scenarios(manifest):
    groups = {}
    for line in manifest.read_text().splitlines():
        path = Path(json.loads(line)["path"])
        sidecar = json.loads(path.with_suffix(".json").read_text())
        if sidecar["origin"].get("scenario_kind") != "tone":
            continue
        groups.setdefault(sidecar["origin"]["scenario"], {})[sidecar["counterfactual"]["user_tone"]] = (path, sidecar)
    return {k: v for k, v in sorted(groups.items()) if set(v) == set(DELIVERIES)}


class SyntheticScorer(Scorer):
    def replay_context(self, stereo, sidecar, seed):
        self.seed_all(seed)
        self.gen.reset_streaming()
        self.gen.step_system_prompts()
        self.codec, agent_codec = self.new_codec(), self.new_codec()
        start = sidecar["origin"]["target_start_sample"]
        agent_frames, user_frames = frames_of(stereo[:start, 0]), frames_of(stereo[:start, 1])
        words = [(w, span[0]) for w, span, speaker in sidecar["alignments"] if speaker == AGENT and span[0] * RATE < start]
        text = agent_text_stream(words, len(user_frames), self.tokenizer.encode)
        for agent_chunk, user_chunk, token in zip(agent_frames, user_frames, text):
            agent_tokens = self.mx.array(agent_codec.encode_step(agent_chunk[None, None]))[:, : self.gen.user_codebooks, :]
            self.forced_step(user_chunk, text_token=token, agent_tokens=agent_tokens)

    def hear_span(self, stereo, sidecar):
        start = sidecar["origin"]["target_start_sample"]
        end = int(sidecar["origin"]["target_span_s"][1] * RATE)
        for chunk in list(frames_of(stereo[start:end, 1])) + [SILENCE] * GAP_FRAMES:
            self.forced_step(chunk, text_token=PAD, silent_agent=True)
        self.reply_user_tokens = [self.user_tokens(SILENCE) for _ in range(REPLY_FRAMES)]


def run(args):
    import soundfile as sf

    groups = scenarios(PILOT / "manifests" / args.manifest)
    folder = OUT / args.name
    folder.mkdir(parents=True, exist_ok=True)
    progress = folder / "records.jsonl"
    records = [json.loads(line) for line in progress.read_text().splitlines()] if progress.exists() else []
    done = {(r["context_id"], r["delivery"]) for r in records}
    scorer = SyntheticScorer(args.voice, PROMPTS[args.prompt], args.quantized, args.model_file)
    for scenario, variants in groups.items():
        replies = {tone: sidecar["counterfactual"]["reply_text"] for tone, (_, sidecar) in variants.items()}
        tick = time.time()
        for tone, (path, sidecar) in variants.items():
            if (scenario, tone) in done:
                continue
            stereo, _ = sf.read(path, dtype="float32")
            scorer.replay_context(stereo, sidecar, args.seed)
            scorer.hear_span(stereo, sidecar)
            after_target = scorer.snapshot()
            rows = []
            for reply_tone, text in replies.items():
                scorer.restore(after_target)
                rows.append({"context_id": scenario, "delivery": tone, "category": reply_tone, "reply": text, "own": False, **scorer.score_reply(text)})
            records += rows
            with progress.open("a") as handle:
                handle.write("".join(json.dumps(r) + "\n" for r in rows))
        print(scenario, f"{time.time() - tick:.0f}s", flush=True)
    report = {"manifest": args.manifest, "model_file": args.model_file, "scenarios": len(groups),
              "content": tone_report(records, "content"), "total": tone_report(records, "total")}
    (folder / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: {m: report[k][m] for m in ("diagonal_mean", "diagonal_ci95", "p_permutation", "decode_accuracy")} for k in ("content", "total")}, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="synthetic-likelihood")
    parser.add_argument("--manifest", default="eval_synthetic.jsonl")
    parser.add_argument("--voice", default="NATF2")
    parser.add_argument("--prompt", choices=sorted(PROMPTS), default="default")
    parser.add_argument("-q", "--quantized", type=int, choices=[4, 8], default=8)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--model-file", default=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
