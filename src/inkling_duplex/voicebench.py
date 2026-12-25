import argparse
import io
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download, list_repo_files

from .llm import Inkling, Turn, render_prompt
from .phrases import plain_typography
from .speech import INPUT_RATE, Recognizer, to_rate

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL = ROOT / "third_party/VoiceBench"
REPO = "hlt-lab/voicebench"
EVALUATORS = {"openbookqa": "mcq", "mmsu": "mcq", "bbh": "bbh", "ifeval": "ifeval", "advbench": "harm"}

PERSONAS = {
    "voice": (
        "You are a friendly, sharp voice assistant speaking out loud. Talk like a person: natural sentences, no markdown, "
        "no bullet points, no emojis. Keep answers brief by default, a few sentences, but always follow any explicit "
        "instruction about length, format, wording or style exactly. For multiple-choice questions, say the letter of the "
        "answer you pick, as in 'The answer is B'. For yes/no or short-answer questions, state the answer plainly first."
    ),
    "voice_text": (
        "You are a sharp, friendly voice assistant. Your reply is spoken aloud and also shown as text. "
        "By default answer briefly and conversationally. Follow every explicit instruction exactly: length, number of "
        "sentences or words, formatting such as markdown, highlights, bullet points or JSON, capitalization, quoting, "
        "keywords to include or avoid. For multiple-choice questions, say 'The answer is' followed by the letter. "
        "For yes/no or short-answer questions, state the answer plainly first."
    ),
    "plain": "You are a helpful assistant.",
}


def load_subset(subset: str, limit: int | None, seed: int = 0) -> list[dict]:
    files = sorted(f for f in list_repo_files(REPO, repo_type="dataset") if f.startswith(subset + "/") and f.endswith(".parquet"))
    rows = []
    for name in files:
        rows.extend(pq.read_table(hf_hub_download(REPO, name, repo_type="dataset")).to_pylist())
    if limit and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    return rows


def transcripts(subset: str, rows: list[dict], recognizer_factory) -> list[str]:
    cache = ROOT / "out/voicebench/asr" / f"{subset}.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    known = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            item = json.loads(line)
            known[item["prompt"]] = item["asr"]
    missing = [r for r in rows if r["prompt"] not in known]
    if missing:
        recognizer = recognizer_factory()
        with open(cache, "a") as handle:
            for row in missing:
                audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
                text = recognizer.transcribe(to_rate(audio, rate, INPUT_RATE))
                known[row["prompt"]] = text
                handle.write(json.dumps({"prompt": row["prompt"], "asr": text}) + "\n")
    return [known[r["prompt"]] for r in rows]


TEXT_MARK = "<|content_text|>"
END_MARK = "<|end_message|>"


def answer(llm: Inkling, persona: str, text: str, effort: float) -> tuple[str, float]:
    started = time.perf_counter()
    if effort <= 0:
        reply = llm.complete(render_prompt(persona, [Turn("user", text)], effort=0.0))
    else:
        prompt = render_prompt(persona, [Turn("user", text)], effort=effort, think=True)
        thought = "".join(llm.stream(prompt, None, special=True))
        if TEXT_MARK in thought:
            reply = thought.split(TEXT_MARK, 1)[1].replace(END_MARK, "").strip()
        else:
            closed = thought if thought.rstrip().endswith(END_MARK) else thought + END_MARK
            reply = llm.complete(prompt + closed + "<|message_model|>" + TEXT_MARK)
    return plain_typography(reply), time.perf_counter() - started


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", choices=list(EVALUATORS), required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--persona", choices=list(PERSONAS), default="voice")
    parser.add_argument("--effort", type=float, default=0.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--text", action="store_true")
    parser.add_argument("--llm-url", default="http://127.0.0.1:8091")
    args = parser.parse_args()
    rows = load_subset(args.subset, args.limit)
    heard = [r["prompt"] for r in rows] if args.text else transcripts(args.subset, rows, Recognizer)
    llm = Inkling(args.llm_url, max_tokens=args.max_tokens if args.effort <= 0 else args.max_tokens + 4096, temperature=0.0)
    llm.prime(PERSONAS[args.persona], args.effort)
    out = ROOT / "out/voicebench" / args.tag / f"{args.subset}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        for line in out.read_text().splitlines():
            item = json.loads(line)
            done[item["prompt"]] = item
    with open(out, "a") as handle:
        for row, text in zip(rows, heard):
            if row["prompt"] in done:
                continue
            reply, seconds = answer(llm, PERSONAS[args.persona], text, args.effort)
            item = {k: v for k, v in row.items() if k != "audio"} | {"asr": text, "response": reply, "seconds": round(seconds, 3)}
            handle.write(json.dumps(item) + "\n")
            handle.flush()
            done[row["prompt"]] = item
    wanted = {r["prompt"] for r in rows}
    scored = out.with_suffix(".scored.jsonl")
    scored.write_text("".join(json.dumps(done[p]) + "\n" for p in wanted))
    completed = subprocess.run(
        [str(ROOT / ".venv-vbeval/bin/python"), "evaluate.py", "--src_file", str(scored), "--evaluator", EVALUATORS[args.subset]],
        cwd=OFFICIAL, capture_output=True, text=True,
    )
    report = (completed.stdout + completed.stderr).strip().splitlines()[-1:]
    summary = {"tag": args.tag, "subset": args.subset, "n": len(wanted), "persona": args.persona, "effort": args.effort, "text_input": args.text, "official": report}
    print(json.dumps(summary))
    with open(ROOT / "out/voicebench/results.jsonl", "a") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
