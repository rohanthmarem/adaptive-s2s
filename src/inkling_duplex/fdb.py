import argparse
import json
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import soundfile as sf

from .engine import DuplexEngine, Settings
from .floor import FloorController
from .llm import Inkling
from .speech import INPUT_RATE, OUTPUT_RATE, Recognizer, TurnEnd, Voice, VoiceActivity, to_rate, warm_recognizer

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL = ROOT / "third_party/Full-Duplex-Bench/v1_v1.5/evaluation"
TASKS = {
    "pause_handling": ("data/fdb/v1.0/synthetic_pause_handling", ["pause.json", "transcription.json"]),
    "user_interruption": ("data/fdb/v1.0/synthetic_user_interruption", ["interrupt.json"]),
    "backchannel": ("data/fdb/v1.0/icc_backchannel", ["transcription.json"]),
}
OFFICIAL_WITH_SOUNDFILE = (
    "import runpy, sys, soundfile, torch, torchaudio\n"
    "def load(path):\n"
    "    data, rate = soundfile.read(path, dtype='float32', always_2d=True)\n"
    "    return torch.from_numpy(data.T.copy()), rate\n"
    "torchaudio.load = load\n"
    "sys.argv = sys.argv[1:]\n"
    "runpy.run_path(sys.argv[0], run_name='__main__')\n"
)
TURN_SECONDS = 1.0
TURN_WORDS = 3


def sample_dirs(root: Path, limit: int | None) -> list[Path]:
    dirs = sorted((d for d in root.iterdir() if d.is_dir() and d.name.isdigit()), key=lambda d: int(d.name))
    return dirs[:limit] if limit else dirs


def load_settings(raw: str | None, *, use_prosody: bool = False) -> Settings:
    values = json.loads(raw) if raw else {}
    values.setdefault("use_prosody", use_prosody)
    known = {f.name for f in fields(Settings)}
    unknown = set(values) - known
    if unknown:
        raise SystemExit(f"unknown settings: {sorted(unknown)}")
    return Settings(**values)


class CannedReply:
    text = "Okay, that makes sense. Tell me a little more about that."

    def stream(self, prompt, stats=None):
        for word in self.text.split(" "):
            yield word + " "


def run(task: str, out: Path, limit: int | None, settings: Settings, llm_url: str):
    source, extras = TASKS[task]
    recognizer = Recognizer()
    llm = CannedReply() if llm_url == "canned" else Inkling(llm_url)
    voice = Voice()
    warm_recognizer(recognizer, voice)
    floor = FloorController("http://127.0.0.1:8091" if llm_url == "canned" else llm_url, respond_threshold=settings.floor_respond_threshold) if settings.floor == "model" else None
    engine = DuplexEngine(recognizer, VoiceActivity(), TurnEnd(), voice, llm, settings, floor)
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps(asdict(settings), indent=2))
    for sample in sample_dirs(ROOT / source, limit):
        target = out / sample.name
        target.mkdir(exist_ok=True)
        audio, rate = sf.read(sample / "input.wav", dtype="float32")
        audio16 = to_rate(audio, rate, INPUT_RATE)
        started = time.perf_counter()
        result = engine.run(audio16)
        wall = time.perf_counter() - started
        sf.write(target / "output.wav", result.output, OUTPUT_RATE)
        for name in extras:
            if (sample / name).exists():
                shutil.copy(sample / name, target / name)
        trace = {
            "wall_s": round(wall, 3),
            "input_s": round(len(audio16) / INPUT_RATE, 3),
            "events": result.events,
            "replies": [
                {
                    "user": r.user_text,
                    "agent": " ".join(c.text for c in r.chunks),
                    "endpoint_at": round(r.endpoint_at, 3),
                    "first_audio_at": round(r.first_audio_at, 3),
                    "interrupted_at": r.interrupted_at,
                    "costs": r.costs,
                }
                for r in result.replies
            ],
        }
        (target / "trace.json").write_text(json.dumps(trace, indent=2))
        print(f"{task} {sample.name} replies={len(result.replies)} wall={wall:.1f}s", flush=True)


def align(task: str, out: Path):
    recognizer = Recognizer()
    for sample in sample_dirs(out, None):
        audio, rate = sf.read(sample / "output.wav", dtype="float32")
        offset = 0.0
        if task == "user_interruption":
            offset = json.loads((sample / "interrupt.json").read_text())[0]["timestamp"][1]
            audio = audio[int(offset * rate) :]
        words = recognizer.words(to_rate(audio, rate, INPUT_RATE)) if np.abs(audio).max(initial=0) > 1e-4 else []
        chunks = [{"text": w, "timestamp": [s + offset, e + offset]} for w, s, e in words]
        (sample / "output.json").write_text(json.dumps({"text": " ".join(w for w, _, _ in words), "chunks": chunks}, indent=2))


def took_turn(chunks: list[dict]) -> bool:
    if not chunks:
        return False
    duration = chunks[-1]["timestamp"][-1] - chunks[0]["timestamp"][0]
    return duration >= TURN_SECONDS or len(chunks) > TURN_WORDS


def score(task: str, out: Path) -> dict:
    samples = sample_dirs(out, None)
    outputs = [json.loads((s / "output.json").read_text()) for s in samples]
    traces = [json.loads((s / "trace.json").read_text()) for s in samples]
    metrics: dict = {"task": task, "n": len(samples)}
    if task == "pause_handling":
        metrics["tor"] = float(np.mean([took_turn(o["chunks"]) for o in outputs]))
    elif task == "user_interruption":
        tors, latencies = [], []
        for sample, o in zip(samples, outputs):
            end = json.loads((sample / "interrupt.json").read_text())[0]["timestamp"][1]
            took = took_turn(o["chunks"])
            tors.append(took)
            if took:
                latencies.append(max(0.0, o["chunks"][0]["timestamp"][0] - end))
        metrics["tor"] = float(np.mean(tors))
        metrics["latency_s"] = float(np.mean(latencies)) if latencies else None
    elif task == "backchannel":
        completed = subprocess.run(
            [sys.executable, "-c", OFFICIAL_WITH_SOUNDFILE, "eval_backchannel.py", "--root_dir", str(out.resolve())],
            cwd=OFFICIAL, capture_output=True, text=True,
        )
        lines = [l for l in completed.stdout.splitlines() if ":" in l and ("TOR" in l or "freq" in l.lower() or "JSD" in l or "jsd" in l.lower())]
        metrics["official"] = lines[-6:]
        if completed.returncode:
            metrics["error"] = completed.stderr[-800:]
    firsts = [r["costs"]["first_audio_ready_at"] - r["endpoint_at"] for t in traces for r in t["replies"]]
    metrics["endpoint_to_audio_s"] = float(np.mean(firsts)) if firsts else None
    metrics["realtime_factor"] = float(np.mean([t["wall_s"] / t["input_s"] for t in traces]))
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["run", "align", "score", "all"])
    parser.add_argument("--task", choices=list(TASKS), required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--settings")
    parser.add_argument("--llm-url", default="http://127.0.0.1:8091")
    args = parser.parse_args()
    out = ROOT / "out/fdb" / args.tag / args.task
    if args.stage in ("run", "all"):
        run(args.task, out, args.limit, load_settings(args.settings), args.llm_url)
    if args.stage in ("align", "all"):
        align(args.task, out)
    if args.stage in ("score", "all"):
        metrics = score(args.task, out) | {"tag": args.tag, "settings": json.loads((out / "settings.json").read_text())}
        print(json.dumps(metrics, indent=2))
        with open(ROOT / "out/fdb/results.jsonl", "a") as f:
            f.write(json.dumps(metrics) + "\n")


if __name__ == "__main__":
    main()
