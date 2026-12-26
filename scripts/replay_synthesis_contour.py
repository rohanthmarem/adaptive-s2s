from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from benchmark_synthesis import compare, measure
from benchmark_synthesis_contour import DESTINATION, ROOT, KokoroOnnxVoice, digest, plans, rows

TRACES = ROOT / "experiments/synthesis"
ARMS = ("speed_only", "confirmed", "preview")


class Delivery:
    def __init__(self, voice, directive):
        self.voice = voice
        self.directive = directive

    def cancel(self):
        self.voice.cancel()

    def synthesize(self, text, style):
        if style.speed != self.directive.speed:
            raise ValueError("The replay speed must match the directive")
        return self.voice.synthesize(text, style=self.directive)


def cases(source):
    deliveries, _ = plans()
    for index, trace in enumerate(rows(TRACES / f"{source}.jsonl")):
        for repeat, suffix in enumerate(("h", "u")):
            offset = (index + repeat) % len(ARMS)
            for arm in ARMS[offset:] + ARMS[:offset]:
                label = ("speed_" if arm == "speed_only" else "both_") + suffix
                yield trace, repeat, arm, deliveries["contour"][label]


def replay(source, bundle, output):
    output.mkdir(exist_ok=True, parents=True)
    log = output / f"{source}.jsonl"
    metadata = output / f"{source}-config.json"
    config = dict(
        graph=digest(bundle / "kokoro.onnx"), traces=digest(TRACES / f"{source}.jsonl"),
        cpu_threads=1, voice="af_heart", arms=list(ARMS),
    )
    if metadata.is_file() and json.loads(metadata.read_text()) != config:
        raise ValueError("Choose a new output directory for new traces or bundles")
    metadata.write_text(json.dumps(config, indent=2) + "\n")
    previous = {r["file"] for r in rows(log)}
    voice = KokoroOnnxVoice(cpu_threads=1, cpu_bundle=bundle)
    voice.warm()
    session = voice.tts._load().sess
    if not voice._contour or session.get_providers() != ["CPUExecutionProvider"] or session.get_session_options().intra_op_num_threads != 1:
        raise RuntimeError("Expected the explicit single-threaded contour bundle")
    with ThreadPoolExecutor(max_workers=1) as pool, log.open("a") as stream:
        for trace, repeat, arm, style in cases(source):
            path = output / f"{trace['id']}-{repeat}-{arm}.wav"
            if path.name in previous:
                if not path.is_file():
                    raise ValueError(f"Missing previous audio {path}")
                continue
            start = perf_counter()
            recorded = measure(trace, Delivery(voice, style), style.speed, arm != "confirmed", pool, path)
            recorded.update(arm=arm, round=repeat, started=start, stopped=perf_counter())
            print(json.dumps(recorded, allow_nan=False), file=stream, flush=True)
            print(trace["id"], repeat, arm, recorded["first_ms"], recorded["gap_ms"], flush=True)
    records = rows(log)
    if len(records) != len(list(cases(source))):
        raise ValueError("Incomplete or repeated attempts")
    summary = compare(records, list(ARMS))
    paired = summary["preview"]["relative_to"]["confirmed"]
    if paired["identical_pcm"] != paired["phrases"]:
        raise ValueError("Preview changed published audio")
    (output / f"{source}-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(source, paired["phrases"], paired["first_ms"], flush=True)


def main():
    parser = argparse.ArgumentParser(description="Replay captured scheduling and cancellation with matched Kokoro speeds")
    parser.add_argument("source", choices=("replay", "misses"))
    parser.add_argument("--bundle", type=Path, default=ROOT / "out/synthesis/contour")
    parser.add_argument("--output", type=Path, default=DESTINATION / "stream")
    args = parser.parse_args()
    replay(args.source, args.bundle, args.output)


if __name__ == "__main__":
    main()
