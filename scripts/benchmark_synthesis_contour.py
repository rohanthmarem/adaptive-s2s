from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

import numpy as np
import soundfile as sf
from build_synthesis_contour import ROOT, digest

sys.path.insert(0, str(ROOT / "src"))

from inkling_duplex.engine import synthesize_with_style
from inkling_duplex.speech import OUTPUT_RATE, KokoroOnnxVoice
from inkling_duplex.synthesis_contour import PITCH_INPUT

DESTINATION = ROOT / "out/synthesis/expression/verified"
SEED = 52061
VOICES = ("af_heart", "am_michael", "bf_emma", "af_bella")
TRANSFER_VOICES = ("af_nova", "am_fenrir", "bf_isabella", "bm_george")
AUDIT_VOICES = ("af_kore", "am_echo", "bf_lily", "bm_daniel")
SPEAKERS = {"main": VOICES, "short": VOICES, "transfer": TRANSFER_VOICES, "audit": AUDIT_VOICES}
TEXTS = {
    "main": (
        "The next opening is at half past three.",
        "Would you like me to check another day?",
        "You can leave the last two boxes blank.",
        "Friday for the architecture review.",
        "I can stay on the line while you look.",
        "Should I send the address to your phone?",
        "Take the second door on your left.",
        "Your changes are saved on this device.",
        "Does that sound like the right amount?",
        "Let's go through the options one at a time.",
        "The blue switch turns it off.",
        "Are you asking about the morning train?",
    ),
    "short": ("Right.", "Okay,", "Sounds good,", "Which one?"),
    "transfer": (
        "I'm right here.",
        "Can you stay a moment?",
        "Let's check that again.",
        "You can leave it open.",
        "Is the address still correct?",
        "Keep the left one closed until the number reaches fifteen.",
        "I won't change your appointment unless you ask me to.",
        "Do you mean room number forty or room number fourteen?",
    ),
    "audit": (
        "Would you like the earlier flight instead?",
        "Please keep the green light on until I'm back.",
        "I'll wait here.",
        "The label says fifty, not fifteen.",
    ),
}
BACKENDS = {"reference": "accelerate", "contour": "contour"}


def plans():
    from adaptive_s2s.causal_prosody import SpanCue, StyleDirective, style_directive_from_cues

    def directive(hesitant, urgent, evidence="good"):
        cue = SpanCue(
            1, 4, "flat", "usual", "stable", evidence, ranking_active=True,
            hesitation_likely=hesitant, urgency_likely=urgent,
        )
        return style_directive_from_cues([cue])

    h, u = directive(True, False), directive(False, True)
    reference = dict(fixed=None, hold_h=replace(h, speed=1.0), hold_u=replace(u, speed=1.0), speed_h=h, speed_u=u)
    contour = dict(
        **{key: reference[key] for key in ("fixed", "hold_h", "hold_u")},
        speed_h=StyleDirective(speed=h.speed), speed_u=StyleDirective(speed=u.speed), both_h=h, both_u=u,
    )
    negatives = {
        "mixed": directive(True, True),
        "no_cues": directive(False, False),
        "missing": directive(True, False, "missing"),
        "overlap": replace(h, evidence="overlap", speed=1.0),
        "noisy": replace(u, evidence="noisy", speed=1.0),
        "tone_only": StyleDirective(tone="happy"),
        "unknown": replace(h, instruct="clear", speed=1.0),
        "conflict": replace(u, clarify_hint=True, speed=1.0),
    }
    return {"reference": reference, "contour": contour}, negatives


def blocks(split):
    texts = TEXTS[split]
    voices = SPEAKERS[split]
    rng = random.Random(SEED + len(texts))
    order = list(range(len(texts)))
    rng.shuffle(order)
    swaps = set()
    for a, b in zip(order[::2], order[1::2], strict=True):
        flipped = set(rng.sample(voices, len(voices) // 2))
        swaps.update((a if voice in flipped else b, voice) for voice in voices)
    records = [
        dict(key=f"{split}-{i:02}-{voice}", text=text, index=i, voice=voice, split=split, swap=(i, voice) in swaps)
        for i, text in enumerate(texts) for voice in voices
    ]
    rng.shuffle(records)
    return records


def schedule(split, backend):
    deliveries, negatives = plans()
    fallback = list(negatives)
    for j, block in enumerate(blocks(split)):
        requests = dict(deliveries[backend])
        if backend == "contour":
            name = fallback[j % len(fallback)]
            requests["negative_" + name] = negatives[name]
        shuffled = list(requests.items())
        random.Random(SEED + j).shuffle(shuffled)
        for arm, style in shuffled:
            yield j, block, arm, style


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def hash_array(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


class Inference:
    def __init__(self, voice):
        session = voice.tts._load().sess
        if session.get_providers() != ["CPUExecutionProvider"] or session.get_session_options().intra_op_num_threads != 1:
            raise RuntimeError("Expected a single-thread CPU session")
        native = getattr(session, "session", session)
        self.run = native.run
        self.calls = []
        native.run = self.capture

    def capture(self, outputs, feed, options=None):
        result = self.run(outputs, feed, options)
        self.calls.append((feed, result[0].ravel(), float(np.abs(result[0]).max())))
        return result

    def render(self, voice, text, style):
        self.calls.clear()
        start, cpu = time.perf_counter(), time.process_time()
        pcm = synthesize_with_style(voice, text, style)
        stop, used = time.perf_counter(), time.process_time() - cpu
        if pcm.ndim != 1 or not len(pcm) or not np.isfinite(pcm).all() or pcm.dtype != np.float32:
            raise ValueError(f"Invalid audio for {text}")
        (feed, raw, raw_peak), = self.calls
        head = raw.tobytes().find(pcm.tobytes())
        if head < 0 or head % pcm.itemsize:
            raise ValueError("Expected a single trimmed copy of the raw audio")
        audit = dict(
            started=start, stopped=stop, wall_ms=(stop - start) * 1000, cpu_ms=used * 1000,
            input_sha256={k: hash_array(feed[k]) for k in ("tokens", "style", "speed")},
            phonemes=feed["tokens"].size - 2, engine_speed=feed["speed"].item(),
            control=feed[PITCH_INPUT].item() if PITCH_INPUT in feed else None,
            raw_samples=len(raw), trimmed_head=head // pcm.itemsize, samples=len(pcm), native_peak=raw_peak,
            gain=float(np.abs(raw).max()) / raw_peak,
            pcm_sha256=hash_array(pcm), raw_sha256=hash_array(raw),
        )
        return pcm, audit


def render(args):
    bundle = args.bundle or ROOT / "out/synthesis" / BACKENDS[args.backend]
    manifest = json.loads((bundle / "manifest.json").read_text())
    if (bundle / "contour.json").exists() != (args.backend == "contour"):
        raise ValueError("Bundle and requested backend disagree")
    if (
        digest(bundle / "kokoro.onnx") != manifest["graph_sha256"]
        or digest(bundle / "synthesis.dylib") != manifest["library_sha256"]
    ):
        raise ValueError("Bundle checksum mismatch")
    target = args.directory / args.backend
    target.mkdir(parents=True, exist_ok=True)
    voice = KokoroOnnxVoice(cpu_bundle=bundle, cpu_threads=1)
    config = dict(
        manifest=manifest, seed=SEED, cpu_threads=1, sample_rate=OUTPUT_RATE,
        contour_runtime_sha256=digest(ROOT / "src/inkling_duplex/synthesis_contour.py"),
        voices_sha256=digest(voice.tts.voices_path), versions={k: version(k) for k in ("numpy", "kokoro-onnx", "onnxruntime")},
    )
    metadata = target / "config.json"
    if metadata.exists() and json.loads(metadata.read_text()) != config:
        raise ValueError("Use a new output directory after changing models or versions")
    metadata.write_text(json.dumps(config, indent=2) + "\n")
    task = []
    log = target / "renders.jsonl"
    present = {row["file"]: row for row in rows(log)}
    for j, block, arm, style in schedule(args.split, args.backend):
        if not args.start <= j < args.stop:
            continue
        file = f"{block['key']}-{arm}.wav"
        description = dict(**block, arm=arm, file=file, backend=args.backend, style=asdict(style) if style else None)
        if file in present:
            if not (target / file).is_file() or any(present[file][k] != v for k, v in description.items()):
                raise ValueError(f"Stale render {file}")
            continue
        task.append((j, description, style))
    if not task:
        return
    observer = Inference(voice)
    voice.warm()
    with log.open("a") as stream:
        for j, description, style in task:
            voice.voice = description["voice"]
            pcm, audit = observer.render(voice, description["text"], style)
            sf.write(target / description["file"], pcm, OUTPUT_RATE, subtype="FLOAT")
            print(json.dumps(description | audit, allow_nan=False), file=stream, flush=True)
            print(j, description["file"], round(audit["wall_ms"]), round(audit["cpu_ms"]), flush=True)


def suite_steps(directory):
    for split in TEXTS:
        count = len(blocks(split))
        order = ("reference", "contour") if split == "short" else ("contour", "reference")
        for i in range(0, count + 8, 8):
            yield [
                "benchmark_synthesis_contour.py", order[(i // 8) % 2], "--directory", directory,
                "--split", split, "--start", str(max(0, i - 8)), "--stop", str(min(count, i + 8)),
            ]
    for model in ("peaks", "ctc", "whisper", "ctc_shifted"):
        yield ["check_synthesis_contour.py", model, "--directory", directory]
    for source in ("replay", "misses"):
        yield ["replay_synthesis_contour.py", source, "--output", directory / "stream"]
    yield ["summarize_synthesis_contour.py", "--directory", directory, "--output", directory / "contour"]


def suite(directory):
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    os.nice(15)
    for script, *args in suite_steps(directory.resolve()):
        subprocess.run([sys.executable, ROOT / "scripts" / script, *args], cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description="Render matched local Kokoro directives on one CPU thread")
    parser.add_argument("backend", choices=(*BACKENDS, "suite"))
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--directory", type=Path, default=DESTINATION)
    parser.add_argument("--split", choices=TEXTS, default="main")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=sys.maxsize)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.backend == "suite":
        if args.bundle or args.split != "main" or args.start or args.stop != sys.maxsize:
            parser.error("The complete suite uses both default bundles and all blocks")
        suite(args.directory)
    else:
        render(args)


if __name__ == "__main__":
    main()
