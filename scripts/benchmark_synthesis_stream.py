from __future__ import annotations

import argparse
import fcntl
import gc
import json
import os
import random
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from build_synthesis_stream import OUT, SOURCE
from spoken_reasoning import ROOT, digest, encode, write_json
from synthesis_schedule import PROTOCOL, event_stream, panels, protocol, schedule
from synthesis_windows import RATE, WINDOWS, load_stages
from inkling_duplex.speech import KokoroOnnxVoice, PhraseSynthesis, WARM_PHRASES

ARMS = ("current", *WINDOWS)


class Measure(PhraseSynthesis):
    def __init__(self, pool, voice, stages, mode, speed, clock=perf_counter, current=lambda: True):
        super().__init__(pool, self.speak, self.publish_pcm, current, cancel=voice.cancel)
        self.lock = threading.Lock()
        self.mode = mode
        self.voice = voice
        self.stages = stages
        self.style = SimpleNamespace(speed=speed)
        self.clock = clock
        self.clock_start = clock()
        self.confirmations = []
        self.accepted = set()
        self.held = {}
        self.blocks = []
        self.renders = []
        self.completed = []

    def now(self):
        return self.clock() - self.clock_start

    def _render(self, phrase, closed=None):
        self.preview_id = closed
        return super()._render(phrase, closed)

    def submit(self, phrase):
        with self.lock:
            tag = self.pending[2] if self.pending and self.pending[0] == phrase else None
            self.confirmations.append((self.now(), phrase))
            if not super().submit(phrase):
                return False
            if tag is not None:
                self.accepted.add(tag)
                if tag in self.held and self.is_current():
                    self.blocks.append((self.now(), len(self.completed), self.held.pop(tag)))
            return True

    def speak(self, text):
        tag = self.preview_id
        leading = None

        def send_lead(audio):
            nonlocal leading
            with self.lock:
                if not self.is_current() or (tag is not None and tag.is_set()):
                    return
                leading = audio
                if tag is not None and tag not in self.accepted:
                    self.held[tag] = audio
                else:
                    self.blocks.append((self.now(), len(self.completed), audio))

        if self.stages:
            self.stages.reset(self.mode, send_lead)
        start = self.now()
        audio = self.voice.synthesize(text, style=self.style)
        events = self.stages.events if self.stages else []
        if leading is not None and len(audio):
            event = events[0]
            drift = event["lead_head"] - event["trim_head"]
            start_tail = len(leading) + drift
            if start_tail <= 0 or start_tail >= len(audio):
                raise ValueError("Prefix did not end within the first utterance")
            if not np.array_equal(audio[max(0, drift):start_tail], leading[max(0, -drift):]):
                raise ValueError("Prefix would audibly repeat or omit PCM")
            audio = audio[start_tail:]
        self.renders.append(dict(start_s=start, finish_s=self.now(), text=text, events=events))
        return audio

    def publish_pcm(self, phrase, audio):
        with self.lock:
            index = len(self.completed)
            if phrase != self.confirmations[index][1]:
                raise ValueError("Publication out of order")
            self.blocks.append((self.now(), index, audio))
            self.completed.append(phrase)


def trial(row, arm, voice, stages, pool, path, observer=Measure):
    wait = threading.Event()
    expected = schedule(row)
    speech = observer(pool, voice, stages, arm, row["speed"])
    start_cpu = process_time()
    lag = 0
    for at, action, text in event_stream(row):
        remaining = at - speech.now()
        if remaining > 0:
            wait.wait(remaining)
        lag = max(lag, speech.now() - at)
        if action == "confirm":
            if not speech.submit(text):
                raise ValueError("Unexpected cancellation")
        elif action == "preview":
            speech.preview(text)
    speech.finish()
    wall = speech.now()
    cpu = process_time() - start_cpu
    if speech.completed != [p["text"] for p in expected]:
        raise ValueError("Transcript changed in synthesis")
    blocks = []
    for ready, index, pcm in speech.blocks:
        if ready < speech.confirmations[index][0] or not len(pcm):
            raise ValueError("Empty or unconfirmed PCM")
        blocks.append(dict(ready_s=ready, index=index, samples=len(pcm)))
    audio = np.concatenate([samples for _, _, samples in speech.blocks])
    if not np.isfinite(audio).all() or not np.any(audio):
        raise ValueError("Invalid synthesis")
    sf.write(path, audio, RATE, subtype="FLOAT")
    return dict(
        id=row["id"], suite=row["suite"], arm=arm, speed=row["speed"], pcm_sha256=digest(path), text=row["text"],
        schedule=expected, confirmations=speech.confirmations, blocks=blocks, renders=speech.renders,
        wall_s=wall, cpu_s=cpu, max_lag_ms=lag * 1000,
    )


def load_voice(current, threads):
    if current:
        return KokoroOnnxVoice(cpu_bundle=SOURCE, cpu_threads=threads), None
    return load_stages(threads)


def batch(directory, panel, arms, threads):
    remaining = [
        (row, arm) for row, arm in panel
        if not (directory / arm / (row["id"] + ".json")).exists()
    ]
    if not remaining:
        return
    use_current = arms == ["current"]
    voice, stages = load_voice(use_current, threads)
    with ThreadPoolExecutor(max_workers=1) as pool:
        for text in WARM_PHRASES:
            pool.submit(voice.synthesize, text).result()
        print(f"warm {arms} x {len(remaining)}", flush=True)
        for row, arm in remaining:
            path = directory / arm / (row["id"] + ".wav")
            path.parent.mkdir(exist_ok=True)
            record = trial(row, arm, voice, stages, pool, path)
            write_json(path.with_suffix(".json"), record)
            print(row["id"], arm, round(record["blocks"][0]["ready_s"] * 1000), round(record["wall_s"] * 1000))


def trials(panel, arms, threads, name):
    if not PROTOCOL.is_file() or json.loads(PROTOCOL.read_text())["data"] != json.loads(encode(protocol())):
        raise ValueError("The measured schedules differ from the registered inputs")
    cases = panels()[panel]
    random.Random(91570).shuffle(cases)
    directory = OUT / name
    directory.mkdir(exist_ok=True)
    settings = dict(
        panel=panel, arms=arms, threads=threads, protocol=digest(PROTOCOL),
        code={path.name: digest(path) for path in (
            Path(__file__), ROOT / "scripts/synthesis_windows.py", ROOT / "scripts/synthesis_schedule.py",
        )},
    )
    config = directory / "config.json"
    if config.exists() and json.loads(config.read_text()) != settings:
        raise ValueError("Use a fresh output directory for a different run")
    write_json(config, settings)
    candidate = [arm for arm in arms if arm != "current"]
    if candidate and "current" in arms:
        groups = [["current"], candidate]
        size = 6
    else:
        groups = [arms]
        size = len(cases)
    for base in range(0, len(cases), size):
        for group in groups[::1 if (base // size) % 2 == 0 else -1]:
            sequence = []
            for index, case in enumerate(cases[base:base + size], base):
                offset = index % len(group)
                sequence.extend((case, arm) for arm in group[offset:] + group[:offset])
            batch(directory, sequence, group, threads)
            gc.collect()
    for row in cases:
        for arm in arms:
            path = directory / arm / (row["id"] + ".json")
            if digest(path.with_suffix(".wav")) != json.loads(path.read_text())["pcm_sha256"]:
                raise ValueError(f"Saved PCM changed in {path}")


def guarded(stage):
    import guard_spoken_reasoning as guard

    guard.OUT = OUT
    guard.CAP_MIB = 2048
    guard.STOP_AFTER_S = -1
    OUT.mkdir(parents=True, exist_ok=True)
    os.setpriority(os.PRIO_PROCESS, 0, max(18, os.getpriority(os.PRIO_PROCESS, 0)))
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard.preflight()
        env = guard.environment() | {"SYNTHESIS_STREAM_PARENT": str(os.getpid())}
        proc = subprocess.Popen([sys.executable, "-u", *sys.argv], cwd=ROOT, env=env, stdin=subprocess.DEVNULL)
        guard.supervise(proc, stage)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("build", "probe", "development", "held", "reference", "diagnostic", "asr"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--threads", type=int, choices=(1, 4), default=1)
    parser.add_argument("--hold-ms", type=int, default=0, choices=(0, 64, 128, 192))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["current", "full", "quick", "context", "restore"])
    args = parser.parse_args()
    if args.hold_ms and args.stage != "asr":
        parser.error("The hold applies to playback of previously measured PCM")
    if len(args.arms) != len(set(args.arms)) or Path(args.name).name != args.name or args.name in {"", ".."}:
        parser.error("Use distinct arms and a local run name")
    if os.environ.get("SYNTHESIS_STREAM_PARENT") != str(os.getppid()):
        guarded(args.stage + "-" + args.name)
    elif args.stage == "build":
        from build_synthesis_stream import build

        build()
    elif args.stage == "asr":
        from evaluate_synthesis_stream import recognize

        recognize(OUT / args.name, args.hold_ms)
    else:
        trials(args.stage, args.arms, args.threads, args.name)


if __name__ == "__main__":
    main()
