from __future__ import annotations

import argparse
import json
import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from benchmark_synthesis_stream import Measure, OUT, PROTOCOL, WARM_PHRASES, guarded, load_voice, trial
from spoken_reasoning import ROOT, digest, write_json
from synthesis_schedule import LEAD, panels
from synthesis_windows import RATE

SILENT_PEAK = 0.001
MAX_SKIP = RATE * 40 // 1000
MARGIN = RATE * 8 // 1000
CAPACITY = 16


def quiet_head(audio):
    scan = audio[:MAX_SKIP + MARGIN]
    loud = np.flatnonzero(abs(scan) >= SILENT_PEAK)
    if not loud.size and (len(scan) < MAX_SKIP + MARGIN or not (abs(audio) >= SILENT_PEAK).any()):
        return 0
    limit = int(loud[0]) - MARGIN if loud.size else MAX_SKIP
    if limit <= 0:
        return 0
    left = max(0, limit - RATE // 1000)
    return left + int(abs(scan[left:limit + 1]).argmin())


class Pacing(Measure):
    def __init__(self, pool, voice, memory, mode, speed):
        super().__init__(pool, voice, None, mode, speed)
        self.cache = memory if mode in {"reuse", "combined"} else None
        self.trim = mode in {"trim", "combined"}
        self.trimmed = False
        self.hit = False

    def key(self, text):
        return self.voice.voice, self.voice.speed, self.style.speed, text

    def speak(self, text):
        key = self.key(text)
        self.hit = self.cache is not None and key in self.cache
        if self.hit:
            audio = self.cache[key]
            self.renders.append(dict(start_s=self.now(), finish_s=self.now(), text=text, events=[], hit=True))
            return audio
        return super().speak(text)

    def publish_pcm(self, phrase, audio):
        if self.cache is not None and len(phrase.split()) <= 4 and len(audio) <= RATE * 2:
            key = self.key(phrase)
            self.cache[key] = audio
            self.cache.move_to_end(key)
            if len(self.cache) > CAPACITY:
                self.cache.popitem(last=False)
        drop = 0
        if self.trim and not self.trimmed and not LEAD.fullmatch(phrase):
            drop = quiet_head(audio)
            self.trimmed = True
        self.renders[-1].update(drop=drop, hit=self.hit)
        super().publish_pcm(phrase, audio[drop:])


def cases_for(panel):
    if panel == "slow":
        return [
            json.loads(line) | dict(suite="q4_public", speed=1.0, group=f"public-{i}")
            for i, line in enumerate((ROOT / "experiments/synthesis/replay.jsonl").read_text().splitlines())
        ]
    return panels()[panel]


def replay(panel, directory, arms, threads):
    config = dict(panel=panel, arms=arms, threads=threads, protocol=digest(PROTOCOL), observer=digest(Path(__file__)))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Mismatched run directory")
    write_json(path, config)
    voice, _ = load_voice(True, threads)
    memory = {arm: OrderedDict() for arm in arms}
    with ThreadPoolExecutor(max_workers=1) as pool:
        for text in WARM_PHRASES:
            pool.submit(voice.synthesize, text).result()
        for index, case in enumerate(cases_for(panel)):
            offset = index % len(arms)
            if index % len(arms) == 0:
                write_json(directory / "checkpoint.json", dict(start=index))
            for arm in arms[offset:] + arms[:offset]:
                file = directory / arm / (case["id"] + ".wav")
                file.parent.mkdir(exist_ok=True)
                if file.with_suffix(".json").exists():
                    raise ValueError("An online cache requires chronological replay from an empty directory")
                item = trial(case, arm, voice, memory[arm], pool, file, observer=Pacing)
                write_json(file.with_suffix(".json"), item)
                print(index, case["id"], arm, round(item["blocks"][0]["ready_s"] * 1000), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=("development", "held", "reference", "diagnostic", "slow"))
    parser.add_argument("--arms", nargs="+", choices=("current", "trim", "reuse", "combined"), required=True)
    parser.add_argument("--threads", type=int, choices=(1, 4), default=1)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if (
        len(set(args.arms)) != len(args.arms) or args.arms[0] != "current"
        or Path(args.name).name != args.name or args.name in {"", ".."}
    ):
        parser.error("Expected distinct arms with current first and a local run name")
    if os.environ.get("SYNTHESIS_STREAM_PARENT") == str(os.getppid()):
        replay(args.panel, OUT / args.name, args.arms, args.threads)
    else:
        guarded("pacing-" + args.name)
