from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

from scripts.ears_focus_data import digest, fingerprint
from scripts.ears_locator.search import Search

AMI = Path("data/conversation/ami_scenario")
PANEL = Path("out/encoder_v6/alignment/clips.json")
SELECTION = "3f7f0e88cb32739c71f13e8178b2732c0e12292f4649e54d1a3ce71d9f55107e"
SEED = 202612271046
RATE = 16000
PER_TEAM = 24


def partitions(rows, roster):
    meetings = {r["meeting"]: r for r in roster if r["split"] == "train"}
    by_team = defaultdict(list)
    for row in rows:
        if row["kind"] != "ami" or row["split"] != "train":
            continue
        if meetings[row["meeting"]]["team"] != row["team"]:
            raise ValueError("Unrecognized training team")
        by_team[row["team"]].append(row)
    teams = sorted(by_team, key=lambda t: fingerprint([SEED, t]))
    if len(teams) != 21:
        raise ValueError("Training inventory changed")
    used, members = set(), {}
    output = {}
    for stage, keys in (("fit", teams[:10]), ("calibrate", teams[10:14]), ("verify", teams[14:])):
        chosen = []
        for team in keys:
            pool = sorted(by_team[team], key=lambda r: fingerprint([SEED, r["id"]]))
            for r in pool[:PER_TEAM]:
                for speaker in meetings[r["meeting"]]["speakers"].values():
                    if not speaker or members.setdefault(speaker, stage) != stage:
                        raise ValueError("Cross-partition speaker")
                if r["pcm"] in used:
                    raise ValueError("Repeated audio")
                used.add(r["pcm"])
                chosen.append(r)
        output[stage] = chosen
    return output


def panel():
    if digest(PANEL) != SELECTION:
        raise ValueError("Unrecognized preexisting clip selection")
    return partitions(json.loads(PANEL.read_bytes())["rows"], json.loads((AMI / "manifest.json").read_bytes()))


def waveform(row):
    import soundfile as sf

    if row["kind"] != "ami" or row["split"] != "train":
        raise ValueError("Only AMI scenario training audio is authorized")
    path = AMI / "audio_samples" / (row["meeting"] + ".Mix-Headset.wav")
    samples, rate = sf.read(path, start=row["start"], stop=row["stop"], dtype="float32", always_2d=True)
    wave = samples.mean(axis=1)
    if rate != RATE or len(wave) != row["samples"] or hashlib.sha256(wave).hexdigest() != row["pcm"]:
        raise ValueError("Unexpected waveform or sampling clock")
    return wave


def envelope(wave):
    centers = np.arange(480, len(wave) - 479, 160)
    centers += (len(wave) - centers[-1] - 480) // 2
    integral = np.r_[0., np.cumsum(np.square(wave, dtype=np.float64))]
    power = (integral[centers + 200] - integral[centers - 200]) / 400
    return (centers / RATE).tolist(), (10 * np.log10(power + 1e-12)).tolist()


def search(record, pronounce):
    return Search(record["words"], record["spans"], record["times"], record["levels"], pronounce)


def references(row):
    spans = defaultdict(list)
    for i in range(len(row["words"])):
        for j in range(i + 1, min(i + 2, len(row["words"])) + 1):
            phrase = tuple(row["words"][i:j])
            spans[phrase].append((row["reference"][i][0], row["reference"][j - 1][1]))
    return spans


class Trials:
    def __init__(self, training, pronounce):
        self.pronounce = pronounce
        self.vocabulary = sorted({w for r in training for w in r["words"] if w not in {"uh", "um", "erm", "mm"}})
        self.lexicon = [(w, pronounce(w)) for w in self.vocabulary]

    @lru_cache(maxsize=512)
    def neighbors(self, word):
        target = self.pronounce(word)
        return sorted(((Levenshtein.normalized_similarity(target, phones), w) for w, phones in self.lexicon),
                      reverse=True)

    def queries(self, row):
        bank = references(row)
        rank = lambda term: fingerprint([SEED, row["id"], term])
        chosen = sorted((t for t in bank if len(t) == 1 and t[0] not in {"uh", "um", "erm", "mm"}), key=rank)[:5]
        chosen += sorted((t for t in bank if len(t) == 2), key=rank)[:1]
        used = set(bank)
        forbidden = set(row["words"])
        for phrase in chosen:
            yield "present", phrase, bank[phrase]
            word = max(phrase, key=len)
            index = phrase.index(word)
            nearest = self.neighbors(word)
            for near in (True, False):
                eligible = nearest if near else [p for p in nearest if p[0] <= .30]
                anchor = 0 if near else int(rank(phrase)[:12], 16) % max(1, len(eligible))
                for k in range(len(eligible)):
                    confidence, trial = eligible[(anchor + k) % len(eligible)]
                    if trial in forbidden:
                        continue
                    negative = (*phrase[:index], trial, *phrase[index + 1:])
                    if negative in used:
                        continue
                    used.add(negative)
                    tag = "random" if not near else "homophone" if confidence == 1. else "near"
                    yield tag, negative, []
                    break
                else:
                    raise ValueError("Cannot construct distinct negative controls")
