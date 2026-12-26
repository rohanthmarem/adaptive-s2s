from __future__ import annotations

import hashlib
import io
import json
import random
import re
import tarfile
import urllib.request
from collections import defaultdict
from dataclasses import dataclass

from benchmark_reasoning import EXPERIMENT

PROTOCOL = EXPERIMENT / "dialogue_protocol.json"
SPEC = json.loads(PROTOCOL.read_text())
PUBLIC = SPEC["public_data"]
MODES = tuple(SPEC["modes"])


@dataclass(frozen=True)
class SpeechTurn:
    prompt: str
    manual: str
    live: tuple[str, ...]
    requested: frozenset[str]
    goal: dict[str, str]
    response: str

    def hypotheses(self, mode):
        if mode == "manual":
            return self.manual, ()
        if mode == "live_top1":
            return next(iter(self.live), ""), ()
        if mode == "live_agreement_up_to_three":
            return next(iter(self.live), ""), self.live[1:3]
        raise ValueError(mode)


def public_release(archive):
    size, checksum = PUBLIC["archives"][archive]
    url = PUBLIC["base_url"] + archive + ".tar.gz"
    with urllib.request.urlopen(url, timeout=25) as stream:
        data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f"Unexpected release bytes for {archive}")
    return tarfile.open(fileobj=io.BytesIO(data), mode="r|gz", bufsize=65536)


def readfile(source, entry):
    if not entry.isfile() or not 0 < entry.size <= 32 * 1024 * 1024:
        raise ValueError("Expected a small regular file")
    return source.extractfile(entry).read()


def schema(version):
    keys = {2: "dstc2_traindev", 3: "dstc3_seed"}
    values = {}
    with public_release(keys[version]) as source:
        for entry in source:
            if not entry.name.startswith("scripts/config/"):
                break
            for kind in ("ontology", "dbase"):
                if entry.name.endswith(f"/{kind}_dstc{version}.json"):
                    values[kind] = json.loads(readfile(source, entry))
    if not values.get("ontology") or version == 3 and "dbase" not in values:
        raise ValueError("Missing development schema")
    return values


def turns(log, labels):
    observed = log["turns"]
    for i, (before, user) in enumerate(zip(observed, labels["turns"], strict=True)):
        if before["turn-index"] != i or user["turn-index"] != i:
            raise ValueError("Turn order differs")
        hypotheses = tuple(h["asr-hyp"] for h in before["input"]["live"]["asr-hyps"][:3])
        fields = frozenset(
            value
            for act in user["semantics"]["json"]
            if act["act"] == "request"
            for key, value in act["slots"]
            if key == "slot"
        )
        after = observed[i + 1]["output"] if i + 1 < len(observed) else {}
        yield SpeechTurn(
            before["output"].get("transcript", ""),
            user["transcription"],
            hypotheses,
            fields,
            user["goal-labels"],
            after.get("transcript", ""),
        )


def collect(split):
    if split not in (*PUBLIC["development"], *PUBLIC["test"]):
        raise ValueError(split)
    archive = "dstc2_traindev" if split == "dstc2_dev" else split
    expected = None
    loaded = set()
    partial = defaultdict(dict)
    with public_release(archive) as source:
        for entry in source:
            if entry.name.endswith("/" + split + ".flist"):
                expected = set(readfile(source, entry).decode().splitlines())
                continue
            if not entry.name.startswith("data/") or not entry.name.endswith(("/label.json", "/log.json")):
                continue
            if expected is None:
                raise ValueError("Missing official split")
            key, name = entry.name[5:].rsplit("/", 1)
            if key not in expected:
                continue
            if key in loaded or len(partial) > 8:
                raise ValueError("Repeated or out of order dialogue")
            pair = partial[key]
            pair[name] = json.loads(readfile(source, entry))
            if len(pair) == 2:
                loaded.add(key)
                partial.pop(key)
                yield tuple(turns(pair["log.json"], pair["label.json"]))
    if not loaded or loaded != expected or len(loaded) != PUBLIC["test"].get(split, len(loaded)):
        raise ValueError("Incomplete dialogue release")


def normalized(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def interval(differences):
    config = SPEC["report"]["bootstrap"]
    rng = random.Random(config["seed"])
    pairs = [(total, delta) for total, delta in differences if total]
    if not pairs:
        return None
    if all(delta == 0 for total, delta in pairs):
        return [0.0, 0.0]
    draws = []
    n = config["replicates"]
    for _ in range(n):
        total, delta = map(sum, zip(*rng.choices(pairs, k=len(pairs)), strict=True))
        draws.append(100 * delta / total)
    draws.sort()
    return [round(draws[i], 4) for i in (n // 40 - 1, n - 1 - n // 40)]
